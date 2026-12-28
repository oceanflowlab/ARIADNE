"""Numerical observation recommendations; never modify claims or model judgments.

Rows are (object ID, fixed claim index). Columns are concrete proposed actions.
The initial integration requests every object in the current verification batch,
so its active row demands are one even when the model is rechecking an old yes.
"""
from dataclasses import asdict, dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


@dataclass(frozen=True)
class TransportSettings:
    entropy_weight: float = 0.15
    demand_weight: float = 1.0
    history_weight: float = 0.0
    graph_weight: float = 0.0
    history_refresh: float = 0.1

    def __post_init__(self):
        if not all(np.isfinite(x) for x in asdict(self).values()):
            raise ValueError('Transport settings must be finite.')
        if self.entropy_weight <= 0 or self.demand_weight <= 0:
            raise ValueError('Entropy and demand weights must be positive.')
        if min(self.history_weight, self.graph_weight) < 0 or not 0 < self.history_refresh <= 1:
            raise ValueError('Regularization weights must be nonnegative and refresh in (0, 1].')


def generalized_kl(value, reference):
    return float(np.sum(value * np.log(value / reference) - value + reference))


def select_action_set(recommendation, actions, max_actions=1, min_relative_gain=0.0):
    """Greedy sum-of-row-maxima; the first selection is the existing column-sum winner."""
    if max_actions < 1 or not np.isfinite(min_relative_gain) or min_relative_gain < 0:
        raise ValueError('Action count must be positive and minimum relative gain nonnegative.')
    plan = np.asarray(recommendation['plan'], dtype=float)
    first = recommendation['action_ids'].index(recommendation['selected_action_id'])
    selected = [first]
    best = plan[:, first].copy()
    first_score = float(best.sum())
    gains = [first_score]
    while len(selected) < min(max_actions, plan.shape[1]):
        improvement = np.maximum(plan-best[:, None], 0.).sum(axis=0)
        improvement[selected] = -np.inf
        candidate = int(np.argmax(improvement))
        gain = float(improvement[candidate])
        if gain <= max(1e-8, first_score*min_relative_gain):
            break
        selected.append(candidate)
        gains.append(gain)
        best = np.maximum(best, plan[:, candidate])
    by_id = {action['action_id']: action for action in actions}
    identities = [recommendation['action_ids'][i] for i in selected]
    return {'selected_action_ids': identities,
            'selected_actions': [by_id[identity] for identity in identities],
            'selected_action_marginal_gains': gains, 'selected_set_score': float(best.sum()),
            'action_selection': {'method': 'greedy_sum_of_row_maxima', 'max_actions': max_actions,
                                 'min_relative_gain': min_relative_gain}}


def objective_gradient(flat, shape, cost, demand, uniform, history, edges, settings):
    plan = flat.reshape(shape)
    mass = plan.sum(axis=1)
    value = float(np.sum(cost * plan))
    value += settings.entropy_weight * generalized_kl(plan, uniform)
    value += settings.demand_weight * generalized_kl(mass, demand)
    gradient = cost + settings.entropy_weight * np.log(plan / uniform)
    gradient += settings.demand_weight * np.log(mass / demand)[:, None]
    if settings.history_weight:
        value += settings.history_weight * generalized_kl(plan, history)
        gradient += settings.history_weight * np.log(plan / history)
    if settings.graph_weight:
        for first, second, weight in edges:
            difference = plan[first] - plan[second]
            value += settings.graph_weight * weight * float(difference @ difference)
            update = 2 * settings.graph_weight * weight * difference
            gradient[first] += update
            gradient[second] -= update
    return value, gradient.ravel()


def recommend(rows, actions, quality, previous=None, settings=None):
    """Solve the finite single-marginal relaxation, returning an auditable proposal.

No action is executed here. Uniform reference entropy remains present when the
optional history term is off; disabling history therefore does not divide by zero.
Graph edges couple only rows of the same claim with shared observable actions.
"""
    settings = settings or TransportSettings()
    previous = previous or {}
    q = np.asarray(quality, dtype=float)
    if q.shape != (len(rows), len(actions)) or not rows or not actions:
        raise ValueError('Quality must have one row per demand and one column per action.')
    if not np.isfinite(q).all() or (q < 0).any() or (q > 1).any():
        raise ValueError('Estimated quality must be finite and in [0, 1].')
    row_keys = [(int(r['proposal_id']), int(r['claim_index'])) for r in rows]
    action_keys = [a['action_id'] for a in actions]
    if len(set(row_keys)) != len(rows) or len(set(action_keys)) != len(actions):
        raise ValueError('Demand rows and concrete action IDs must be distinct.')
    demand = np.ones(len(rows), dtype=float)
    uniform = np.full(q.shape, 1.0 / len(actions))
    history = uniform.copy()
    for i, key in enumerate(row_keys):
        old = previous.get(key, {})
        aligned = np.array([old.get(action_id, 0.0) for action_id in action_keys])
        if aligned.sum() > 0:
            history[i] = ((1-settings.history_refresh) * aligned/aligned.sum()
                          + settings.history_refresh * uniform[i])
    cost = 1-q
    temperature = settings.entropy_weight + settings.history_weight
    log_reference = (settings.entropy_weight*np.log(uniform)
                     + settings.history_weight*np.log(history))/temperature
    log_kernel = log_reference - cost/temperature
    log_total = logsumexp(log_kernel, axis=1)
    log_scale = settings.demand_weight/(settings.demand_weight+temperature) * (np.log(demand)-log_total)
    plan = np.exp(log_kernel + log_scale[:, None])
    edges = [(i,j,float(np.minimum(q[i],q[j]).max()))
             for i in range(len(rows)) for j in range(i+1,len(rows))
             if rows[i]['claim_index']==rows[j]['claim_index']
             and np.minimum(q[i],q[j]).max()>0]
    iterations = 0
    solver = 'closed_form'
    if settings.graph_weight and edges:
        result = minimize(objective_gradient, plan.ravel(),
            args=(q.shape,cost,demand,uniform,history,edges,settings), jac=True,
            method='L-BFGS-B', bounds=[(1e-12,None)]*plan.size,
            options={'maxiter':300,'ftol':1e-12,'gtol':1e-7,'maxls':40})
        if not result.success:
            raise RuntimeError(f'Observation transport optimization failed: {result.message}')
        plan = result.x.reshape(q.shape)
        iterations, solver = int(result.nit), 'L-BFGS-B'
    scores = plan.sum(axis=0)
    selected = int(np.argmax(scores))
    objective, gradient = objective_gradient(plan.ravel(),q.shape,cost,demand,uniform,history,edges,settings)
    return {'status':'recommended','executed':False,'rows':rows,'action_ids':action_keys,
            'demand':demand.tolist(),'estimated_quality':q.tolist(),'cost':cost.tolist(),
            'uniform_reference':uniform.tolist(),'history_reference':history.tolist(),
            'plan':plan.tolist(),'action_scores':scores.tolist(),
            'selected_action_id':action_keys[selected], 'selected_action':actions[selected],
            'graph_edges':[{'first_row':i,'second_row':j,'weight':w} for i,j,w in edges],
            'settings':asdict(settings),'solver':solver,'iterations':iterations,
            'objective':objective,'max_gradient':float(np.abs(gradient).max()),
            'interpretation':'Weights recommend an observation; they are not probabilities that a claim is true.'}
