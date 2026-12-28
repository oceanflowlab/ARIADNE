"""Select observations with Online Evidence Transport (OET) and record the decision."""
from copy import deepcopy
from dataclasses import asdict
import json
import sys
import traceback

from .observation_transport import TransportSettings, recommend, select_action_set
from .image_selection import equivalent_view_ids
from .recorder import digest
from .visual_tool_set import TOOL_SETS, VIEW_TO_TOOL


class AcquisitionPolicyError(RuntimeError):
    """Observation acquisition failed with fallback disabled."""


def known_view_actions(state, required, allowed=('local', 'stitch', 'render')):
    """Offer only already-observed images, before this acquisition takes place."""
    relevant=[deepcopy(v) for v in state.views.values()
              if VIEW_TO_TOOL[v['kind']] in allowed and set(v.get('drawn_ids',[])) & set(required)]
    if not relevant: return []
    # Group by the original tool kind; do not relabel several photographs as a panorama.
    groups={}
    for view in relevant:
        groups.setdefault(view['kind'],[]).append(view)
    actions=[]
    for kind,views in groups.items():
        tool='render' if kind=='render_medium' else 'stitch' if kind=='stitched_rgb' else 'local'
        parameters={'image_paths':[v['image_path'] for v in views], 'view_ids':[v['view_id'] for v in views]}
        geometry={str(pid):0.0 for pid in required}
        for view in views:
            # A mark is not full visibility. Where no numeric metric is present,
            # use an explicitly recorded neutral estimate, never claim a measurement.
            records=view.get('metadata',{}).get('records',view.get('metadata',{}).get('annotation',{}).get('records',[]))
            records={r.get('proposal_id'):r for r in records}
            for pid in set(required)&set(view.get('drawn_ids',[])):
                item=records.get(pid,{})
                score=item.get('visible_point_fraction',item.get('best_source_depth_support_fraction',.5))
                geometry[str(pid)]=max(geometry[str(pid)],float(max(0.,min(1.,score))))
        identity={'tool':'cached_'+tool,'scene_id':state.record['scene_id'],'parameters':parameters}
        actions.append({**identity,'action_id':digest(identity),'proposal_ids':required,
            'geometric_quality':geometry,'fidelity_prior':{'local':1.,'stitch':.9,'render':.75}[tool],
            'joint_estimated':any(set(required)<=set(v.get('drawn_ids',[])) and
                                 v.get('metadata',{}).get('single_camera_view') is not False for v in views),
            'generated_images':False,'details':{'source':'already observed pictures',
                'missing_numeric_visibility_uses_prior':.5},'execution_status':'already available'} )
    return actions


def quality_matrix(targets, context, actions):
    """Reference IDs are requested context, never hard-coded semantic participants."""
    values=[]
    for pid in targets:
        row=[]
        for action in actions:
            geometry=action['geometric_quality']
            required=[pid]+[other for other in context if other!=pid]
            score=min((geometry.get(str(other),0.) for other in required),default=0.)
            row.append(float(score*action['fidelity_prior']))
        values.append(row)
    return values


def discount_repeated_evidence(rows, actions, quality, seen_views, action_views, discount):
    """Discount image reuse for the same object and claim, without changing judgments.

    Cached bundles declare their image IDs. For other actions, only an actually
    executed action can supply known image IDs; unexecuted actions remain unknown.
    """
    known = [set(a.get('parameters', {}).get('view_ids', action_views.get(a['action_id'], [])))
             for a in actions]
    overlap = []
    adjusted = []
    for row, scores in zip(rows, quality):
        seen = set(seen_views.get((row['proposal_id'], row['claim_index']), ()))
        repeated = [len(ids & seen) / len(ids) if ids else 0.0 for ids in known]
        overlap.append(repeated)
        adjusted.append([score * (1.0 - discount * fraction)
                         for score, fraction in zip(scores, repeated)])
    return adjusted, {'discount': discount, 'previously_provided_fraction': overlap,
        'known_action_view_ids': {a['action_id']: sorted(ids) for a, ids in zip(actions, known)},
        'interpretation': 'Unknown action images receive no repetition discount; novelty is not guaranteed.'}


class ObservationAdvice:
    """The engine executes a recommendation only when explicitly configured."""
    def __init__(self, provider, recorder, settings=None, execute=False, repeated_evidence_discount=0.0,
                 max_actions=1, min_relative_gain=0.0, failure_policy='legacy'):
        if failure_policy not in ('legacy', 'stop'):
            raise ValueError('Unknown observation failure policy.')
        if not 0.0 <= repeated_evidence_discount <= 1.0:
            raise ValueError('Repeated-evidence discount must be between zero and one.')
        self.provider,self.recorder=provider,recorder
        self.settings=settings or TransportSettings()
        self.execute=execute
        self.previous={}
        self.repeated_evidence_discount=repeated_evidence_discount
        self.seen_views={}
        if max_actions < 1 or min_relative_gain < 0:
            raise ValueError('Action count must be positive and minimum relative gain nonnegative.')
        self.max_actions, self.min_relative_gain = max_actions, min_relative_gain
        self.failure_policy = failure_policy

    def remember(self, recommendation):
        if recommendation.get('status')!='recommended' or 'plan' not in recommendation: return
        for row, weights in zip(recommendation['rows'],recommendation['plan']):
            self.previous[(row['proposal_id'],row['claim_index'])]=dict(zip(recommendation['action_ids'],weights))

    async def before(self, key, state, plan, targets):
        mode='execute' if self.execute else 'record_only'
        inputs={'mode':mode,'claim_index':plan.claim_index,
                'claim':state.claims[plan.claim_index-1], 'targets':list(targets),
                'context_object_ids':list(plan.context_object_ids),
                'observation_kind':getattr(plan,'observation_kind','individual'),
                'observation_goal':plan.observation_goal,
                'judgments':deepcopy({pid:state.judgments[pid] for pid in targets}),
                'previously_observed_view_ids':list(state.views),'settings':asdict(self.settings),
                'allowed_visual_tools':list(getattr(getattr(self.provider,'shared',None),
                    'allowed_visual_tools',TOOL_SETS['all']))}
        if self.failure_policy != 'legacy':
            inputs['proposal_failure_policy'] = self.failure_policy
        if self.max_actions > 1:
            inputs['action_selection']={'max_actions':self.max_actions,
                                        'min_relative_gain':self.min_relative_gain}
        action_views={}
        if self.repeated_evidence_discount:
            for pid in targets:
                key_pair=(pid,plan.claim_index)
                self.seen_views.setdefault(key_pair,set()).update(
                    state.judgments[pid][plan.claim_index].get('provided_view_ids',[]))
                for vid in state.judgments[pid][plan.claim_index].get('provided_view_ids',[]):
                    if vid in state.views:
                        self.seen_views[key_pair].update(equivalent_view_ids(state.views[vid]))
            action_views={entry['recommended_action_id']:list(entry['view_ids'])
                          for parent in state.tool_history
                          for entry in parent.get('action_observations',[parent])
                          if entry.get('recommendation_executed') and entry.get('view_ids')}
            inputs.update(repeated_evidence_discount=self.repeated_evidence_discount,
                provided_view_history={str(pid):sorted(self.seen_views[(pid,plan.claim_index)]) for pid in targets},
                executed_action_view_ids=action_views)
        completed=self.recorder.checkpoint('advice',key,inputs)
        if completed is not None:
            self.remember(completed['output'])
            return completed['output']
        # Recommendations are optional instrumentation. Failures are recorded and
        # printed immediately, then the original visual route still executes.
        try:
            with self.recorder.operation('advice',key,inputs) as op:
                required=sorted(set(targets)|set(plan.context_object_ids))
                already_available=known_view_actions(state,required,inputs['allowed_visual_tools'])
                proposals=await self.provider.propose(state.record['scene_id'],required)
                actions=already_available+proposals['actions']
                op.artifact('candidate_actions',{'actions':actions,'provider':proposals})
                # Preserve current requested coverage preferences before scoring.
                feasible=[a for a in actions if all(a['geometric_quality'].get(str(pid),0)>0 for pid in required)
                          and (inputs['observation_kind']!='joint' or a['joint_estimated'])]
                compared=feasible or actions
                if not compared:
                    if self.failure_policy == 'stop':
                        raise AcquisitionPolicyError('No concrete proposal exists; alternative acquisition is disabled.')
                    output={'status':'unavailable','reason':'No concrete advisory proposal was available.',
                            'executed':False,'provider_errors':proposals.get('errors',[])}
                else:
                    rows=[{'proposal_id':pid,'claim_index':plan.claim_index,
                           'previous_answer':state.judgments[pid][plan.claim_index]['answer']} for pid in targets]
                    quality=quality_matrix(targets,plan.context_object_ids,compared)
                    if self.repeated_evidence_discount:
                        adjusted,novelty=discount_repeated_evidence(rows,compared,quality,
                            self.seen_views,action_views,self.repeated_evidence_discount)
                        output=recommend(rows,compared,adjusted,self.previous,self.settings)
                        output.update(raw_estimated_quality=quality,repeated_evidence=novelty)
                    else:
                        output=recommend(rows,compared,quality,self.previous,self.settings)
                    if self.max_actions > 1:
                        output.update(select_action_set(output,compared,self.max_actions,self.min_relative_gain))
                    output.update(coverage_filter='full estimated requested coverage' if feasible else 'partial proposals only',
                                  compared_action_count=len(compared),proposed_action_count=len(actions),
                                  provider_errors=proposals.get('errors',[]),mode=mode)
                op.complete(output)
                self.remember(output)
                return output
        except Exception as exc:
            error={'status':'error','type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc(),
                   'executed':False,'actual_route_unchanged':self.failure_policy == 'legacy',
                   'proposal_failure_policy':self.failure_policy}
            print('[observation-advice] '+json.dumps(error),file=sys.stderr,flush=True)
            self.recorder.save(f'advice_errors/{key}.json',error)
            self.recorder.event('observation_advice_error',key=key,error=error)
            if self.failure_policy == 'stop':
                raise AcquisitionPolicyError(f'Proposal selection failed; no fallback: {exc}') from exc
            return error

    def failed(self, key, state, targets, recommendation, error):
        selected=(recommendation or {}).get('selected_action')
        actual=({'tool':selected['tool'].removeprefix('cached_'), 'status':'error', 'view_ids':[],
                 'recommended_action_id':selected['action_id'], 'recommendation_executed':False,
                 'fallback_used':False} if selected else None)
        self.recorder.save(f'advice_feedback/{key}.json',{
            'recommendation_status':(recommendation or {}).get('status','error'),
            'recommended_action_id':selected['action_id'] if selected else None,
            'recommendation_executed':False,'actual_observation':actual,'actual_views':[],
            'judgments_after_actual_observation':deepcopy({pid:state.judgments[pid] for pid in targets}),
            'acquisition_failed':True,'fallback_used':False,'error':str(error),
            'actual_selection_policy':'terminal failure; no alternative action',
            'counterfactual_outcome':'No alternative was executed.'})

    def after(self, key, state, targets, views, recommendation):
        actual=deepcopy(state.tool_history[-1]) if state.tool_history else None
        executed=bool(actual and actual.get('recommendation_executed'))
        feedback={
            'recommendation_status':recommendation['status'],
            'recommended_action_id':recommendation.get('selected_action_id'),
            'recommendation_executed':executed,
            'actual_selection_policy':'selected concrete proposal' if executed else 'unchanged mainline visual route',
            'actual_observation':actual,
            'counterfactual_outcome':'Selected action was executed; alternatives remain unknown.' if executed
                                      else 'Unknown: the suggested action was not executed.'}
        if self.recorder.full_trace:
            feedback.update(actual_views=deepcopy(list(views)),
                judgments_after_actual_observation=deepcopy({pid:state.judgments[pid] for pid in targets}))
        if actual and actual.get('action_observations'):
            parts=actual['action_observations']
            feedback.update(
                recommended_action_ids=recommendation.get('selected_action_ids',[]),
                selected_action_count=len(parts),
                executed_action_count=sum(part['recommendation_executed'] for part in parts),
                actual_selection_policy='selected proposal set with per-action execution records',
                counterfactual_outcome='Execution of each selected action is recorded; alternatives remain unknown.')
        self.recorder.save(f'advice_feedback/{key}.json',feedback)
