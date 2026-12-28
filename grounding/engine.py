"""The agent loop only coordinates state, model decisions and observations."""
from dataclasses import dataclass
import random

from .context import ContextBuilder
from .state import GroundingState
from .observation_advice import AcquisitionPolicyError


@dataclass(frozen=True)
class Settings:
    batch_size: int = 4
    verification_rounds: int = 5
    seed: int = 0
    claim_policy: str = 'dynamic'
    ignore_joint_observation: bool = False

    def __post_init__(self):
        if self.claim_policy not in ('dynamic', 'fixed'):
            raise ValueError('Claim policy must be dynamic or fixed.')


def batches(ids, size):
    if size < 1:
        raise ValueError("batch_size must be positive")
    return [ids[i:i+size] for i in range(0, len(ids), size)]


class Grounder:
    def __init__(self, decisions, visuals, recorder, settings=None, context=None, observation_advice=None,
                 image_merger=None):
        self.decisions, self.visuals, self.recorder = decisions, visuals, recorder
        self.settings = settings or Settings()
        self.context = context or ContextBuilder(include_object_boxes=False)
        self.observation_advice = observation_advice
        self.image_merger = image_merger or getattr(visuals, 'image_merger', None)

    async def finish(self, state, ids, reason):
        if len(ids) == 1:
            return state.result(ids[0], reason)
        if self.context.final_view_policy == 'evidence':
            if self.image_merger is None:
                raise ValueError('Evidence-based final selection requires the configured image encoder.')
            available, merge = await self.image_merger.merge(state.views.values())
            views, selection = self.context.select_final_images(state, ids, available)
            selection['image_merge'] = merge
        else:
            views, selection = self.context.select_final_images(state, ids)
        self.recorder.save('final_view_selection.json', selection)
        if not views:
            raise RuntimeError(
                f"Final visual selection has no images for candidate objects {list(ids)}. "
                "This sample must stop; a text-only fallback answer is not allowed."
            )
        payload = self.context.build(state, "final", ids, current_views=views, stop_reason=reason)
        choice = await self.decisions.ask("final", "final", payload, views)
        return state.result(choice, reason)

    async def acquire(self, state, key, tool, targets, context=(), observation_goal="", observation_kind=None,
                       proposed_action=None, proposed_actions=None):
        if proposed_actions is not None and len(proposed_actions) > 1:
            result = await self.visuals.acquire_proposals(key, state.record['scene_id'], proposed_actions,
                targets, context, state.identity_state, observation_goal, observation_kind, state.views)
        elif proposed_action is not None:
            result = await self.visuals.acquire_proposal(key, state.record['scene_id'], proposed_action,
                targets, context, state.identity_state, observation_goal, observation_kind, state.views)
        else:
            result = await self.visuals.acquire(key, state.record["scene_id"], tool, targets,
                                            context, state.identity_state, observation_goal,
                                            **({'observation_kind':observation_kind} if observation_kind is not None else {}))
        state.observation(result)
        return result["views"]

    async def run(self, record):
        state = GroundingState(record, self.recorder)
        self.recorder.event("run_started", record=record, settings=self.settings.__dict__)
        if not state.remaining:
            raise ValueError("The unchanged prefilter returned no object IDs; data/preparation must resolve this.")
        if len(state.remaining) == 1:
            return await self.finish(state, state.remaining, "single_prefilter_candidate")
        claims = await self.decisions.ask("claims", "claims", self.context.build(state, "claims"))
        state.set_claims(claims)

        original_pool = list(state.remaining)
        order = list(original_pool)
        random.Random(self.settings.seed).shuffle(order)
        for number, ids in enumerate(batches(order, self.settings.batch_size)):
            await self.acquire(state, f"initial-{number}", "local", ids)
            views = self.context.images(state, "batch", ids)
            if views:
                payload = self.context.build(state, "batch", ids, range(1, len(state.claims)+1))
                assessed = await self.decisions.ask(f"initial-{number}", "batch", payload, views)
                state.apply(assessed, "batch", views)
        state.filter_remaining()
        if len(state.remaining) <= 1:
            return await self.finish(state, state.remaining or original_pool,
                "single_after_initial_checks" if state.remaining else "all_rejected_initial_final_comparison")

        for step in range(self.settings.verification_rounds):
            payload = self.context.build(state, 'next')
            if self.settings.claim_policy == 'fixed':
                payload['fixed_claim_index'] = step % len(state.claims) + 1
            plan = await self.decisions.ask(f"next-{step}", "next", payload, [])
            if self.settings.claim_policy == 'fixed' and plan.claim_index != payload['fixed_claim_index']:
                raise ValueError('Planner did not respect the fixed claim index.')
            execution_plan = plan
            if self.settings.ignore_joint_observation and getattr(plan, 'observation_kind', None) == 'joint':
                # Preserve the model's recorded answer; only relax its same-image
                # requirement for proposal filtering and the visual route.
                execution_plan = plan.model_copy(update={'observation_kind': 'individual'})
                self.recorder.event('joint_observation_ignored', step=step,
                    claim_index=plan.claim_index, requested_kind='joint',
                    effective_kind='individual', context_object_ids=plan.context_object_ids)
            prior_pool = list(state.remaining)
            for number, ids in enumerate(batches(prior_pool, self.settings.batch_size)):
                advice_key = f"observe-{step}-{number}"
                recommendation = None
                try:
                    if self.observation_advice is not None:
                        recommendation = await self.observation_advice.before(advice_key, state, execution_plan, ids)
                    selected_action = (recommendation.get('selected_action') if recommendation is not None
                                        and self.observation_advice.execute else None)
                    selected_actions = (recommendation.get('selected_actions') if recommendation is not None
                                        and self.observation_advice.execute else None)
                    views = await self.acquire(state, advice_key, plan.tool, ids,
                                               plan.context_object_ids, plan.observation_goal,
                                               observation_kind=getattr(execution_plan, 'observation_kind', None),
                                               proposed_action=selected_action, proposed_actions=selected_actions)
                except Exception as exc:
                    if self.observation_advice is not None and self.observation_advice.failure_policy == 'stop':
                        self.observation_advice.failed(advice_key, state, ids, recommendation, exc)
                        raise AcquisitionPolicyError(f'Observation failed without fallback: {exc}') from exc
                    raise
                if views:
                    payload = self.context.build(state, "verify", ids, [plan.claim_index],
                        context_object_ids=plan.context_object_ids, step=step,
                        focus_claim=state.claims[plan.claim_index-1], current_views=views)
                    assessed = await self.decisions.ask(f"verify-{step}-{number}", "verify", payload, views)
                    state.apply(assessed, "verify", views)
                if self.observation_advice is not None:
                    self.observation_advice.after(advice_key, state, ids, views, recommendation)
            state.filter_remaining()
            if len(state.remaining) <= 1:
                return await self.finish(state, state.remaining or prior_pool,
                    "single_after_verification" if state.remaining else "all_rejected_final_comparison")
        return await self.finish(state, state.remaining, "verification_round_limit")
