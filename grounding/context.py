"""Send task information and latest judgments; keep acquisition logs in Recorder."""
from .image_selection import current_image_numbers, select_final_evidence


FINAL_SELECTION_REASONS = {
    'verification_round_limit': 'The planned verification rounds are complete. Select one candidate using the accumulated judgments and images.',
    'all_rejected_initial_final_comparison': 'Initial checks rejected every candidate. Reconsider the supplied original candidates and select the best overall match.',
    'all_rejected_final_comparison': 'The last verification round rejected every remaining candidate. Reconsider the supplied candidates from before that round and select the best overall match.',
}


def objects_for_model(objects, include_box=True):
    return [{"proposal_id": c["proposal_id"], "semantic_label": c.get("semantic_label", ""),
             **({"box": [round(float(x), 3) for x in c["box"]]} if include_box and c.get("box") is not None else {})}
             for c in objects]


def judgment_for_model(judgment, current_view_numbers=None):
    """Keep the literal answer/reason and resolve earlier image positions by stable ID."""
    result = {'answer': judgment['answer'], 'reason': judgment.get('reason', '')}
    if current_view_numbers is not None and 'provided_view_ids' in judgment:
        provided = judgment['provided_view_ids']
        cited = judgment.get('evidence_view_ids', [])
        result.update(
            evidence_image_numbers=[current_view_numbers[vid] for vid in cited
                                    if vid in current_view_numbers],
            evidence_images_not_in_current_input=sum(vid not in current_view_numbers
                                                     for vid in cited),
            previous_image_number_map={str(i): current_view_numbers.get(vid)
                                       for i, vid in enumerate(provided, 1)})
    return result


class ContextBuilder:
    def __init__(self, include_object_boxes=True, minimal_observation_context=False,
                 final_view_policy='recent', final_max_images=0):
        if final_view_policy not in {'recent', 'evidence'} or final_max_images < 0:
            raise ValueError('Choose recent/evidence final views and a nonnegative image limit.')
        self.include_object_boxes = include_object_boxes
        self.minimal_observation_context = minimal_observation_context
        self.final_view_policy = final_view_policy
        self.final_max_images = final_max_images

    def build(self, state, stage, candidate_ids=None, claim_indices=None, current_views=(), **extra):
        if stage == "claims":
            return {"query": state.record["query"]}
        ids = list(state.remaining if candidate_ids is None else candidate_ids)
        context_ids = list(extra.get('context_object_ids', []))
        payload = {'query': state.record['query'], 'claims': list(state.claims),
                   'candidate_ids': ids}
        catalog = state.record["scene_catalog"]
        if stage == 'next':
            payload['scene_catalog'] = objects_for_model(catalog, self.include_object_boxes)
            payload['unresolved_claim_indices'] = [i for i in range(1, len(state.claims)+1)
                if any(state.judgments[pid][i]['answer'] in {'not_checked', 'uncertain'} for pid in ids)]
        else:
            relevant = set(ids) | set(context_ids)
            payload['objects'] = objects_for_model(
                [c for c in catalog if c['proposal_id'] in relevant], self.include_object_boxes)
        if stage in {'next', 'verify', 'final'}:
            # Preserve the model's words. Resolve image references separately;
            # a cited image that is not attached is never assigned a new identity.
            current_view_numbers = (current_image_numbers(current_views)
                                    if stage in {'verify', 'final'} else None)
            payload['ledger'] = {pid: {i: judgment_for_model(result, current_view_numbers)
                                       for i, result in state.judgments[pid].items()}
                                  for pid in ids}
        if claim_indices is not None:
            payload['claim_indices'] = list(claim_indices)
        if stage in {'batch', 'verify'}:
            payload['context_object_ids'] = context_ids
        if stage == 'verify':
            payload['focus_claim'] = state.claims[payload['claim_indices'][0]-1]
        if stage == 'final':
            reason = FINAL_SELECTION_REASONS.get(extra.get('stop_reason'))
            if reason:
                payload['selection_reason'] = reason
        return payload

    def images(self, state, stage, ids, current=()):
        if stage == 'final' and self.final_view_policy == 'evidence':
            return self.select_final_images(state, ids)[0]
        return self._default_images(state, stage, ids, current)

    def select_final_images(self, state, ids, available_views=None):
        fallback = self._default_images(state, 'final', ids)
        if self.final_view_policy == 'recent':
            return fallback, {'policy': 'recent', 'selected_view_ids': [v['view_id'] for v in fallback]}
        return select_final_evidence(
            state.views.values() if available_views is None else available_views,
            ids, state.judgments, self.final_max_images, fallback)

    def _default_images(self, state, stage, ids, current=()):
        if stage in {"claims", "next"}:
            return []  # Claim decomposition and planning use text and the current judgments.
        if stage == "verify":
            return list(current)
        wanted = set(ids)
        related = [v for v in state.views.values()
                   if wanted.intersection(v.get("requested_ids", v.get("drawn_ids", [])))]
        if related and all(v.get('metadata', {}).get('local_mode') in {'legacy_canvas', 'projected_canvas'} for v in related):
            canvases = {v['metadata']['canvas_object_id']: v for v in related
                      if v.get('metadata', {}).get('local_mode') in {'legacy_canvas', 'projected_canvas'}}
            return [canvases[pid] for pid in ids if pid in canvases]
        if stage == "batch":
            return [v for v in related if v["kind"] in {"local", "render_medium"}]
        return related[-max(4, 2*len(ids)):]
