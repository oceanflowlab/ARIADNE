"""Image identity merging and optional final selection from recorded observations."""
import asyncio
from copy import deepcopy
import hashlib
from pathlib import Path


def equivalent_view_ids(view):
    return list(dict.fromkeys([view['view_id'], *view.get('equivalent_view_ids', [])]))


def current_image_numbers(views):
    numbers = {view['view_id']: i for i, view in enumerate(views, 1)}
    for i, view in enumerate(views, 1):
        for identity in equivalent_view_ids(view):
            numbers.setdefault(identity, i)
    return numbers


class ImageMerger:
    """Merge identical encoded images only when their object identity annotations agree."""
    def __init__(self, image_encoder, hash_provider=None):
        self.encode_image = image_encoder
        self.hash_provider = hash_provider
        self.cache = {}

    async def hashes(self, views):
        if self.hash_provider is not None:
            return await self.hash_provider(views)
        def calculate():
            signatures = []
            for view in views:
                path = Path(view['image_path'])
                stamp = (str(path), path.stat().st_size, path.stat().st_mtime_ns)
                if stamp not in self.cache:
                    encoded = self.encode_image(str(path))
                    self.cache[stamp] = hashlib.sha256(encoded.encode()).hexdigest()
                signatures.append(self.cache[stamp])
            return signatures
        return await asyncio.to_thread(calculate)

    async def merge(self, views):
        views = list(views)
        signatures = await self.hashes(views)
        unique, positions, aliases = [], {}, {}
        for view, signature in zip(views, signatures):
            metadata = view.get('metadata', {})
            identity = (signature, view['kind'], tuple(sorted(view['drawn_ids'])),
                        metadata.get('canvas_object_id'))
            if identity not in positions:
                positions[identity] = len(unique)
                unique.append(deepcopy(view))
            kept = unique[positions[identity]]
            all_ids = list(dict.fromkeys([*equivalent_view_ids(kept), *equivalent_view_ids(view)]))
            if len(all_ids) > 1:
                kept['equivalent_view_ids'] = all_ids
            if 'requested_ids' in view or 'requested_ids' in kept:
                kept['requested_ids'] = sorted(set(kept.get('requested_ids', [])) |
                                               set(view.get('requested_ids', [])))
            aliases.update({identity: kept['view_id'] for identity in all_ids})
        return unique, {'input_images': len(views), 'output_images': len(unique),
                        'duplicate_images_removed': len(views)-len(unique),
                        'view_id_to_retained_view_id': aliases}


def visibility_score(view, proposal_id):
    """Use the same numeric metadata and neutral fallback as cached observation proposals."""
    metadata = view.get('metadata', {})
    records = metadata.get('records', metadata.get('annotation', {}).get('records', []))
    row = next((item for item in records if item.get('proposal_id') == proposal_id), {})
    return float(max(0., min(1., row.get('visible_point_fraction',
                                      row.get('best_source_depth_support_fraction', .5)))))


def select_final_evidence(views, candidate_ids, judgments, max_images=0, fallback=()):
    """Cover candidate identities, then retain complete model-cited image bundles."""
    views, candidate_ids = list(views), list(candidate_ids)
    by_id = {view['view_id']: view for view in views}
    aliases = {identity: view['view_id'] for view in views for identity in equivalent_view_ids(view)}
    order = {view['view_id']: i for i, view in enumerate(views)}
    requested_limit = max_images or max(4, 2*len(candidate_ids))
    selected, identity_choices, missing_marks = [], {}, []

    for pid in candidate_ids:
        already = next((vid for vid in selected if pid in by_id[vid]['drawn_ids']), None)
        if already is not None:
            identity_choices[str(pid)] = already
            continue
        options = [view for view in views if pid in view['drawn_ids']]
        if not options:
            missing_marks.append(pid)
            continue
        def identity_score(view):
            metadata = view.get('metadata', {})
            own_canvas = (metadata.get('local_mode') in {'projected_canvas', 'legacy_canvas'}
                          and metadata.get('canvas_object_id') == pid)
            return (own_canvas, visibility_score(view, pid),
                    view['kind'] == 'local', order[view['view_id']])
        best = max(options, key=identity_score)['view_id']
        selected.append(best)
        identity_choices[str(pid)] = best

    identity_count = len(selected)
    effective_limit = max(requested_limit, identity_count)
    claim_ids = sorted({cid for pid in candidate_ids for cid in judgments[pid]})
    focus_claims = set()
    for cid in claim_ids:
        answers = {judgments[pid][cid]['answer'] for pid in candidate_ids if cid in judgments[pid]}
        if len(answers) > 1 or answers & {'uncertain', 'not_checked'}:
            focus_claims.add(cid)
    bundles = []
    for pid in candidate_ids:
        for cid, judgment in judgments[pid].items():
            cited = judgment.get('evidence_view_ids', [])
            if not cited:
                continue
            available = list(dict.fromkeys(aliases[vid] for vid in cited if vid in aliases))
            unavailable = [vid for vid in cited if vid not in aliases]
            bundles.append({'proposal_id': pid, 'claim_index': cid,
                            'disambiguating': cid in focus_claims, 'view_ids': available,
                            'unavailable_view_ids': unavailable})

    while len(selected) < effective_limit:
        options = []
        for index, bundle in enumerate(bundles):
            if bundle['unavailable_view_ids']:
                continue
            additions = [vid for vid in bundle['view_ids'] if vid not in selected]
            if additions and len(selected)+len(additions) <= effective_limit:
                options.append(((bundle['disambiguating'], -len(additions), -index), additions))
        if not options:
            break
        selected.extend(max(options, key=lambda item: item[0])[1])

    fallback_used = not selected
    if fallback_used:
        selected = list(dict.fromkeys(aliases[v['view_id']] for v in fallback
                                     if v['view_id'] in aliases))[-requested_limit:]
    for bundle in bundles:
        bundle['fully_attached'] = (not bundle['unavailable_view_ids']
                                    and set(bundle['view_ids']) <= set(selected))
    result = [by_id[vid] for vid in selected]
    return result, {'policy': 'evidence', 'requested_max_images': requested_limit,
                    'effective_max_images': effective_limit,
                    'identity_views_exceed_requested_limit': identity_count > requested_limit,
                    'identity_choices': identity_choices, 'candidate_ids_without_marked_image': missing_marks,
                    'priority_claim_indices': sorted(focus_claims), 'claim_evidence_bundles': bundles,
                    'selected_view_ids': selected, 'no_identity_image_fallback': fallback_used,
                    'interpretation': 'Uses observed annotations and model-declared citations, not verified claim truth.'}
