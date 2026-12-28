"""Short per-image annotation facts; never infer claim truth or visibility labels."""


IMAGE_TYPES = {
    'local': 'original photograph', 'stitched_rgb': 'stitched photographs',
    'render_medium': 'rendered 3D scene', 'layout_map': 'schematic scene layout',
    'cutaway': 'cutaway rendering',
}


def geometry_notes(view, requested_ids):
    metadata = view.get('metadata', {})
    annotation = metadata.get('annotation', metadata)
    output_size = annotation.get('annotation_layout', {}).get('output_size', metadata.get('output_size'))
    notes = []
    for row in annotation.get('records', []):
        pid = row['proposal_id']
        if pid not in requested_ids or pid not in view['drawn_ids']:
            continue
        facts = []
        if row.get('components', 1) > 1:
            facts.append('projected support consists of separate regions')
        box = row.get('bbox')
        if box and output_size:
            width, height = output_size
            if box[0] <= 0 or box[1] <= 0 or box[2] >= width-1 or box[3] >= height-1:
                facts.append('the annotation box touches the image edge')
        if row.get('partial_depth_support'):
            facts.append('the tool reports partial depth consistency among the in-frame points')
        if facts:
            notes.append(f"Object {pid}: " + '; '.join(facts) + '.')
    return notes


def describe_image(view, payload, number, count):
    """Describe this image using only the current request and recorded geometry."""
    metadata = view.get('metadata', {})
    requested = set(payload.get('candidate_ids', [])) | set(payload.get('context_object_ids', []))
    marked = list(view['drawn_ids'])
    description = {
        'image_number': number, 'image_count': count,
        'image_type': IMAGE_TYPES[view['kind']],
        'object_ids_marked': marked,
        'requested_object_ids_not_marked': sorted(requested - set(marked)),
    }
    if metadata.get('local_mode') in {'projected_canvas', 'legacy_canvas'}:
        description.update(image_type='separate original photographs stacked vertically',
                           canvas_object_id=metadata['canvas_object_id'], single_camera_view=False)
        if 'panel_count' in metadata:
            description['panel_count'] = metadata['panel_count']
        if metadata['local_mode'] == 'legacy_canvas':
            description['identity_method'] = 'object ID is supplied by the image-to-object mapping; every red box identifies that object, without a printed number'
    notes = geometry_notes(view, requested)
    if notes:
        description['geometry_notes'] = notes
    return description
