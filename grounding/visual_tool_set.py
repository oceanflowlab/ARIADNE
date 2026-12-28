"""Allowed concrete visual tools for a frozen evaluation run."""

TOOL_SETS = {
    'all': ('local', 'stitch', 'render'),
    'local': ('local',),
    'local-stitch': ('local', 'stitch'),
    'local-render': ('local', 'render'),
}

VIEW_TO_TOOL = {'local': 'local', 'stitched_rgb': 'stitch', 'render_medium': 'render'}


def allowed_tools(name):
    try:
        return TOOL_SETS[name]
    except KeyError as exc:
        raise ValueError(f'Unknown visual tool set: {name!r}') from exc


def tool_set_from_flags(flags):
    values = []
    for index, flag in enumerate(flags):
        if flag == '--visual-tool-set':
            if index + 1 >= len(flags):
                raise ValueError('--visual-tool-set requires a value.')
            values.append(flags[index + 1])
        elif flag.startswith('--visual-tool-set='):
            values.append(flag.partition('=')[2])
    if len(values) > 1:
        raise ValueError('--visual-tool-set may occur only once.')
    name = values[0] if values else 'all'
    allowed_tools(name)
    return name


def require_tool(tool, allowed):
    if tool not in allowed:
        raise ValueError(f'Visual tool {tool!r} is disabled; allowed tools: {list(allowed)}')


def require_views(views, allowed):
    for view in views:
        kind = view['kind']
        if kind not in VIEW_TO_TOOL:
            raise ValueError(f'Unknown visual view kind {kind!r} for {view.get("view_id")}')
        require_tool(VIEW_TO_TOOL[kind], allowed)
