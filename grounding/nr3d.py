"""Construct Nr3D instances from ScanNet while retaining the original object IDs."""

from pathlib import Path

import numpy as np

from .scanrefer import read_scene_instances


def scene_instances(scans: Path, scene: str) -> tuple[list[np.ndarray], dict[int, str]]:
    groups, segments, vertices = read_scene_instances(scans, scene)
    # IDs index the original scene, including gaps left by excluded surfaces.
    segments, inverse = np.unique(segments, return_inverse=True)
    by_segment = {int(segment): i for i, segment in enumerate(segments)}
    assignment = np.full(len(segments), -1, dtype=np.int64)
    labels = {}
    for group in groups:
        oid = group.objectId
        if oid in labels or oid >= len(vertices):
            raise ValueError(f"{scene}: invalid or duplicate object ID {oid}")
        labels[oid] = group.label
        for segment in group.segments:
            slot = by_segment.get(segment)
            if slot is None or assignment[slot] != -1:
                raise ValueError(f"{scene}/{oid}: missing or repeated segment {segment}")
            assignment[slot] = oid

    names = {i: labels[i] for i in sorted(labels) if labels[i] not in {"wall", "floor", "ceiling"}}
    if not names:
        raise ValueError(f"{scene}: no eligible Nr3D objects")
    point_ids = assignment[inverse]
    clouds = [vertices[:0]] * (max(names) + 1)
    for oid in names:
        clouds[oid] = vertices[point_ids == oid]
    return clouds, names
