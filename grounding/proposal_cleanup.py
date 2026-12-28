"""Group ScanRefer proposals before selecting a category, preserving Mask3D IDs."""

from dataclasses import dataclass
import numpy as np

from .rgbd import RGBDScene, visible_instances

MIN_POINTS = 40
NMS_IOU = 0.90
MIN_CONFIDENCE = 0.1


def xyz_box(points: np.ndarray) -> np.ndarray:
    """Return center XYZ and full side lengths in the input coordinate frame."""
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError(f"Expected nonempty N x 3 XYZ coordinates, got {points.shape}")
    low, high = points.min(axis=0), points.max(axis=0)
    box = np.concatenate(((low + high) / 2, high - low))
    if not np.isfinite(box).all():
        raise ValueError("The point cloud has non-finite bounding box coordinates")
    return box.astype(np.float64, copy=False)


def _first_overlap(box, kept):
    """Compare only with earlier representatives, regardless of class or score."""
    if not len(kept):
        return None
    centers, half = kept[:, :3], kept[:, 3:] / 2
    high = np.minimum(centers + half, box[:3] + box[3:] / 2)
    low = np.maximum(centers - half, box[:3] - box[3:] / 2)
    intersection = (high - low).clip(min=0).prod(axis=1)
    union = kept[:, 3:].prod(axis=1) + box[3:].prod() - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)
    matches = np.flatnonzero(iou >= NMS_IOU)
    return int(matches[0]) if matches.size else None


@dataclass
class ProposalGroups:
    catalog: list[dict]
    points: list[np.ndarray]
    # Each pair links a detection carrying this label to the ID used for drawing.
    members_by_label: dict[str, list[tuple[int, int]]]

    def candidates(self, scene: RGBDScene, labels: set[str]) -> dict[str, list[dict]]:
        """Share frame reads across queries, preserving representative order and IDs."""
        def required_ids(classes):
            return {pid for label in classes for pair in self.members_by_label[label] for pid in pair}

        checked = required_ids(labels)
        visible = visible_instances(scene, self.points, checked)

        def matches(label):
            # Both the matching member and the representative must have visual support.
            return {rep for member, rep in self.members_by_label[label] if member in visible and rep in visible}

        selected = {label: matches(label) for label in labels}
        fallback = set()
        if any(not ids for ids in selected.values()):
            # Only search other categories when no visible candidate matches a query.
            remaining = required_ids(self.members_by_label) - checked
            visible.update(visible_instances(scene, self.points, remaining))
            fallback = {rep for label in self.members_by_label for rep in matches(label)}
        return {
            label: [item for item in self.catalog if item["proposal_id"] in (ids or fallback)]
            for label, ids in selected.items()
        }


def group_proposals(points: list[np.ndarray], labels: list[str], scores: np.ndarray) -> ProposalGroups:
    """Walk original IDs in order and keep the first box of each group unchanged."""
    catalog = []
    boxes = np.empty((len(points), 6), dtype=np.float64)
    members_by_label = {}
    # Compare in the archive's precision so float32(0.1) fails the strict cutoff.
    above_cutoff = scores > MIN_CONFIDENCE
    for pid, (xyz, label, score) in enumerate(zip(points, labels, scores, strict=True)):
        if len(xyz) < MIN_POINTS:
            continue
        box = xyz_box(xyz)
        index = _first_overlap(box, boxes[: len(catalog)])
        if index is None:
            index = len(catalog)
            boxes[index] = box
            catalog.append(
                {
                    "proposal_id": pid,
                    "semantic_label": label,
                    "box": box.tolist(),
                    "objectness": float(score),
                }
            )
        # CLIP ranks every surviving label, even if none of its scores pass the cutoff.
        members = members_by_label.setdefault(label, [])
        if above_cutoff[pid]:
            members.append((pid, catalog[index]["proposal_id"]))
    return ProposalGroups(catalog, points, members_by_label)
