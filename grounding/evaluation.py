"""Score ScanRefer by box IoU and Nr3D by exact scene object ID."""

import numpy as np

from .data import validate_box


def iou(box, target):
    # Match the ScanRefer runner's float32 arithmetic, including threshold edges.
    a, b = (validate_box(value).astype(np.float32) for value in (box, target))
    lo = np.maximum(a[:3] - a[3:] / 2, b[:3] - b[3:] / 2)
    hi = np.minimum(a[:3] + a[3:] / 2, b[:3] + b[3:] / 2)
    intersection = np.prod(np.maximum(hi - lo, 0))
    union = np.prod(a[3:]) + np.prod(b[3:]) - intersection
    return float(intersection / union) if union > 0 else 0.0


def evaluate(predictions, references):
    unexpected = predictions.keys() - references.keys()
    if unexpected:
        raise ValueError(f"No references for predictions {sorted(unexpected)}")
    nr3d = next(iter(references.values()), {}).get("dataset") == "nr3d"
    rows = []
    for i, ref in sorted(references.items()):
        if (ref.get("dataset") == "nr3d") != nr3d:
            raise ValueError("Cannot mix ScanRefer and Nr3D scoring references")
        row = predictions.get(i, dict(case_index=i, scene_id=ref["scene_id"], status="missing"))
        if row["case_index"] != i or row["scene_id"] != ref["scene_id"]:
            raise ValueError(f"Case {i}: prediction belongs to another case or scene")
        if nr3d:
            oid = row.get("proposal_id")
            if (oid is not None) != (row["status"] == "prediction") or (
                oid is not None and (type(oid) is not int or oid < 0)
            ):
                raise ValueError(f"Case {i}: invalid Nr3D prediction or status")
            rows.append(dict(row, correct=oid == ref["target_id"], easy=ref["easy"], view_dep=ref["view_dep"]))
            continue
        box = row.get("pred_box")
        if (box is not None) != (row["status"] == "prediction"):
            raise ValueError(f"Case {i}: predicted box and status disagree")
        score = iou(box, ref["target_box"]) if box is not None else None
        rows.append(dict(row, iou=score, unique=ref["unique"]))
    counts = {
        "expected_total": len(rows),
        "completed": sum(r["status"] not in ("missing", "error") for r in rows),
        "no_prediction": sum(r["status"] != "prediction" for r in rows),
        "errors": sum(r["status"] == "error" for r in rows),
        "missing": sum(r["status"] == "missing" for r in rows),
    }
    counts["complete"] = not (counts["missing"] or counts["errors"])
    if nr3d:
        for split, field, value in (
            ("overall", None, None), ("easy", "easy", True), ("hard", "easy", False),
            ("view_dependent", "view_dep", True), ("view_independent", "view_dep", False),
        ):
            group = [r for r in rows if field is None or r[field] == value]
            correct = sum(r["correct"] for r in group)
            counts[split + "_count"] = len(group)
            counts[split + "_correct"] = correct
            counts[split + "_accuracy"] = correct / len(group) if group else None
        return rows, counts
    for split, condition in [("overall", None), ("unique", True), ("multiple", False)]:
        group = [r for r in rows if condition is None or r["unique"] == condition]
        counts[split + "_count"] = len(group)
        for threshold, label in ((0.25, "25"), (0.5, "50")):
            n = sum(r["iou"] is not None and r["iou"] >= threshold for r in group)
            counts[f"{split}_correct@{label}"] = n
            counts[f"{split}@{label}"] = n / len(group) if group else None
    return rows, counts
