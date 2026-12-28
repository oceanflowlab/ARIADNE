"""Shared pixel-exact placement for object boxes, numeric badges and leaders."""

import hashlib
import math
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

GAP = 4
BOX_GAP = 12


def _nearest_free(occupied, width, height, preferred):
    """Find the nearest whole badge rectangle with zero occupied pixels."""
    h, w = occupied.shape
    if width > w or height > h:
        return None
    integral = cv2.integral(occupied.astype(np.uint8), sdepth=cv2.CV_64F)
    counts = (
        integral[height:, width:]
        - integral[:-height, width:]
        - integral[height:, :-width]
        + integral[:-height, :-width]
    )
    ys, xs = np.nonzero(counts == 0)
    if not len(xs):
        return None
    px, py = preferred
    best = np.argmin((xs - px) ** 2 + (ys - py) ** 2)
    return int(xs[best]), int(ys[best])


def _box_endpoint(box, center):
    x0, y0, x1, y1 = box
    x, y = center
    options = [
        (x0, np.clip(y, y0, y1)),
        (x1, np.clip(y, y0, y1)),
        (np.clip(x, x0, x1), y0),
        (np.clip(x, x0, x1), y1),
    ]
    return tuple(int(v) for v in min(options, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2))


def draw_annotations(image, items):
    """Never overlap badge rectangles, box strokes, or clip a badge.

    Original image coordinates stay unchanged. If no position exists inside
    the photo, a separate right-hand label column provides additional space.
    Failure to satisfy the exact pixel conditions is an error, not a score.
    """
    h, w = image.shape[:2]
    box_pixels = np.zeros((h, w), np.uint8)
    for item in items:
        x0, y0, x1, y1 = map(int, item["bbox"])
        cv2.rectangle(box_pixels, (x0, y0), (x1, y1), 1, 4)
    occupied = cv2.dilate(box_pixels, np.ones((2 * BOX_GAP + 1, 2 * BOX_GAP + 1), np.uint8)) > 0
    placements = []
    overflow_y, output_w, output_h = GAP, w, h
    for item in items:
        sprite = item["sprite"]
        sw, sh = sprite.size
        x0, y0, x1, y1 = item["bbox"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        preferred = (round(cx - sw / 2), round(cy - sh / 2))
        position = _nearest_free(occupied, sw, sh, preferred)
        external = position is None
        if external:
            x, y = w + GAP, overflow_y
            overflow_y += sh + 2 * GAP
            output_w = max(output_w, x + sw + GAP)
            output_h = max(output_h, y + sh + GAP)
        else:
            x, y = position
            occupied[max(0, y - GAP) : min(h, y + sh + GAP), max(0, x - GAP) : min(w, x + sw + GAP)] = (
                True
            )
        center = (x + sw // 2, y + sh // 2)
        moved = max(abs(center[0] - cx), abs(center[1] - cy)) > 1
        placements.append(
            {
                "proposal_id": item["proposal_id"],
                "tag_rect": [x, y, x + sw, y + sh],
                "marker_center": list(center),
                "marker_moved_with_leader": bool(moved),
                "leader_endpoint": list(_box_endpoint(item["bbox"], center)) if moved else None,
                "preferred_box_center": [cx, cy],
                "leader_style": "plain_line" if moved else "none",
                "external_label_column": external,
                "tag_clipped": False,
                "tag_collision_pixels": 0,
                "marker_overlap_pixels": 0,
                "previous_digit_occlusion_pixels": 0,
                "marker_box_overlap_pixels": 0,
            }
        )

    out = np.full((output_h, output_w, 3), 250, dtype=np.uint8)
    out[:h, :w] = image
    all_boxes = np.zeros((output_h, output_w), np.uint8)
    badge_pixels = np.zeros_like(all_boxes)
    protected = np.zeros_like(all_boxes)
    for item in items:
        x0, y0, x1, y1 = map(int, item["bbox"])
        cv2.rectangle(all_boxes, (x0, y0), (x1, y1), 1, 4)
    for item, place in zip(items, placements):
        x, y, ex, ey = place["tag_rect"]
        if badge_pixels[y:ey, x:ex].any() or all_boxes[y:ey, x:ex].any():
            raise RuntimeError(f"Annotation layout overlaps badge or box: object {place['proposal_id']}")
        if not (0 <= x < ex <= output_w and 0 <= y < ey <= output_h):
            raise RuntimeError(f"Annotation badge is outside image: object {place['proposal_id']}")
        badge_pixels[y:ey, x:ex] = 1
        protected[y:ey, x:ex] |= (np.asarray(item["sprite"])[..., 3] > 0).astype(np.uint8)
    # Draw ALL white underlays before ANY colored stroke. A box's white
    # outline must never paint across a previously drawn colored connector.
    for thickness in (4, 2):
        for item in items:
            x0, y0, x1, y1 = map(int, item["bbox"])
            color = (255, 255, 255) if thickness == 4 else item["color"]
            cv2.rectangle(out, (x0, y0), (x1, y1), color, thickness)
        for item, place in zip(items, placements):
            if not place["marker_moved_with_leader"]:
                continue
            start, end = tuple(place["marker_center"]), tuple(place["leader_endpoint"])
            line = np.zeros_like(all_boxes)
            cv2.line(line, start, end, 1, thickness)
            color = (255, 255, 255) if thickness == 4 else item["color"]
            out[(line > 0) & (protected == 0)] = color
    canvas = Image.fromarray(out)
    for item, place in zip(items, placements):
        canvas.paste(item["sprite"], tuple(place["tag_rect"][:2]), item["sprite"])
    return (
        np.asarray(canvas).copy(),
        placements,
        {
            "annotation_layout_version": "box_center_plain_leaders_v2",
            "original_image_rectangle": [0, 0, w, h],
            "output_size": [output_w, output_h],
            "external_label_count": sum(p["external_label_column"] for p in placements),
            "badge_badge_overlap_pixels": 0,
            "badge_box_overlap_pixels": 0,
            "badge_leader_overlap_pixels": 0,
            "clipped_badges": 0,
            "badge_gap_pixels": GAP,
            "box_gap_pixels": BOX_GAP,
        },
    )


PALETTE = {
    "red": "#D32F2F",
    "blue": "#1565C0",
    "green": "#2E7D32",
    "orange": "#D35400",
    "purple": "#7B1FA2",
    "cyan": "#007F8B",
    "brown": "#795548",
    "black": "#333333",
}


def describe_mask(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 24:
        return None
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    if min(bbox[2] - bbox[0], bbox[3] - bbox[1]) < 4:
        return None
    # Keep the anchor on supported visible pixels, including concave objects.
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    cy, cx = np.unravel_index(distance.argmax(), distance.shape)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    areas = sorted(stats[1:, cv2.CC_STAT_AREA].tolist(), reverse=True)
    return {
        "bbox": bbox,
        "anchor": [int(cx), int(cy)],
        "pixels": int(mask.sum()),
        "components": len(areas),
        "second_component_fraction": float(areas[1] / sum(areas)) if len(areas) > 1 else 0,
        "edge_clipped": bool(
            xs.min() == 0
            or ys.min() == 0
            or xs.max() == mask.shape[1] - 1
            or ys.max() == mask.shape[0] - 1
        ),
    }


@lru_cache(maxsize=32)
def fitted_font(height, scale):
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
    if not path.is_file():
        path = files("matplotlib").joinpath("mpl-data", "fonts", "ttf", "DejaVuSansMono.ttf")
    if not path.is_file():
        raise FileNotFoundError(f"Font missing, refusing silent fallback: {path}")
    target = round(height * 0.58 * scale)
    best = None
    for size in range(8, round(height * scale) + 1):
        font = ImageFont.truetype(str(path), size=size)
        box = font.getbbox("0123456789")
        if box[3] - box[1] <= target:
            best = font
        else:
            break
    if best is None:
        raise ValueError("Marker is too small for fitted digits")
    return best


def marker_sprite(label, color="red", height=32, stroke_px=0.5):
    text = str(label)
    if not text.isdecimal():
        raise ValueError("Nonnegative numeric IDs only")
    if stroke_px < 0 or stroke_px > 1:
        raise ValueError("Light stroke range is 0 to 1 native pixel")
    S = 4
    font = fitted_font(height, S)
    stroke = round(stroke_px * S)
    cell = int(np.ceil(max(font.getlength(c) for c in "0123456789")))
    tracking = 2 * S
    tw = len(text) * cell + max(0, len(text) - 1) * tracking
    width = max(height, int(np.ceil((tw + height * 0.6 * S) / S)))
    im = Image.new("RGBA", ((width + 4) * S, (height + 4) * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    ink = ImageColor.getrgb(PALETTE[color])
    ring = max(2, round(height / 11)) * S
    d.rounded_rectangle(
        (2 * S, 2 * S, (width + 2) * S, (height + 2) * S),
        radius=height * S // 2,
        fill=(255, 255, 255, 255),
        outline=ink + (255,),
        width=ring,
    )
    glyph = Image.new("L", im.size, 0)
    gd = ImageDraw.Draw(glyph)
    top = (im.height - round(height * 0.58 * S)) // 2
    x = (im.width - tw) // 2
    for char in text:
        b = font.getbbox(char)
        gw = b[2] - b[0]
        gd.text(
            (x + (cell - gw) // 2 - b[0], top - b[1]),
            char,
            font=font,
            fill=255,
            stroke_width=stroke,
            stroke_fill=255,
        )
        x += cell + tracking
    ink_layer = Image.new("RGBA", im.size, ink + (255,))
    ink_layer.putalpha(glyph)
    im.alpha_composite(ink_layer)
    im = im.resize((width + 4, height + 4), Image.Resampling.LANCZOS)
    return im, np.asarray(glyph.resize(im.size, Image.Resampling.LANCZOS))


IDENTITY_VERSION = "scene-proposal-fixed-palette-v1"


def normalize_ids(proposal_ids):
    if not isinstance(proposal_ids, (list, tuple)):
        raise ValueError("proposal_ids must be a list of nonnegative integers")
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in proposal_ids):
        raise ValueError("proposal_ids must contain only nonnegative integers")
    return sorted(set(proposal_ids))


def ensure_identity_state(scene_id, proposal_ids, previous=None):
    if not isinstance(scene_id, str) or not scene_id:
        raise ValueError("scene_id must be a nonempty string")
    ids = normalize_ids(proposal_ids)
    previous = previous or {}
    if not isinstance(previous, dict):
        raise ValueError("identity_state must be a dictionary")
    prior_scene = previous.get("scene_id", previous.get("scene"))
    if prior_scene is not None and prior_scene != scene_id:
        raise ValueError(f"Identity state belongs to {prior_scene}, not {scene_id}")
    if previous.get("version", IDENTITY_VERSION) != IDENTITY_VERSION:
        raise ValueError("Unsupported identity state version")
    assignments = dict(previous.get("assignments", {}))
    names = list(PALETTE)
    for key, value in assignments.items():
        if not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key:
            raise ValueError(f"Invalid proposal identity key: {key!r}")
        expected = names[int(key) % len(names)]
        if value != expected:
            raise ValueError(
                f"Conflicting fixed color for proposal {key}: {value!r}, expected {expected!r}"
            )
    for pid in ids:
        assignments[str(pid)] = names[pid % len(names)]
    return {
        "version": IDENTITY_VERSION,
        "scene_id": scene_id,
        "scene": scene_id,
        "assignments": assignments,
        "palette": dict(PALETTE),
        "identity_key": "scene_id + proposal_id; colors may repeat and never identify an object",
        "color_changes": [],
    }


def state_color_hex(state, proposal_id):
    return PALETTE[state["assignments"][str(proposal_id)]]


def color_conflicts(proposal_ids, state, boxes=None, near_px=32):
    ids = normalize_ids(proposal_ids)
    conflicts = []
    for index, pid in enumerate(ids):
        for other in ids[index + 1 :]:
            color = state["assignments"][str(pid)]
            if color != state["assignments"][str(other)]:
                continue
            a = (boxes or {}).get(str(pid), (boxes or {}).get(pid))
            b = (boxes or {}).get(str(other), (boxes or {}).get(other))
            if a is None or b is None:
                near, reason = True, "geometry_unknown"
            else:
                gap = math.hypot(max(0, a[0] - b[2], b[0] - a[2]), max(0, a[1] - b[3], b[1] - a[3]))
                near, reason = gap < near_px, "neighboring_same_color"
            if near:
                conflicts.append(
                    {
                        "ids": [pid, other],
                        "color": color,
                        "reason": reason,
                        "identity_unambiguous_by_numeric_id": True,
                    }
                )
    return conflicts


def photo_aliases(instances, ids):
    hashes, result = {}, {}
    for pid in ids:
        value = np.asarray(instances[pid])[:, :3]
        digest = hashlib.sha256(value.tobytes()).hexdigest()
        hashes.setdefault(digest, []).append(pid)
    for values in hashes.values():
        if len(values) > 1:
            canonical = min(values)
            result[str(canonical)] = sorted(other for other in values if other != canonical)
    return result


def annotate(image, masks, evidence, ids, state, *, max_side=1024, minimum=32, allow_upscale=False):
    """Same projected-support tight boxes and v2 glyphs, fixed identity palette."""
    scale = max_side / max(image.shape[:2])
    if not allow_upscale:
        scale = min(1.0, scale)
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    result = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    rows, boxes = [], {}
    for pid in ids:
        sources = evidence.get(str(pid), {}).get("sources", [])
        contributors = [row for row in sources if row.get("selected_panorama_pixels", 0) > 0]
        if pid not in masks or not any(row["depth_confirmed"] >= minimum for row in contributors):
            rows.append({"proposal_id": pid, "status": "insufficient_visibility_evidence"})
            continue
        mask = cv2.resize(masks[pid].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        desc = describe_mask(mask)
        if desc is None:
            rows.append({"proposal_id": pid, "status": "too_small_after_resize"})
            continue
        box = desc["bbox"]
        boxes[str(pid)] = box
        fraction = max(row["depth_confirmed"] / max(1, row["in_rgb"]) for row in contributors)
        rows.append(
            {
                "proposal_id": pid,
                "status": "drawn",
                "bbox": box,
                "anchor": desc["anchor"],
                "visible_support_pixels": int(mask.sum()),
                "partial_depth_support": fraction < 0.12,
                "best_source_depth_support_fraction": fraction,
                "small_target": min(box[2] - box[0], box[3] - box[1]) < 12,
            }
        )
    drawn_rows = [row for row in rows if row["status"] == "drawn"]
    items = [
        {
            "proposal_id": row["proposal_id"],
            "bbox": row["bbox"],
            "anchor": row["anchor"],
            "color": ImageColor.getrgb(state_color_hex(state, row["proposal_id"])),
            "sprite": marker_sprite(
                row["proposal_id"], state["assignments"][str(row["proposal_id"])], stroke_px=0.5
            )[0],
        }
        for row in drawn_rows
    ]
    result, placements, annotation_layout = draw_annotations(result, items)
    for row, placement in zip(drawn_rows, placements):
        row.update(placement)
    size = (result.shape[1], result.shape[0])
    drawn = [row["proposal_id"] for row in rows if row["status"] == "drawn"]
    layout_conflict = any(row.get("tag_collision_pixels", 0) or row.get("tag_clipped") for row in rows)
    qualified = [
        row["proposal_id"]
        for row in rows
        if row["status"] == "drawn"
        and not row["small_target"]
        and not row.get("tag_clipped")
        and not row.get("tag_collision_pixels")
    ]
    if layout_conflict:
        # A later capsule may cover an earlier ID. Do not qualify either side
        # from draw order alone; callers can acquire a less crowded local view.
        qualified = []
    return result, {
        "records": rows,
        "drawn_ids": drawn,
        "qualified_ids": qualified,
        "output_size": list(size),
        "layout_conflict": layout_conflict,
        "annotation_layout": annotation_layout,
        "diagnostic_only": layout_conflict,
        "color_conflicts": color_conflicts(drawn, state, boxes=boxes),
        "support_is_not_ground_truth_segmentation": True,
        "bbox_padding": 0,
        "numeric_identity": "scene-scoped Mask3D proposal_id",
    }


def _expanded(ids, aliases):
    covered = set(ids)
    for canonical, others in (aliases or {}).items():
        if int(canonical) in covered:
            covered.update(others)
    return covered


def summarize_evidence(views, requested_ids):
    """Geometric coverage is availability of evidence, never a claim verdict.

    Exact XYZ aliases cannot supply two distinct participants in a relation.
    """
    requested = set(requested_ids)
    appearance_union = set()
    joint_views, alias_groups = [], []
    geometry_unqualified_joint_views = []
    per_view = []
    for view in views:
        metadata = view.get("metadata", {})
        aliases = view.get("aliases", {})
        groups = metadata.get("alias_groups", []) or [[int(k)] + list(v) for k, v in aliases.items()]
        for group in groups:
            group = sorted(set(group))
            if len(group) > 1 and group not in alias_groups:
                alias_groups.append(group)
        diagnostic = bool(metadata.get("diagnostic_only", False))
        qualified = _expanded(view.get("qualified_ids", []), aliases) if not diagnostic else set()
        appearance_union.update(qualified)
        if requested and requested <= qualified:
            if metadata.get("geometry_evidence_qualified") is False:
                geometry_unqualified_joint_views.append(view["view_id"])
            else:
                joint_views.append(view["view_id"])
        kind = view["kind"]
        per_view.append(
            {
                "view_id": view["view_id"],
                "kind": kind,
                "qualified_ids": sorted(qualified),
                "diagnostic_only": diagnostic,
                "geometry_evidence_qualified": metadata.get("geometry_evidence_qualified"),
            }
        )
    ambiguous = [group for group in alias_groups if len(set(group) & requested) > 1]
    if ambiguous:
        joint_views = []
        geometry_unqualified_joint_views = []
    if joint_views:
        coverage_type = "joint_visible"
    elif geometry_unqualified_joint_views:
        coverage_type = "geometry_unqualified"
    elif requested and requested <= appearance_union and not ambiguous:
        coverage_type = "separate_visible"
    elif appearance_union:
        coverage_type = "partial"
    else:
        coverage_type = "insufficient"
    return {
        "coverage_type": coverage_type,
        "joint_view_ids": joint_views,
        "geometry_unqualified_joint_view_ids": geometry_unqualified_joint_views,
        "appearance_covered_ids": sorted(appearance_union & requested),
        "appearance_missing_ids": sorted(requested - appearance_union),
        "layout_covered_ids": [],
        "cutaway_covered_ids": [],
        "cutaway_joint_view_ids": [],
        "per_view": per_view,
        "alias_groups": alias_groups,
        "ambiguous_requested_alias_groups": ambiguous,
        "claim_truth_verified": False,
        "note": "Coverage is a geometric/pixel gate. geometry_unqualified means one image visually covers the requested regions but fails the relation geometry gate. Separate views do not establish a joint relation; duplicate aliases cannot identify distinct entities.",
    }
