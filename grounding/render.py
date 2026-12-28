"""ARIADNE medium views: rank cameras on the coarse mesh, then rasterize the full mesh."""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from .annotations import PALETTE, describe_mask, draw_annotations, marker_sprite
from .raster import Rasterizer, load_mesh
from .rgbd import clean_support


def _transform(value, name):
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1])
    ):
        raise ValueError(f"{name} must be a finite affine 4x4 matrix")
    if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4):
        raise ValueError(f"{name} must have an orthonormal rotation")
    return matrix


@dataclass
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def wide(cls, width: int, height: int, hfov_deg: float) -> "Intrinsics":
        """Synthetic wide-FOV pinhole (square pixels) for RENDERED views.

        Real scan frames are stuck at the physical ~58 deg hfov; rendered
        views are not. Wide FOV is what lets a joint view fit a group that
        spans most of a room.
        """
        fx = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
        return cls(width, height, float(fx), float(fx), width / 2, height / 2)


def box_corners(center: np.ndarray, size: np.ndarray) -> np.ndarray:
    """8 corners of an axis-aligned center+size box, (8, 3)."""
    c, h = np.asarray(center, float), np.asarray(size, float) / 2
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return c + signs * h


def look_at(
    eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])
) -> np.ndarray:
    """4x4 camera-to-world, OpenCV convention (x right, y down, z forward)."""
    eye = np.asarray(eye, float)
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    if abs(float(np.dot(z, up))) > 0.98:  # near top-down: pick another up
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, y, z, eye
    return pose


def spec_json(spec):
    return {
        k: (v.tolist() if isinstance(v, np.ndarray) else vars(v) if isinstance(v, Intrinsics) else v)
        for k, v in spec.items()
    }


def project(points, spec):
    pose = spec["pose"]
    p = (points - pose[:3, 3]) @ pose[:3, :3]
    intr = spec["intr"]
    z = np.maximum(p[:, 2], 1e-8)
    uv = np.column_stack([intr.fx * p[:, 0] / z + intr.cx, intr.fy * p[:, 1] / z + intr.cy])
    return uv, p[:, 2]


def group_bounds(targets):
    pts = np.concatenate([box_corners(t["center"], t["size"]) for t in targets])
    lo, hi = pts.min(0), pts.max(0)
    return (lo + hi) / 2, hi - lo, pts


def coarse_visibility(evidence, poses, targets):
    samples = []
    slices = []
    for t in targets:
        pts = evidence.points(t)
        pts = pts[np.linspace(0, len(pts) - 1, min(96, len(pts)), dtype=int)]
        slices.append(slice(sum(len(x) for x in samples), sum(len(x) for x in samples) + len(pts)))
        samples.append(pts)
    allpts = np.concatenate(samples)
    eyes = np.array([p[:3, 3] for p in poses])
    N = len(poses)
    M = len(allpts)
    vec = allpts[None] - eyes[:, None]
    dist = np.linalg.norm(vec, axis=2)
    rays = np.concatenate(
        [np.broadcast_to(eyes[:, None], (N, M, 3)), vec / np.maximum(dist[..., None], 1e-8)], axis=2
    )
    hit = evidence.rays.cast_rays(o3d.core.Tensor(rays.astype(np.float32)), nthreads=4)["t_hit"].numpy()
    # Missing mesh hits are missing evidence, not perfect visibility.
    observed = np.isfinite(hit) & (np.abs(hit - dist) < (0.055 + 0.012 * dist))
    return samples, slices, observed


def medium_candidates(evidence, targets, width=640, height=480):
    center, span, pts = group_bounds(targets)
    eyes = []
    for eye_height in [1.15, 1.55, 1.85, 2.0]:
        for radius in [1.4, 2.0, 2.8, 3.8, 5.0, 6.0]:
            for k in range(32):
                az = k * 2 * np.pi / 32
                eye = center.copy()
                eye[:2] += radius * np.array([np.cos(az), np.sin(az)])
                eye[2] = evidence.floor + eye_height
                eyes.append(eye)
    # Re-aiming a real camera center is useful even when its recorded orientation
    # never looked at the requested group. No GT is involved.
    for eye in evidence.camera_centers:
        if 0.85 < eye[2] - evidence.floor < 2.1:
            eyes.append(eye)
    eyes = np.unique(np.round(eyes, 4), axis=0)
    near_path = (
        evidence.path_tree.query(eyes[:, :2])[0] <= 0.9
        if evidence.path_tree is not None
        else np.ones(len(eyes), dtype=bool)
    )
    vec = center - eyes
    elev = np.degrees(np.arctan2(-vec[:, 2], np.linalg.norm(vec[:, :2], axis=1)))
    keep = near_path & (np.abs(elev) <= 28) & (np.linalg.norm(vec, axis=1) >= 1.2)
    eyes = eyes[keep]
    elev = elev[keep]
    if not len(eyes):
        return []
    distance = evidence.rays.compute_distance(
        o3d.core.Tensor(eyes.astype(np.float32)), nthreads=4
    ).numpy()
    eyes = eyes[distance >= 0.20]
    elev = elev[distance >= 0.20]
    poses = [look_at(eye, center) for eye in eyes]
    if not poses:
        return []
    samples, slices, observed = coarse_visibility(evidence, poses, targets)
    results = []
    for j, (pose, el) in enumerate(zip(poses, elev)):
        choices = []
        for fov in [58, 70, 85]:
            intr = Intrinsics.wide(width, height, fov)
            spec = {"pose": pose, "intr": intr, "znear": 0.05, "zfar": 40.0}
            fractions = []
            readable = []
            areas = []
            framed = []
            visible_only = []
            for sample, sl in zip(samples, slices):
                uv, z = project(sample, spec)
                visible = (
                    observed[j, sl]
                    & (z > 0.05)
                    & (uv[:, 0] > 8)
                    & (uv[:, 1] > 8)
                    & (uv[:, 0] < width - 8)
                    & (uv[:, 1] < height - 8)
                )
                fractions.append(float(visible.mean()))
                framing = (
                    (z > 0.05)
                    & (uv[:, 0] > 8)
                    & (uv[:, 1] > 8)
                    & (uv[:, 0] < width - 8)
                    & (uv[:, 1] < height - 8)
                )
                framed.append(float(framing.mean()))
                if visible.sum() >= 5:
                    extent = np.ptp(uv[visible], axis=0)
                    area = float(np.prod(extent) / (width * height))
                    minimum = float(extent.min())
                else:
                    area = 0.0
                    minimum = 0.0
                visible_only.append(bool(visible.sum() >= 6 and minimum >= 14))
                readable.append(bool(visible_only[-1] and framed[-1] >= 0.97))
                areas.append(area)
            score = (
                10 * sum(readable) / len(targets)
                + 2 * sum(visible_only) / len(targets)
                + 1.5 * min(fractions)
                + float(np.mean(fractions))
                + 0.2 * np.mean(np.minimum(np.array(areas) / 0.05, 1))
                - 0.002 * max(fov - 58, 0)
                - 0.03 * np.linalg.norm(pose[:3, 3] - center)
            )
            choices.append(
                {
                    "name": "medium_refined",
                    "pose": pose,
                    "intr": intr,
                    "znear": 0.05,
                    "zfar": 40.0,
                    "view_type": "medium_appearance",
                    "score": float(score),
                    "coarse_readable": readable,
                    "coarse_visible_fractions": fractions,
                    "coarse_in_frame_fractions": framed,
                    "camera_above_floor_m": float(pose[2, 3] - evidence.floor),
                    "down_angle_deg": float(el),
                    "hfov_deg": fov,
                }
            )
        results.append(max(choices, key=lambda x: x["score"]))
    results.sort(key=lambda s: -s["score"])
    # Candidate neighbors are not discarded before occlusion/visibility checks.
    picked = []
    for spec in results:
        if all(np.linalg.norm(spec["pose"][:3, 3] - p["pose"][:3, 3]) > 0.4 for p in picked):
            picked.append(spec)
        if len(picked) >= 10:
            break
    return picked


def visible_support(points, spec, depth):
    uv, z = project(points, spec)
    H, W = depth.shape
    inside = (
        (z > spec.get("znear", 0.05))
        & (z < spec.get("zfar", 40))
        & np.isfinite(uv).all(1)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < W - 1)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < H - 1)
    )
    xy = np.rint(np.clip(uv, -1e6, 1e6)).astype(int)
    obs = np.zeros(len(points))
    obs[inside] = depth[xy[inside, 1], xy[inside, 0]]
    known = inside & (obs > 0)
    confirmed = known & (np.abs(obs - z) < (0.045 + 0.01 * z))
    mask = np.zeros((H, W), np.uint8)
    if confirmed.any():
        mask[xy[confirmed, 1], xy[confirmed, 0]] = 1
        radius = int(np.clip(0.012 * spec["intr"].fx / max(np.median(z[confirmed]), 0.2), 1, 4))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        mask = cv2.dilate(mask, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        # Splat padding may not paint labels into holes in the rendered geometry.
        mask[depth <= 0] = 0
    mask = clean_support(mask)
    desc = describe_mask(mask)
    rec = {
        "total_points": len(points),
        "in_frame_points": int(inside.sum()),
        "depth_confirmed_points": int(confirmed.sum()),
        "no_surface_points": int((inside & ~known).sum()),
        "support_pixels": int(mask.sum()),
        "visible_point_fraction": float(confirmed.sum() / max(len(points), 1)),
        "evidence_kind": "projected instance points consistent with rendered mesh depth; visibility estimate",
    }
    if desc:
        rec.update(desc)
    good = bool(
        desc
        and confirmed.sum() >= 12
        and mask.sum() >= 35
        and min(desc["bbox"][2] - desc["bbox"][0], desc["bbox"][3] - desc["bbox"][1]) >= 5
    )
    rec["status"] = "observed_support" if good else "insufficient_rendered_support"
    rec["size_qualified_support"] = bool(
        good
        and min(desc["bbox"][2] - desc["bbox"][0], desc["bbox"][3] - desc["bbox"][1]) >= 18 * W / 640
        and mask.sum() >= 100 * (W / 640) ** 2
    )
    margin = 5 * W / 640
    margin_inside = (
        (z > spec.get("znear", 0.05))
        & (uv[:, 0] >= margin)
        & (uv[:, 1] >= margin)
        & (uv[:, 0] < W - margin)
        & (uv[:, 1] < H - margin)
    )
    rec["in_frame_fraction"] = float(inside.mean()) if len(points) else 0.0
    rec["well_framed"] = bool(len(points) and margin_inside.mean() >= 0.97)
    rec["qualified_support"] = bool(rec["size_qualified_support"] and rec["well_framed"])
    rec["size_gate_note"] = "Engineering size proxy, not demonstrated MLLM readability"
    return mask, rec


def resize_spec(spec, width=960, height=720):
    result = dict(spec)
    i = spec["intr"]
    sx = width / i.width
    sy = height / i.height
    result["intr"] = Intrinsics(width, height, i.fx * sx, i.fy * sy, i.cx * sx, i.cy * sy)
    return result


def targets_and_alias_groups(instances, proposal_ids):
    """Keep every proposal's displayed ID; equivalence never renames a target.

    In particular requests [27], [15,27], [27] must all display proposal 27 as
    27 even if proposals 15 and 27 contain exactly the same XYZ region.
    """
    targets = []
    groups = {}
    for pid in sorted(proposal_ids):
        points = np.unique(np.asarray(instances[pid])[:, :3], axis=0)
        if not len(points):
            raise ValueError(f"Empty proposal point cloud: {pid}")
        if not np.isfinite(points).all():
            raise ValueError(f"Nonfinite proposal point cloud: {pid}")
        key = (points.dtype.str, hashlib.sha256(points.tobytes()).hexdigest())
        groups.setdefault(key, []).append(pid)
        targets.append(
            {
                "id": pid,
                "ids": [pid],
                "center": (points.min(0) + points.max(0)) / 2,
                "size": points.max(0) - points.min(0),
            }
        )
    return targets, list(groups.values())


def attach_alias_metadata(annotation, alias_groups):
    """Aliases describe indistinguishable geometry, never a display substitution."""
    annotation["requested_target_groups"] = [list(group) for group in alias_groups]
    annotation["alias_groups"] = [list(group) for group in alias_groups if len(group) > 1]
    annotation["alias_policy"] = (
        "Every requested proposal retains its own numeric label; exact XYZ aliases are metadata only, not distinct entities."
    )
    return annotation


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


def _annotate(image, depth, spec, targets, evidence):
    records = []
    for target in targets:
        points = evidence.points(target)
        _, rec = visible_support(points, spec, depth)
        rec.update(proposal_id=target["id"], aliases=target["ids"][1:])
        records.append(rec)
    drawn = [r for r in records if r["status"] == "observed_support"]
    color_state = ensure_identity_state(evidence.scene_id, [t["id"] for t in targets])
    color_state["neighbor_color_conflicts"] = color_conflicts(
        [r["proposal_id"] for r in drawn],
        color_state,
        boxes={str(r["proposal_id"]): r["bbox"] for r in drawn},
    )
    color_state["status"] = "color_conflict" if color_state["neighbor_color_conflicts"] else "ok"
    items = []
    for rec in drawn:
        c = color_state["assignments"][str(rec["proposal_id"])]
        ink = tuple(int(PALETTE[c][i : i + 2], 16) for i in (1, 3, 5))
        rec.update(color=c, color_hex=PALETTE[c])
        items.append(
            {
                "proposal_id": rec["proposal_id"],
                "bbox": rec["bbox"],
                "anchor": rec["anchor"],
                "color": ink,
                "sprite": marker_sprite(rec["proposal_id"], c, stroke_px=0.5)[0],
            }
        )
    out, placements, annotation_layout = draw_annotations(image, items)
    for rec, placement in zip(drawn, placements):
        rec.update(placement)
    report = {
        "records": records,
        "annotation_layout": annotation_layout,
        "color_state": color_state,
        "requested_ids": [t["id"] for t in targets],
        "requested_target_groups": [t["ids"] for t in targets],
        "alias_policy": "Input target groups are retained; canonical numeric ID shown, aliases reported in metadata, not separate entities.",
        "drawn_ids": [r["proposal_id"] for r in drawn],
        "unconfirmed_ids": [
            r["proposal_id"] for r in records if r["status"] == "insufficient_rendered_support"
        ],
        "size_qualified_ids": [r["proposal_id"] for r in records if r["size_qualified_support"]],
        "qualified_ids": [r["proposal_id"] for r in records if r["qualified_support"]],
        "view_semantics": "appearance rendering with depth-verified instance support",
        "marker_overlap_pixels": sum(r.get("marker_overlap_pixels", 0) for r in drawn),
        "gt_or_winner_labels": False,
    }
    return out, report


class MeshRenderer:
    """Run the reference camera search and execute the selected medium view."""

    def __init__(
        self,
        mesh_path: Path,
        axis_alignment: np.ndarray,
        points: list[np.ndarray],
        *,
        camera_centers=None,
        render_mesh=None,
        scene_id=None,
    ):
        alignment = _transform(axis_alignment, "axis_alignment")
        mesh = load_mesh(mesh_path, alignment)
        self.scene_id = scene_id or Path(mesh_path).stem
        self.instances = points
        self.floor = float(np.percentile(np.asarray(mesh.vertices)[:, 2], 1))
        self.rays = o3d.t.geometry.RaycastingScene(nthreads=4)
        self.rays.add_triangles(
            np.ascontiguousarray(mesh.vertices, dtype=np.float32),
            np.ascontiguousarray(mesh.faces, dtype=np.uint32),
        )
        self.camera_centers = np.empty((0, 3))
        self.path_tree = None
        if camera_centers is not None:
            centers = np.asarray(camera_centers, dtype=float)
            if (
                centers.ndim != 2
                or centers.shape[1] != 3
                or not len(centers)
                or not np.isfinite(centers).all()
            ):
                raise ValueError("Expected aligned camera centers of shape [N, 3]")
            self.camera_centers = centers
            self.path_tree = cKDTree(centers[:, :2])
        self._points_cache = {}
        self.rasterizer = Rasterizer(render_mesh if render_mesh is not None else mesh_path, alignment)

    def points(self, target):
        pid = target["id"]
        if pid not in self._points_cache:
            self._points_cache[pid] = np.unique(np.asarray(self.instances[pid])[:, :3], axis=0)
        return self._points_cache[pid]

    def _targets(self, ids):
        if not ids or len(normalize_ids(ids)) != len(ids) or max(ids) >= len(self.instances):
            raise ValueError(f"Invalid render request: {ids}")
        return targets_and_alias_groups(self.instances, ids)

    def propose(self, ids, limit=3):
        """Score at 640x480. The selected camera is resized only for final rasterization."""
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a nonnegative integer")
        if not limit:
            return []
        targets, _ = self._targets(ids)
        proposals = []
        for spec in medium_candidates(self, targets)[:limit]:
            quality = {}
            for target, visible in zip(targets, spec["coarse_visible_fractions"]):
                points = self.points(target)
                sample = points[np.linspace(0, len(points) - 1, min(96, len(points)), dtype=int)]
                uv, z = project(sample, spec)
                inside = (
                    (z > 0.05)
                    & (uv[:, 0] >= 0)
                    & (uv[:, 0] < spec["intr"].width)
                    & (uv[:, 1] >= 0)
                    & (uv[:, 1] < spec["intr"].height)
                )
                area = (
                    float(
                        np.prod(np.ptp(uv[inside], axis=0)) / (spec["intr"].width * spec["intr"].height)
                    )
                    if inside.sum() > 1
                    else 0.0
                )
                quality[str(target["id"])] = float(
                    np.clip(visible, 0, 1) * min(1.0, np.sqrt(area / 0.02))
                )
            proposals.append(
                dict(camera=spec_json(spec), quality=quality, joint=all(v > 0 for v in quality.values()))
            )
        return proposals

    def rasterize(self, camera):
        spec = dict(
            camera, pose=_transform(camera["pose"], "camera pose"), intr=Intrinsics(**camera["intr"])
        )
        intr = spec["intr"]
        if not all(type(d) is int and d >= 32 for d in (intr.width, intr.height)):
            raise ValueError("Invalid camera dimensions")
        if not np.isfinite([intr.fx, intr.fy, intr.cx, intr.cy]).all() or min(intr.fx, intr.fy) <= 0:
            raise ValueError("Camera needs finite intrinsics and positive focal lengths")
        if not 0 < spec.get("znear", 0.05) < spec.get("zfar", 40.0) < np.inf:
            raise ValueError("Invalid camera clipping planes")
        if spec.get("view_type") == "medium_appearance":
            spec = resize_spec(spec)
        rgb, depth = self.rasterizer.render(spec)
        return rgb, depth, spec

    def render(self, camera, ids):
        """Return RGB and projected instance support for diagnostics."""
        targets, _ = self._targets(ids)
        rgb, depth, spec = self.rasterize(camera)
        masks = {t["id"]: visible_support(self.points(t), spec, depth)[0] for t in targets}
        return rgb, masks

    def annotated_view(self, camera, ids):
        """Use the GPU depth buffer for visibility, box eligibility and stable object IDs."""
        targets, groups = self._targets(ids)
        image, depth, spec = self.rasterize(camera)
        marked, report = _annotate(image, depth, spec, targets, self)
        attach_alias_metadata(report, groups)
        metadata = {
            "camera": spec_json(spec),
            "annotation": report,
            "renderer": self.rasterizer.device,
            "synthetic": True,
            "physical_observation": False,
            "evidence_basis": "depth_verified_mesh_support",
        }
        return marked, report["drawn_ids"], metadata
