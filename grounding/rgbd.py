"""Calibrated ScanNet RGB-D frames, poses and instance visibility."""

import re
import struct
import warnings
from collections import OrderedDict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree


MAX_VIEW_SPAN_DEGREES = 90.0
STRONG_OVERLAP = 0.12


class DataUnavailable(RuntimeError):
    """Requested visual evidence cannot be obtained from the available assets."""


def read_sens_header(path: Path) -> dict:
    """Read calibration only; never load/decompress the large sensor stream."""

    def unpack(handle, fmt):
        size = struct.calcsize(fmt)
        data = handle.read(size)
        if len(data) != size:
            raise DataUnavailable(f"Truncated ScanNet sensor header: {path}")
        return struct.unpack(fmt, data)

    with path.open("rb") as handle:
        (version,) = unpack(handle, "<I")
        if version != 4:
            raise DataUnavailable(f"Unsupported ScanNet sensor version {version}: {path}")
        (length,) = unpack(handle, "<Q")
        if length > 65536:
            raise DataUnavailable(f"Invalid sensor-name length {length}: {path}")
        sensor_name = handle.read(length)
        if len(sensor_name) != length:
            raise DataUnavailable(f"Truncated sensor name: {path}")
        matrices = [np.asarray(unpack(handle, "<16f")).reshape(4, 4) for _ in range(4)]
        _, _, cw, ch, dw, dh = unpack(handle, "<iiIIII")
        (shift,) = unpack(handle, "<f")
    if min(cw, ch, dw, dh) < 1 or not np.isfinite(shift) or shift <= 0:
        raise DataUnavailable(f"Invalid dimensions/depth scale in {path}")
    return {
        "Kc": matrices[0][:3, :3],
        "Kd": matrices[2][:3, :3],
        "extrinsic_color": matrices[1],
        "extrinsic_depth": matrices[3],
        "sensor_name": sensor_name.decode("utf-8", errors="replace"),
        "sensor_version": version,
        "color_size": (cw, ch),
        "depth_size": (dw, dh),
        "depth_shift": shift,
        "calibration_source": str(path) + "#header",
    }


def read_metadata(path: Path) -> dict:
    fields = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            fields[key.strip()] = value.strip()
    result = {}
    for key in ("axisAlignment",):
        if key not in fields:
            raise DataUnavailable(f"Missing {key} in {path}")
        values = np.fromstring(fields[key], sep=" ")
        if len(values) != 16 or not np.isfinite(values).all():
            raise DataUnavailable(f"Invalid {key} in {path}")
        result[key] = values.reshape(4, 4)
    if all(key in fields for key in ("colorWidth", "colorHeight", "depthWidth", "depthHeight")):
        result["color_size"] = (int(fields["colorWidth"]), int(fields["colorHeight"]))
        result["depth_size"] = (int(fields["depthWidth"]), int(fields["depthHeight"]))
    return result


def resolve_color_to_depth(metadata: dict, calibration: dict):
    """Use only the calibration packaged with the released, aligned RGB-D stream.

    ScanNet Calibrate aligns depth to color, then writes identity extrinsics
    into the output .sens. The scene TXT describes the pre-alignment cameras;
    applying its colorToDepthExtrinsics here would align the images twice.
    metadata remains in the signature for existing callers, but its camera
    transform is never read. Scene axisAlignment is handled separately.
    """
    color = calibration.get("extrinsic_color")
    depth = calibration.get("extrinsic_depth")
    if color is None or depth is None:
        raise DataUnavailable(
            "The RGB-D stream has no color/depth extrinsics; scene TXT camera transforms are not a substitute"
        )
    color, depth = np.asarray(color), np.asarray(depth)
    if (
        color.shape != (4, 4)
        or depth.shape != (4, 4)
        or not np.isfinite(color).all()
        or not np.isfinite(depth).all()
    ):
        raise DataUnavailable("Invalid .sens extrinsic matrices; refusing an identity guess")
    if not (
        np.allclose(color, np.eye(4), atol=1e-7, rtol=0)
        and np.allclose(depth, np.eye(4), atol=1e-7, rtol=0)
    ):
        raise DataUnavailable(
            "This adapter requires aligned ScanNet RGB-D with identity stream extrinsics; unaligned streams are not supported"
        )
    return np.linalg.inv(depth) @ color, {
        "mode": "sens_header_aligned_extrinsics",
        "fallback": False,
        "source": calibration.get("calibration_source"),
        "sensor_name": calibration.get("sensor_name"),
        "formula": "inverse(depth_camera_to_base) @ color_camera_to_base",
        "basis": "ScanNet Calibrate/calibration.h writes identity extrinsics after aligning depth to color",
        "scene_txt_camera_transform_used": False,
    }


def scale_intrinsic(K, calibrated_size, actual_size):
    """Only known full-frame resizing is supported; reject unexplained cropping."""
    cw, ch = calibrated_size
    aw, ah = actual_size
    sx, sy = aw / cw, ah / ch
    if abs(sx / sy - 1) > 0.015:
        raise DataUnavailable(
            f"Image aspect ratio differs from calibration: {calibrated_size} -> {actual_size}"
        )
    result = np.array(K, dtype=float, copy=True)
    result[0] *= sx
    result[1] *= sy
    return result


def project_instance(points, ds, frame, axis_inv):
    rgb, depth, pose = ds.frame(frame)
    pts = np.asarray(points)[:, :3]
    world = pts @ axis_inv[:3, :3].T + axis_inv[:3, 3]
    inv = np.linalg.inv(pose)
    camera = world @ inv[:3, :3].T + inv[:3, 3]
    q = camera @ ds.Kc.T
    uv = q[:, :2] / np.maximum(q[:, 2:], 1e-8)
    inside = (
        (camera[:, 2] > 0.15)
        & (uv[:, 0] >= 0)
        & (uv[:, 1] >= 0)
        & (uv[:, 0] < rgb.shape[1])
        & (uv[:, 1] < rgb.shape[0])
    )
    pd = camera @ ds.E[:3, :3].T + ds.E[:3, 3]
    qd = pd @ ds.Kd.T
    ud = qd[:, :2] / np.maximum(qd[:, 2:], 1e-8)
    ij = np.rint(np.clip(ud, -100000, 100000)).astype(int)
    valid = (
        inside
        & (pd[:, 2] > 0.15)
        & (ij[:, 0] >= 0)
        & (ij[:, 1] >= 0)
        & (ij[:, 0] < depth.shape[1])
        & (ij[:, 1] < depth.shape[0])
    )
    obs = np.zeros(len(pts))
    obs[valid] = depth[ij[valid, 1], ij[valid, 0]]
    known = valid & (obs > 0.15) & (obs < 8)
    confirmed = known & (np.abs(obs - pd[:, 2]) < 0.08 + 0.02 * np.maximum(pd[:, 2], 0))
    rec = {
        "in_rgb": int(inside.sum()),
        "depth_confirmed": int(confirmed.sum()),
        "depth_missing": int((inside & ~known).sum()),
        "occluded": int((known & (pd[:, 2] > obs + 0.08 + 0.02 * pd[:, 2])).sum()),
        "visibility_tolerance_m": "0.08 + 0.02*z",
    }
    mask = np.zeros(rgb.shape[:2], np.uint8)
    if confirmed.sum() >= 12:
        xy = np.rint(uv[confirmed]).astype(int)
        xy[:, 0] = np.clip(xy[:, 0], 0, rgb.shape[1] - 1)
        xy[:, 1] = np.clip(xy[:, 1], 0, rgb.shape[0] - 1)
        mask[xy[:, 1], xy[:, 0]] = 1
        radius = int(np.clip(np.median(ds.Kc[0, 0] * 0.009 / camera[confirmed, 2]), 2, 7))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
        mask = cv2.dilate(mask, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        rec["splat_radius_px"] = radius
    return mask, rec


def instance_visibility(points, scene, frame):
    """Return the Local view score and observation quality for one instance."""
    mask, rec = project_instance(points, scene, frame, scene.axis_inv)
    pixels = int(mask.sum())
    confirmed = rec["depth_confirmed"]
    fraction = confirmed / max(1, len(points))
    area = pixels / mask.size
    quality = float(np.clip(fraction, 0, 1) * min(1.0, np.sqrt(area / 0.02)))
    score = float(np.sqrt(pixels)) if confirmed >= 32 and pixels >= 24 else 0.0
    return score, quality


def visible_instances(scene, points, ids: set[int]) -> set[int]:
    """Check each proposal only until it qualifies for a Local view in one frame."""
    if not ids:
        return set()
    pending = ids.copy()
    for fid, _ in scene.tracked_frames():
        found = {pid for pid in pending if instance_visibility(points[pid], scene, fid)[0] > 0}
        pending -= found
        if not pending:
            break
    return ids - pending


def clean_support(mask):
    mask = mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= max(12, int(mask.sum() * 0.001))]
    return np.isin(labels, keep)


def select_frames(rows, ids, count):
    """Cover every request first, then add complementary observations."""
    chosen, best = [], {pid: 0.0 for pid in ids}
    left = list(rows)
    while left and len(chosen) < count:

        def rank(row):
            new = sum(best[pid] == 0 and row["scores"][pid] > 0 for pid in ids)
            gain = sum(max(0.0, row["scores"][pid] - best[pid]) for pid in ids)
            return (new, gain, sum(row["scores"][pid] for pid in ids), -row["frame"])

        winner = max(left, key=rank)
        if not any(winner["scores"][pid] for pid in ids):
            break
        chosen.append(winner)
        for pid in ids:
            best[pid] = max(best[pid], winner["scores"][pid])
        left.remove(winner)
        if all(value > 0 for value in best.values()) and len(chosen) >= count:
            break
    return chosen


class RGBDScene:
    """Proposals use aligned XYZ. Camera poses map pixels into unaligned world coordinates."""

    def __init__(self, scene, scan_dir, frame_dir):
        if not re.fullmatch(r"scene\d{4}_\d{2}", scene):
            raise ValueError(f"Invalid ScanNet scene ID: {scene!r}")
        self.scene = scene
        self.scan = Path(scan_dir) / scene
        self.meta = self.scan / f"{scene}.txt"
        metadata = read_metadata(self.meta)
        self.axis = metadata["axisAlignment"]
        self.axis_inv = np.linalg.inv(self.axis)
        folder = Path(frame_dir) / scene
        sensor = folder / "sensor_data"
        if sensor.is_dir():
            images = sensor.glob("frame-*.color.jpg")

            def files(p):
                return int(p.name.split(".")[0].split("-")[1]), (
                    p,
                    p.with_suffix("").with_suffix(".depth.png"),
                    p.with_suffix("").with_suffix(".pose.txt"),
                )
        elif (folder / "color").is_dir():
            images = (folder / "color").glob("*.jpg")

            def files(p):
                return int(p.stem), (
                    p,
                    folder / "depth" / (p.stem + ".png"),
                    folder / "pose" / (p.stem + ".txt"),
                )
        else:
            images = folder.glob("*.jpg")

            def files(p):
                return int(p.stem), (p, p.with_suffix(".png"), p.with_suffix(".txt"))

        self.paths_by_id = {}
        for path in images:
            fid, triple = files(path)
            if fid in self.paths_by_id:
                raise DataUnavailable(f"Duplicate frame ID {fid} in {folder}")
            self.paths_by_id[fid] = triple
        if not self.paths_by_id:
            raise DataUnavailable(f"No ScanNet RGB frames in {folder}")
        sens = self.scan / f"{scene}.sens"
        if sens.is_file():
            self.calibration = read_sens_header(sens)
            self.calibration_files = [sens]
        else:
            directory = folder / "intrinsic"
            if not directory.is_dir():
                directory = self.scan / "intrinsic"
            self.calibration_files = [directory / f"intrinsic_{kind}.txt" for kind in ("color", "depth")]
            if "color_size" not in metadata:
                raise DataUnavailable(f"Calibration dimensions missing from {self.meta}")
            self.calibration = dict(
                Kc=np.loadtxt(self.calibration_files[0])[:3, :3],
                Kd=np.loadtxt(self.calibration_files[1])[:3, :3],
                color_size=metadata["color_size"],
                depth_size=metadata["depth_size"],
                depth_shift=1000.0,
                calibration_source=str(directory),
            )
            for kind in ("color", "depth"):
                file = directory / f"extrinsic_{kind}.txt"
                if file.exists():
                    self.calibration_files.append(file)
                    self.calibration["extrinsic_" + kind] = np.loadtxt(file)
                else:
                    # Exported frames must already be registered by the ScanNet sensor exporter.
                    self.calibration["extrinsic_" + kind] = np.eye(4)
        for name in ("Kc", "Kd"):
            matrix = self.calibration[name]
            if (
                matrix.shape != (3, 3)
                or not np.isfinite(matrix).all()
                or min(matrix[0, 0], matrix[1, 1]) <= 0
            ):
                raise DataUnavailable(f"Invalid {name} calibration for {scene}")
        self.E, _ = resolve_color_to_depth(metadata, self.calibration)
        self.Einv = np.linalg.inv(self.E)
        self.frames = OrderedDict()
        self.pairs = {}
        self._directions = {}
        self.frame_ids = sorted(self.paths_by_id)

    def tracked_frames(self):
        """Validate RGB-D frames lazily, using the same pose checks as preflight."""
        any_valid = False
        for fid in self.frame_ids:
            rgb, depth, pose = self.paths_by_id[fid]
            for path in (rgb, depth, pose):
                if not path.is_file() or not path.stat().st_size:
                    raise DataUnavailable(f"Missing or empty frame file: {path}")
            try:
                _, _, matrix = self.frame(fid)
            except (DataUnavailable, cv2.error, ValueError) as exc:
                warnings.warn(f"Excluding {self.scene}/{fid}: {exc}", stacklevel=2)
                continue
            any_valid = True
            yield fid, matrix
        if not any_valid:
            raise DataUnavailable(f"No tracked poses with valid RGB-D frames in {self.scene}")

    def check(self):
        """Decode each tracked RGB-D pair and retain matching camera centers only."""
        valid = []
        self.camera_centers = []
        self.frames.clear()
        self.pairs.clear()
        self._directions.clear()
        for fid, matrix in self.tracked_frames():
            valid.append(fid)
            self.camera_centers.append((self.axis @ matrix)[:3, 3].tolist())
        self.frame_ids = valid
        return valid

    @staticmethod
    def valid_pose(pose):
        return (
            pose.shape == (4, 4)
            and np.isfinite(pose).all()
            and abs(np.linalg.det(pose[:3, :3])) >= 0.1
            and np.allclose(pose[3], [0, 0, 0, 1])
        )

    def paths(self, frame_id):
        return self.paths_by_id[frame_id]

    def frame(self, frame_id):
        frame_id = int(frame_id)
        if frame_id in self.frames:
            self.frames.move_to_end(frame_id)
            return self.frames[frame_id]
        rgb_path, depth_path, pose_path = self.paths(frame_id)
        if not all(p.is_file() for p in (rgb_path, depth_path, pose_path)):
            raise DataUnavailable(
                f"Incomplete RGB-D frame {self.scene}/{frame_id}: {rgb_path}, {depth_path}, {pose_path}"
            )
        pose = np.loadtxt(pose_path)
        if not self.valid_pose(pose):
            raise DataUnavailable(f"Invalid camera-to-world pose: untracked pose {pose_path}")
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if rgb is None or depth is None:
            raise DataUnavailable(f"Could not decode {rgb_path} or {depth_path}")
        if depth.ndim != 2 or depth.dtype != np.uint16:
            raise DataUnavailable(f"Expected 16-bit depth in millimetres: {depth_path}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        actual = ((rgb.shape[1], rgb.shape[0]), (depth.shape[1], depth.shape[0]))
        if hasattr(self, "actual_sizes") and self.actual_sizes != actual:
            raise DataUnavailable(
                f"Inconsistent frame dimensions in {self.scene}: {actual} vs {self.actual_sizes}"
            )
        Kc = scale_intrinsic(self.calibration["Kc"], self.calibration["color_size"], actual[0])
        Kd = scale_intrinsic(self.calibration["Kd"], self.calibration["depth_size"], actual[1])
        self.actual_sizes, self.Kc, self.Kd = actual, Kc, Kd
        result = (rgb, depth.astype(np.float32) / self.calibration["depth_shift"], pose)
        self.frames[frame_id] = result
        while len(self.frames) > 8:
            self.frames.popitem(last=False)
        return result

    def geometry_direction(self, a, b, step=8):
        ra, da, pa = self.frame(a)
        rb, db, pb = self.frame(b)
        v, u = np.mgrid[step // 2 : da.shape[0] : step, step // 2 : da.shape[1] : step]
        z = da[v, u].ravel()
        valid = np.isfinite(z) & (z > 0.15) & (z < 8)
        total = len(z)
        rays = np.column_stack([u.ravel(), v.ravel(), np.ones(total)]) @ np.linalg.inv(self.Kd).T
        rays, z = rays[valid], z[valid]
        if len(z) < 30:
            return {
                "valid_depth_fraction": float(valid.mean()),
                "valid_samples": len(z),
                "total_samples": total,
                "confirmed_fraction": 0.0,
                "frustum_fraction": 0.0,
                "target_depth_missing_fraction": 0.0,
                "occluded_fraction": 0.0,
                "parallax_p90_px": None,
                "depth_3cm_sensitivity_p90_px": None,
            }
        T = np.linalg.inv(pb) @ pa
        pc = rays * z[:, None] @ self.Einv[:3, :3].T + self.Einv[:3, 3]
        source_projection = pc @ self.Kc.T
        source_uv = source_projection[:, :2] / np.maximum(source_projection[:, 2:], 1e-8)
        source_visible = (
            (pc[:, 2] > 0.15)
            & (source_uv[:, 0] >= 0)
            & (source_uv[:, 0] < ra.shape[1])
            & (source_uv[:, 1] >= 0)
            & (source_uv[:, 1] < ra.shape[0])
        )
        rays, z, pc = rays[source_visible], z[source_visible], pc[source_visible]
        if len(z) < 30:
            return {
                "valid_depth_fraction": float(valid.mean()),
                "valid_samples": len(z),
                "total_samples": total,
                "confirmed_fraction": 0.0,
                "frustum_fraction": 0.0,
                "target_depth_missing_fraction": 0.0,
                "occluded_fraction": 0.0,
                "parallax_p90_px": None,
                "depth_3cm_sensitivity_p90_px": None,
            }
        target = pc @ T[:3, :3].T + T[:3, 3]
        projected = target @ self.Kc.T
        uv = projected[:, :2] / np.maximum(projected[:, 2:], 1e-8)
        inside = (
            (target[:, 2] > 0.15)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < rb.shape[1])
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < rb.shape[0])
        )
        td = target @ self.E[:3, :3].T + self.E[:3, 3]
        pd = td @ self.Kd.T
        denom = np.where(td[:, 2] > 0.15, pd[:, 2], np.inf)
        xd = np.rint(np.clip(pd[:, 0] / denom, -1, db.shape[1])).astype(np.int32)
        yd = np.rint(np.clip(pd[:, 1] / denom, -1, db.shape[0])).astype(np.int32)
        in_depth = inside & (xd >= 0) & (xd < db.shape[1]) & (yd >= 0) & (yd < db.shape[0])
        obs = np.zeros(len(z), np.float32)
        obs[in_depth] = db[yd[in_depth], xd[in_depth]]
        tolerance = 0.08 + 0.02 * np.maximum(td[:, 2], 0)
        known = in_depth & (obs > 0.15) & (obs < 8)
        common = known & (np.abs(obs - td[:, 2]) < tolerance)
        occluded = known & (td[:, 2] > obs + tolerance)
        missing = inside & ~known
        rotated = pc @ T[:3, :3].T
        q = rotated @ self.Kc.T
        uv_rot = q[:, :2] / np.maximum(q[:, 2:], 1e-8)
        change = np.linalg.norm(uv - uv_rot, axis=1)
        # Sensitivity to an ASSUMED 3 cm source-depth error, not true pose error.
        shifted = (rays * (z + 0.03)[:, None]) @ self.Einv[:3, :3].T + self.Einv[:3, 3]
        shifted = shifted @ T[:3, :3].T + T[:3, 3]
        sq = shifted @ self.Kc.T
        suv = sq[:, :2] / np.maximum(sq[:, 2:], 1e-8)
        sensitivity = np.linalg.norm(suv - uv, axis=1)
        use = common & (rotated[:, 2] > 0.15)
        return {
            "valid_depth_fraction": round(float(valid.mean()), 4),
            "valid_samples": len(z),
            "total_samples": total,
            "confirmed_fraction": round(float(common.mean()), 5),
            "frustum_fraction": round(float(inside.mean()), 5),
            "confirmed_total_sample_fraction": round(float(common.sum() / total), 5),
            "target_depth_missing_fraction": round(float(missing.mean()), 5),
            "occluded_fraction": round(float(occluded.mean()), 5),
            "parallax_p90_px": round(float(np.quantile(change[use], 0.9)), 3)
            if use.sum() >= 30
            else None,
            "depth_3cm_sensitivity_p90_px": round(float(np.quantile(sensitivity[use], 0.9)), 3)
            if use.sum() >= 30
            else None,
        }

    def pair(self, a, b):
        key = (min(a, b), max(a, b))
        if key in self.pairs:
            return self.pairs[key]
        a, b = key[:2]
        ab = self.geometry_direction(a, b)
        ba = self.geometry_direction(b, a)
        x, y = ab["confirmed_fraction"], ba["confirmed_fraction"]
        overlap = 2 * x * y / (x + y) if x + y > 0 else 0.0
        coverage = min(ab["valid_depth_fraction"], ba["valid_depth_fraction"])
        geometric_disjoint = (
            coverage >= 0.4 and max(ab["frustum_fraction"], ba["frustum_fraction"]) < 0.02
        )
        if geometric_disjoint:
            decision = "separate"
        elif coverage < 0.2:
            decision = "insufficient_evidence"
        elif overlap < 0.03:
            decision = "bridge_or_split"
        elif overlap < STRONG_OVERLAP and max(ab["confirmed_fraction"], ba["confirmed_fraction"]) < 0.65:
            decision = "bridge_recommended"
        else:
            decision = "overlap_connected"
        parallax = max(
            [x for x in [ab["parallax_p90_px"], ba["parallax_p90_px"]] if x is not None], default=None
        )
        sensitivity = max(
            [
                x
                for x in [ab["depth_3cm_sensitivity_p90_px"], ba["depth_3cm_sensitivity_p90_px"]]
                if x is not None
            ],
            default=None,
        )
        pa, pb = self.frame(a)[2], self.frame(b)[2]
        angle = float(
            np.degrees(np.arccos(np.clip((np.trace(pa[:3, :3].T @ pb[:3, :3]) - 1) / 2, -1, 1)))
        )
        result = {
            "frames": [a, b],
            "rotation_deg": round(angle, 3),
            "translation_m": round(float(np.linalg.norm(pa[:3, 3] - pb[:3, 3])), 4),
            "view_direction_deg": round(
                float(np.degrees(np.arccos(np.clip(pa[:3, 2] @ pb[:3, 2], -1, 1)))), 3
            ),
            "a_to_b": ab,
            "b_to_a": ba,
            "balanced_overlap": round(overlap, 5),
            "separation": round(1 - overlap, 5),
            "decision": decision,
            "parallax_p90_px": parallax,
            "depth_3cm_sensitivity_p90_px": sensitivity,
            "high_warp_risk": bool(
                (parallax is not None and parallax > 150)
                or (sensitivity is not None and sensitivity > 8)
            ),
            "appearance": {"accepted": False, "reason": "not_evaluated"},
        }
        self.pairs[key] = result
        return result

    def stitch_quality(self, frame_ids):
        """Use the same rounded pair overlap and view span as final acquisition."""
        if len(frame_ids) not in (2, 3) or len(set(frame_ids)) != len(frame_ids):
            raise ValueError("Stitch requires two or three distinct frames")
        for fid in frame_ids:
            if fid not in self._directions:
                self._directions[fid] = self.frame(fid)[2][:3, 2].copy()
        pairs = [tuple(sorted(pair)) for pair in combinations(frame_ids, 2)]
        for a, b in pairs:
            dot = self._directions[a] @ self._directions[b]
            if round(float(np.degrees(np.arccos(np.clip(dot, -1, 1)))), 3) > MAX_VIEW_SPAN_DEGREES:
                return None
        # For two or three vertices any n-1 edges connect the graph. Check
        # existing pairs first, but assess warp risk on all edges of accepted groups.
        pairs.sort(key=lambda pair: pair not in self.pairs)
        bad = 0
        risk = False
        for a, b in pairs:
            pair = self.pair(a, b)
            bad += pair["balanced_overlap"] < STRONG_OVERLAP
            if len(pairs) - bad < len(frame_ids) - 1:
                return None
            risk |= pair["high_warp_risk"]
        return 0.7 if risk else 0.9


def graph_summary(weights, frames, threshold=STRONG_OVERLAP):
    w = np.asarray(weights, float)
    if len(frames) == 1:
        return {"separation": 0.0, "bottleneck_overlap": 1.0, "components": [frames], "mst_edges": []}
    # SciPy's minimum spanning tree of -weights is a maximum-weight tree.
    tree = minimum_spanning_tree(-w).toarray()
    rows, cols = np.nonzero(tree)
    connected = len(rows) == len(frames) - 1
    bottleneck = float(min(-tree[rows, cols])) if connected else 0.0
    _, labels = connected_components((w >= threshold).astype(np.uint8), directed=False)
    components = [[f for f, label in zip(frames, labels) if label == i] for i in np.unique(labels)]
    return {
        "separation": round(1 - bottleneck, 5),
        "bottleneck_overlap": round(bottleneck, 5),
        "components": components,
        "mst_edges": [
            {"frames": [frames[i], frames[j]], "overlap": round(float(-tree[i, j]), 5)}
            for i, j in zip(rows, cols)
        ],
    }


def assess_batch(dataset, frames):
    if len(set(frames)) != len(frames):
        raise ValueError("Duplicate view IDs must be removed before assessing a batch")
    n = len(frames)
    w = np.zeros((n, n))
    possible = np.zeros((n, n))
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            p = dataset.pair(frames[i], frames[j])
            pairs.append(p)
            w[i, j] = w[j, i] = p["balanced_overlap"]
            possible[i, j] = possible[j, i] = p["balanced_overlap"] >= 0.03
    result = graph_summary(w, frames)
    _, labels = connected_components(possible, directed=False)
    components = [[f for f, label in zip(frames, labels) if label == i] for i in np.unique(labels)]
    if n == 1:
        decision = "single_view"
    elif len(components) > 1:
        cross = [
            p
            for p in pairs
            if labels[frames.index(p["frames"][0])] != labels[frames.index(p["frames"][1])]
        ]
        decision = (
            "split"
            if cross and all(p["decision"] == "separate" for p in cross)
            else "split_or_acquire_bridge"
        )
        if any(p["decision"] in ["insufficient_evidence", "conflicting_evidence"] for p in cross):
            decision = "insufficient_evidence"
    elif len(result["components"]) > 1:
        decision = "weak_links_need_bridge"
    else:
        decision = "connected"
    result.update(
        {
            "scene": dataset.scene,
            "frames": frames,
            "pairwise_overlap": w.tolist(),
            "pairwise_separation": (1 - w - np.eye(n)).tolist(),
            "possible_components": components,
            "decision": decision,
            "pairs": pairs,
            "high_warp_risk": any(p["high_warp_risk"] for p in pairs),
            "thresholds": {
                "strong_overlap": STRONG_OVERLAP,
                "possible_overlap": 0.03,
                "hard_frustum_overlap": 0.02,
                "minimum_depth_coverage_for_hard_split": 0.4,
            },
            "threshold_status": "Engineering starting values; not calibrated on held-out scenes or success labels.",
        }
    )
    span = max((p.get("view_direction_deg", 0) for p in pairs), default=0)
    result["max_view_direction_span_deg"] = span
    result["wide_view_span"] = span > MAX_VIEW_SPAN_DEGREES
    result["action"] = (
        "keep_separate"
        if decision == "split"
        else "acquire_or_validate_evidence"
        if decision == "insufficient_evidence"
        else "find_bridge_or_render_components"
        if decision in ["split_or_acquire_bridge", "weak_links_need_bridge"]
        else "connected_but_requires_multi_anchor_or_spherical_rendering"
        if span > MAX_VIEW_SPAN_DEGREES
        else "trial_only_high_parallax"
        if result["high_warp_risk"]
        else "attempt_with_quality_check"
    )
    return result
