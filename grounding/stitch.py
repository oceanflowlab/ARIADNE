"""Cylindrical RGB-D reprojection, residual registration and seam blending."""

import json
import time
import uuid
from itertools import combinations

import cv2
import numpy as np
from filelock import FileLock
from scipy.ndimage import distance_transform_edt

from .rgbd import (
    DataUnavailable,
    assess_batch,
    clean_support,
    project_instance,
    select_frames,
)


def make_canvas(K, A_list, f_scale, size, pad=8):
    corners = np.array([[0, 0], [size[0] - 1, 0], [0, size[1] - 1], [size[0] - 1, size[1] - 1]])
    Kinv = np.linalg.inv(K)
    us, vs = [], []
    for A in A_list:
        d = (Kinv @ np.c_[corners, np.ones(4)].T).T
        d = d @ A
        th = np.arctan2(d[:, 0], d[:, 2])
        hh = d[:, 1] / np.sqrt(d[:, 0] ** 2 + d[:, 2] ** 2)
        us.append(th * f_scale)
        vs.append(hh * f_scale)
    u0, u1 = min(x.min() for x in us), max(x.max() for x in us)
    v0, v1 = min(x.min() for x in vs), max(x.max() for x in vs)
    cu, cv = -u0 + pad, -v0 + pad
    return cu, cv, int(np.ceil(u1 - u0)) + 2 * pad, int(np.ceil(v1 - v0)) + 2 * pad


def canvas_dirs(cu, cv, W, H, f_scale):
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    th = (u - cu) / f_scale
    hh = (v - cv) / f_scale
    return np.stack([np.sin(th), hh, np.cos(th)], axis=-1)


def exposure(images, depths):
    """Robust overlap-only RGB gains, excluding saturation and depth disagreement."""
    n = len(images)
    equations, targets = [], []
    for i in range(n):
        for j in range(i + 1, n):
            di, dj = depths[i][::4, ::4], depths[j][::4, ::4]
            ai, aj = images[i][::4, ::4].astype(np.float32), images[j][::4, ::4].astype(np.float32)
            finite = np.isfinite(di) & np.isfinite(dj)
            delta = np.zeros_like(di)
            np.subtract(di, dj, out=delta, where=finite)
            use = finite & (np.abs(delta) < 0.04)
            use &= (ai.min(2) > 20) & (aj.min(2) > 20) & (ai.max(2) < 235) & (aj.max(2) < 235)
            if use.sum() < 250:
                continue
            ratio = np.median(np.log(ai[use] + 1) - np.log(aj[use] + 1), axis=0)
            row = np.zeros(n)
            row[j], row[i] = 1, -1
            weight = min(np.sqrt(use.sum() / 1000), 4)
            equations.append(row * weight)
            targets.append(ratio * weight)
    for i in range(n):
        row = np.zeros(n)
        row[i] = 1 if i == 0 else 0.1
        equations.append(row)
        targets.append(np.zeros(3))
    logs, *_ = np.linalg.lstsq(np.asarray(equations), np.asarray(targets), rcond=None)
    gains = np.clip(np.exp(logs), 0.8, 1.25)
    return [
        np.clip(im.astype(np.float32) * gains[i], 0, 255).astype(np.uint8) for i, im in enumerate(images)
    ], gains


def complete_depth(depth):
    valid = np.isfinite(depth) & (depth > 0.15) & (depth < 10)
    if valid.sum() < 100:
        raise RuntimeError("Not enough measured depth for a bounded RGB fallback")
    _, nearest = distance_transform_edt(~valid, return_indices=True)
    dense = depth[nearest[0], nearest[1]].astype(np.float32)
    median = cv2.medianBlur(dense, 5)
    trustworthy = valid & (np.abs(dense - median) < 0.04 + 0.015 * dense)
    # Median replacement only at isolated outliers. Inverse-depth smoothing in
    # filled areas supplies bounded geometry, keeping measured depth intact.
    dense[valid & ~trustworthy] = median[valid & ~trustworthy]
    inverse = 1 / np.maximum(dense, 0.15)
    smooth = cv2.GaussianBlur(inverse, (9, 9), 2)
    dense[~trustworthy] = 1 / smooth[~trustworthy]
    return dense, trustworthy


def render_completed(rgb, depth, pose, w2ref, E_c2d, Kc, Kd, dirs, is_reference=False):
    H, W = dirs.shape[:2]
    dense, trustworthy = complete_depth(depth)
    h, w = dense.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    pd = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3) @ np.linalg.inv(Kd).T
    pd *= dense.ravel()[:, None]
    E = np.linalg.inv(E_c2d)
    pc = pd @ E[:3, :3].T + E[:3, 3]
    T = w2ref @ pose
    pr = pc @ T[:3, :3].T + T[:3, 3]
    idx = np.arange(h * w).reshape(h, w)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])
    fd = dense.ravel()[faces]
    face_reliable = trustworthy.ravel()[faces].all(1) & (
        (fd.max(1) - fd.min(1)) < 0.04 + 0.025 * fd.min(1)
    )
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.core.Tensor(pr.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    rays = np.concatenate([np.zeros_like(dirs), dirs], -1).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)
    t = hit["t_hit"].numpy()
    geometry = np.isfinite(t)
    radial = np.where(geometry, t * np.linalg.norm(dirs, axis=2), np.inf).astype(np.float32)
    safe_t = np.where(geometry, t, 0)
    p_ref = dirs * safe_t[..., None]
    invT = np.linalg.inv(T)
    p_col = p_ref @ invT[:3, :3].T + invT[:3, 3]
    projected = p_col @ Kc.T
    uv = projected[..., :2] / np.maximum(projected[..., 2:], 1e-6)
    reliable = np.zeros((H, W), bool)
    reliable[geometry] = face_reliable[hit["primitive_ids"].numpy()[geometry]]
    if is_reference:
        # Exact same camera: every RGB pixel is usable even when its depth is
        # missing. Give its estimated depth low confidence where unmeasured.
        p_col = dirs
        projected = dirs @ Kc.T
        uv = projected[..., :2] / np.maximum(projected[..., 2:], 1e-6)
        finite = np.isfinite(radial)
        _, nearest = distance_transform_edt(~finite, return_indices=True)
        radial = radial[nearest[0], nearest[1]]
        geometry = np.ones((H, W), bool)
    valid = (
        geometry
        & (p_col[..., 2] > 0)
        & (uv[..., 0] >= 1)
        & (uv[..., 0] < rgb.shape[1] - 2)
        & (uv[..., 1] >= 1)
        & (uv[..., 1] < rgb.shape[0] - 2)
    )
    uv = uv.astype(np.float32)
    image = cv2.remap(rgb, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    image[~valid] = 0
    radial[~valid] = np.inf
    reliable &= valid
    return image, radial, reliable, uv


def choose_sources(depths):
    support = [np.isfinite(d) for d in depths]
    union = np.logical_or.reduce(support)
    selected = [0]
    covered = support[0].copy()
    # Choose the most complementary original view; small uncovered fringes
    # are supplied only where needed, not permitted to carve interior seams.
    while (union & ~covered).sum() > union.sum() * 0.005:
        candidates = [i for i in range(len(depths)) if i not in selected]
        if not candidates:
            break
        best = max(candidates, key=lambda i: int((support[i] & ~covered).sum()))
        selected.append(best)
        covered |= support[best]
    main = len(selected)
    masks = [support[i].copy() for i in selected]
    for i in range(len(depths)):
        if i in selected:
            continue
        extra = support[i] & ~covered
        if extra.any():
            selected.append(i)
            masks.append(extra)
            covered |= extra
    return selected, masks, main


def register_to_reference(images, depths, reliable):
    """Small, smooth, checked 2D corrections after the RGB-D geometric warp.

    Forward/backward agreement, photometric improvement and texture support
    gate optical flow. Maximum permitted displacement: 16 native pixels.
    This is appearance alignment, not a claim of improved metric geometry.
    """
    H, W = images[0].shape[:2]
    scale = min(1.0, 840 / W)
    size = (round(W * scale), round(H * scale))
    base = cv2.cvtColor(images[0], cv2.COLOR_RGB2GRAY)
    base_small = cv2.resize(base, size, interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(base_small, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(base_small, cv2.CV_32F, 0, 1)
    texture = np.hypot(gx, gy) > 10
    yy, xx = np.mgrid[: size[1], : size[0]].astype(np.float32)
    Y, X = np.mgrid[:H, :W].astype(np.float32)
    results = [images[0]]
    sampling_maps = [np.stack([X, Y], -1)]
    outdepth = [depths[0]]
    outrel = [reliable[0]]
    reports = []
    for index in range(1, len(images)):
        source = cv2.cvtColor(images[index], cv2.COLOR_RGB2GRAY)
        overlap = np.isfinite(depths[0]) & np.isfinite(depths[index])
        smallmask = cv2.resize(overlap.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        smallmask = cv2.erode(smallmask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        gray = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
        # Equal values outside overlap avoid fitting the panorama outline.
        gray[~smallmask] = base_small[~smallmask]
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(base_small, gray, None)
        reverse = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(
            gray, base_small, None
        )
        backward = cv2.remap(reverse, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR)
        fb = np.linalg.norm(flow + backward, axis=2)
        aligned = cv2.remap(gray, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR)
        before = np.abs(gray.astype(np.float32) - base_small)
        after = np.abs(aligned.astype(np.float32) - base_small)
        accept = (
            smallmask
            & texture
            & (fb < 1.0)
            & (np.linalg.norm(flow, axis=2) < 16 * scale)
            & (after + 1 < before)
        )
        confidence = cv2.GaussianBlur(accept.astype(np.float32), (0, 0), 5)
        smooth = np.zeros_like(flow)
        for axis in range(2):
            smooth[..., axis] = cv2.GaussianBlur(flow[..., axis] * accept, (0, 0), 5) / np.maximum(
                confidence, 1e-5
            )
        fade = np.clip(distance_transform_edt(smallmask) / 16, 0, 1)
        smooth *= (np.clip(confidence / 0.2, 0, 1) * fade)[..., None]
        correction = cv2.resize(smooth, (W, H), interpolation=cv2.INTER_LINEAR) / scale
        # Test smoothed corrections too: DIS improvements alone are not enough.
        trial = cv2.remap(source, X + correction[..., 0], Y + correction[..., 1], cv2.INTER_LINEAR)
        full_before = np.abs(source.astype(np.float32) - base)
        full_after = np.abs(trial.astype(np.float32) - base)
        good = cv2.GaussianBlur((full_after + 0.5 < full_before).astype(np.float32), (0, 0), 6)
        correction *= good[..., None]
        mapx, mapy = X + correction[..., 0], Y + correction[..., 1]
        sampling_maps.append(np.stack([mapx, mapy], -1))
        im = cv2.remap(images[index], mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid = cv2.remap(np.isfinite(depths[index]).astype(np.uint8), mapx, mapy, cv2.INTER_NEAREST) > 0
        dep = cv2.remap(
            np.where(np.isfinite(depths[index]), depths[index], 0), mapx, mapy, cv2.INTER_LINEAR
        )
        dep[~valid] = np.inf
        rel = cv2.remap(reliable[index].astype(np.uint8), mapx, mapy, cv2.INTER_NEAREST) > 0
        im[~valid] = 0
        results.append(im)
        outdepth.append(dep)
        outrel.append(rel)
        moved = np.linalg.norm(correction, axis=2)
        reports.append(
            {
                "source_index": index,
                "accepted_small_pixels": int(accept.sum()),
                "moved_gt_1px": int((moved > 1).sum()),
                "max_displacement_px": round(float(moved.max()), 3),
            }
        )
    return results, outdepth, outrel, reports, sampling_maps


def harmonize(images, depths, masks):
    # Existing OpenCV block gains: smooth low-frequency exposure correction,
    # with bounded gain and no image-space blur of texture itself.
    smallsize = (max(1, images[0].shape[1] // 3), max(1, images[0].shape[0] // 3))
    small = [cv2.resize(im, smallsize, interpolation=cv2.INTER_AREA) for im in images]
    smallmasks = [
        cv2.resize(m.astype(np.uint8) * 255, smallsize, interpolation=cv2.INTER_NEAREST) for m in masks
    ]
    compensator = cv2.detail_BlocksGainCompensator(32, 32)
    compensator.feed([(0, 0)] * len(images), small, smallmasks)
    adjusted = []
    gain_summary = []
    gains = compensator.getMatGains()
    for im, gain in zip(images, gains):
        gain = np.clip(gain, 0.85, 1.18)
        gain = cv2.resize(gain, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)
        adjusted.append(np.clip(im.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8))
        gain_summary.append([float(gain.min()), float(gain.max())])
    return adjusted, gain_summary


def compose(images, depths, reliable, original_indices, masks, main_count, block_gain=False):
    H, W = images[0].shape[:2]
    masks = [m & np.isfinite(d) for m, d in zip(masks, depths)]
    raw_support = np.logical_or.reduce(masks)
    # Larger uncertainty band than v3's hard 2cm test, among selected views.
    nearest = np.minimum.reduce([np.where(r & m, d, np.inf) for d, r, m in zip(depths, reliable, masks)])
    candidate = []
    for i, (d, r, m) in enumerate(zip(depths, reliable, masks)):
        # Reference RGB is exact in the output camera and remains a candidate.
        if i == 0:
            candidate.append(m.copy())
        else:
            candidate.append(m & (~r | ~np.isfinite(nearest) | (d <= nearest + 0.08)))
    lost = raw_support & ~np.logical_or.reduce(candidate)
    for i, m in enumerate(masks):
        candidate[i] |= lost & m
    gain_report = None
    if block_gain:
        images, gain_report = harmonize(images, depths, candidate)
    size = (min(900, W), round(H * min(1.0, 900 / W)))
    smaller = [cv2.resize(im, size, interpolation=cv2.INTER_AREA).astype(np.float32) for im in images]
    smallmasks = [
        cv2.UMat(cv2.resize(m.astype(np.uint8) * 255, size, interpolation=cv2.INTER_NEAREST))
        for m in candidate
    ]
    cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD").find(smaller, [(0, 0)] * len(images), smallmasks)
    selected = [
        (cv2.resize(m.get(), (W, H), interpolation=cv2.INTER_NEAREST) > 0) & v
        for m, v in zip(smallmasks, candidate)
    ]
    orphan = raw_support & ~np.logical_or.reduce(selected)
    for i, m in enumerate(candidate):
        chosen = orphan & m
        selected[i] |= chosen
        orphan[chosen] = False
    blender = cv2.detail_MultiBandBlender(0, 5)
    blender.prepare((0, 0, W, H))
    labels = np.full((H, W), -1, np.int16)
    fallback = np.zeros((H, W), bool)
    for i, (im, m, rel, vis) in enumerate(zip(images, selected, reliable, candidate)):
        labels[m] = original_indices[i]
        fallback[m] = ~rel[m]
        blendmask = (cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & vis
        blender.feed(im.astype(np.int16), blendmask.astype(np.uint8) * 255, (0, 0))
    out, mask = blender.blend(None, None)
    if np.any(raw_support & (mask == 0)):
        raise RuntimeError("Keyview merge lost supported RGB")
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[~raw_support] = (40, 40, 40)
    return (
        out,
        raw_support,
        labels,
        {
            "kind": "keyview_graphcut",
            "main_source_indices": original_indices[:main_count],
            "fringe_source_indices": original_indices[main_count:],
            "rgb_fallback_selected_pixels": int(fallback.sum()),
            "block_gain_ranges": gain_report,
            "_fallback_mask": fallback,
        },
    )


def _crop_rgb_support(composed):
    """Remove only empty outer rows/columns; preserve RGB and projection maps."""
    image, valid, labels, maps, indices, details = composed
    ys, xs = np.nonzero(valid)
    if not len(xs):
        raise DataUnavailable("Stitch has no source RGB pixels to display")
    x0, y0 = int(xs.min()), int(ys.min())
    x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
    cropped_valid = valid[y0:y1, x0:x1].copy()
    details = dict(details)
    details["outer_rgb_crop"] = {
        "source_size": [image.shape[1], image.shape[0]],
        "crop_rectangle": [x0, y0, x1, y1],
        "cropped_size": [x1 - x0, y1 - y0],
        "source_pixels_before": int(np.count_nonzero(valid)),
        "source_pixels_after": int(np.count_nonzero(cropped_valid)),
        "source_fraction_before": float(np.mean(valid)),
        "source_fraction_after": float(np.mean(cropped_valid)),
        "method": "bounding rectangle of source RGB support; no color threshold or internal-hole crop",
    }
    return (
        image[y0:y1, x0:x1].copy(),
        cropped_valid,
        labels[y0:y1, x0:x1].copy(),
        [uv[y0:y1, x0:x1].copy() for uv in maps],
        indices,
        details,
    )


def _panorama(ds, frames):
    """Compose source RGB and maps before any instance-specific projection."""
    timings = []

    def timed(name, function, *args, **kwargs):
        start = time.monotonic()
        value = function(*args, **kwargs)
        timings.append({"phase": name, "seconds": time.monotonic() - start})
        return value

    # The stitching pipeline uses CPU raycasting. Keep the OpenCV UMat seam
    # finder on CPU too, including when called in an asyncio worker thread.
    cv2.ocl.setUseOpenCL(False)
    rgbs, depths, poses = zip(*(ds.frame(fid) for fid in frames))
    rotations = [pose[:3, :3].T @ poses[0][:3, :3] for pose in poses]
    focal = float(ds.Kc[0, 0])
    cu, cy, w, h = make_canvas(ds.Kc, rotations, focal, ds.actual_sizes[0])
    ratio = min(1.0, 2200 / max(w, h), np.sqrt(3_000_000 / (w * h)))
    if ratio < 1:
        focal *= ratio
        cu, cy, w, h = make_canvas(ds.Kc, rotations, focal, ds.actual_sizes[0])
    if w * h > 3_150_000 or max(w, h) > 2310:
        raise DataUnavailable(f"Cylindrical canvas exceeds limit: {w}x{h}")
    dirs = canvas_dirs(cu, cy, w, h, focal).astype(np.float32)
    layers = [
        timed(
            f"reproject_frame_{frames[i]}",
            render_completed,
            rgb,
            dep,
            pose,
            np.linalg.inv(poses[0]),
            ds.E,
            ds.Kc,
            ds.Kd,
            dirs,
            is_reference=(i == 0),
        )
        for i, (rgb, dep, pose) in enumerate(zip(rgbs, depths, poses))
    ]
    ims, deps, reliable, maps = zip(*layers)
    indices, masks, nmain = choose_sources(deps)
    ims, deps, reliable, maps = [[values[i] for i in indices] for values in (ims, deps, reliable, maps)]
    ims, _ = timed("exposure", exposure, ims, [np.where(r, d, np.inf) for r, d in zip(reliable, deps)])
    aligned, corrected, rel, reports, flows = timed(
        "registration", register_to_reference, ims, deps, reliable
    )
    maps = [
        cv2.remap(
            uv,
            flow[..., 0],
            flow[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=-10000,
        )
        for uv, flow in zip(maps, flows)
    ]
    image, support, labels, info = timed(
        "seam_and_blending", compose, aligned, corrected, rel, indices, masks, nmain, block_gain=True
    )

    fallback = info.pop("_fallback_mask")
    denominator = max(1, int(support.sum()))
    info.update(
        method="C+v6b",
        canvas=[w, h],
        canvas_scale=ratio,
        phase_timings=timings,
        rgb_support_pixels=int(support.sum()),
        selected_measured_geometry_fraction=float((support & ~fallback).sum() / denominator),
        selected_fallback_geometry_fraction=float((support & fallback).sum() / denominator),
        fallback_is_measured_geometry=False,
        generated_rgb=False,
        flow_reports=reports,
        camera_pose_reference_frame=frames[0],
        warning="RGB-backed approximate geometry and bounded appearance flow; not a metric panorama",
    )
    return _crop_rgb_support((image, support, labels, maps, indices, info))


def _cached_panorama(ds, frames, directory):
    """The parent directory already identifies the scene assets and source version."""
    path = directory / ("panorama-" + "-".join(map(str, frames)) + ".npz")
    start = time.monotonic()
    with FileLock(str(path) + ".lock"):
        hit = path.is_file()
        if hit:
            with np.load(path, allow_pickle=False) as saved:
                image, valid, labels = saved["image"], saved["valid"], saved["labels"]
                maps, indices = list(saved["maps"]), saved["indices"].tolist()
                info = json.loads(str(saved["info"]))
        else:
            image, valid, labels, maps, indices, info = _panorama(ds, frames)
            temporary = path.with_suffix(f".{uuid.uuid4().hex}.npz")
            try:
                np.savez(
                    temporary,
                    image=image,
                    valid=valid,
                    labels=labels,
                    maps=maps,
                    indices=indices,
                    info=json.dumps(info),
                )
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    info["panorama_cache"] = {"hit": hit, "path": str(path), "seconds": time.monotonic() - start}
    return image, valid, labels, maps, indices, info


def select_connected(ds, rows, ids):
    """Try the best coverage first, then the best connected two/three-frame subset."""
    first = select_frames(rows, ids, 3)
    if len(first) < 2:
        raise DataUnavailable("Fewer than two usable source frames")
    frames = [row["frame"] for row in first]
    if ds.stitch_quality(frames) is not None:
        return frames, 1
    shortlist = list(first)
    for pid in ids:
        for row in sorted(rows, key=lambda r: (-r["scores"][pid], r["frame"]))[:3]:
            if row not in shortlist and row["scores"][pid] > 0:
                shortlist.append(row)
    shortlist = shortlist[:96]

    def rank(group):
        scores = [max(row["scores"][pid] for row in group) for pid in ids]
        return sum(score > 0 for score in scores), sum(scores), -len(group)

    groups = (g for size in (2, 3) for g in combinations(shortlist, size))
    for attempts, group in enumerate(sorted(groups, key=rank, reverse=True), 2):
        frames = [row["frame"] for row in group]
        if ds.stitch_quality(frames) is not None:
            return frames, attempts
    raise DataUnavailable("No connected Stitch group within the allowed view span")


def stitch(ds, frames, points, ids, directory):
    """Measure support after warping and seam selection, before applying the drawing gate."""
    if len(frames) not in (2, 3):
        raise DataUnavailable("Stitch needs two or three usable source frames")
    assessment = assess_batch(ds, frames)
    if assessment["decision"] != "connected" or assessment["wide_view_span"]:
        raise DataUnavailable(
            f"Stitch source graph: {assessment['decision']}, action={assessment['action']}"
        )
    image, valid, labels, maps, indices, geometry = _cached_panorama(ds, frames, directory)
    masks, evidence = {}, {}
    for pid in ids:
        merged = np.zeros_like(valid)
        sources = []
        for uv, index in zip(maps, indices):
            mask, rec = project_instance(points[pid], ds, frames[index], ds.axis_inv)
            warped = cv2.remap(
                mask, uv[..., 0], uv[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
            )
            pixels = (warped > 0) & (labels == index) & valid
            rec.update(frame=frames[index], selected_panorama_pixels=int(pixels.sum()))
            sources.append(rec)
            merged |= pixels
        masks[pid] = clean_support(merged)
        evidence[str(pid)] = {"sources": sources}
    return (
        image,
        masks,
        dict(
            source_evidence=evidence,
            geometry=geometry,
            view_graph=assessment,
            geometry_qualification={
                "max_fallback_fraction": 0.35,
                "reject_high_warp_risk": True,
                "threshold_status": "Uncalibrated conservative engineering gate",
            },
        ),
    )
