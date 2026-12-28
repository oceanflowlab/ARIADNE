"""Select, annotate and record calibrated observations for one scene."""

import asyncio
import hashlib
import json
import logging
import traceback
import uuid
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from .annotations import (
    annotate,
    ensure_identity_state,
    photo_aliases,
    summarize_evidence,
)
from .image_selection import ImageMerger
from .recorder import canonical, digest
from .rgbd import (
    DataUnavailable,
    assess_batch,
    clean_support,
    instance_visibility,
    project_instance,
    select_frames,
)
from .stitch import select_connected, stitch

logger = logging.getLogger(__name__)


def action(tool, scene, ids, parameters, quality, fidelity, joint, **details):
    identity = dict(tool=tool, scene_id=scene, proposal_ids=ids, parameters=parameters)
    return dict(
        **identity,
        action_id=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
        geometric_quality=quality,
        fidelity_prior=fidelity,
        joint_estimated=bool(joint),
        details=details,
        generated_images=False,
        execution_status="not_executed",
    )


def _error(source, exc, **context):
    error = dict(
        source=source,
        type=type(exc).__name__,
        message=str(exc),
        traceback=traceback.format_exc(),
        **context,
    )
    logger.error("Visual %s failed %s: %s", source, context, exc, exc_info=True)
    return error


class _Batch(list):
    """Keep diagnostics on the returned collection, never on the shared scene."""

    def __init__(self):
        super().__init__()
        self.errors = []
        self.diagnostics = {}


def _verify(path):
    with Image.open(path) as image:
        image.verify()


class SceneViews:
    """One scene at a time. The persistent cache is scoped to the verified input assets."""

    def __init__(self, dataset, points, mesh_path, cache, signature):
        self.ds = dataset
        self.points = points
        self.mesh_path = mesh_path
        self.signature = signature
        self.directory = Path(cache) / dataset.scene / signature
        self.directory.mkdir(parents=True, exist_ok=True)
        self._renderer = None
        self.render_pool = None
        self._scores = {}

    def _mesh_renderer(self, mesh):
        from .render import MeshRenderer

        return MeshRenderer(
            mesh,
            self.ds.axis,
            self.points,
            camera_centers=self.ds.camera_centers,
            render_mesh=self.ds.render_mesh,
            scene_id=self.ds.scene,
        )

    @property
    def renderer(self):
        if self._renderer is None:
            self._renderer = self._mesh_renderer(self.mesh_path)
        return self._renderer

    def visibility(self, fid, pid):
        if (fid, pid) not in self._scores:
            self._scores[fid, pid] = instance_visibility(self.points[pid], self.ds, fid)
        return self._scores[fid, pid]

    def rows(self, ids, frames):
        rows = _Batch()
        for fid in frames:
            scores, quality = {}, {}
            try:
                for pid in ids:
                    scores[pid], quality[str(pid)] = self.visibility(fid, pid)
            except DataUnavailable as exc:
                logger.warning("Skipping frame %s/%s: %s", self.ds.scene, fid, exc)
                rows.errors.append(dict(frame=fid, error=str(exc)))
                continue
            # The short list for Stitch also considers frames with zero thresholded score.
            rows.append(dict(frame=fid, scores=scores, quality=quality))
        return rows

    def _photo_actions(self, ids, actions):
        scene = self.ds.scene
        frames = sorted(set(self.ds.frame_ids))
        sampled = [frames[i] for i in np.linspace(0, len(frames) - 1, min(96, len(frames)), dtype=int)]
        rows = self.rows(ids, sampled)
        info = dict(
            sampled_frames=sampled, frame_failures=getattr(rows, "errors", []), stitch_groups_checked=0
        )
        actions.diagnostics["photo"] = info

        def quality(group):
            return {str(pid): max(row["quality"][str(pid)] for row in group) for pid in ids}

        def local(group, **details):
            return action(
                "local",
                scene,
                ids,
                {"frame_ids": [r["frame"] for r in group]},
                quality(group),
                1.0,
                any(all(r["scores"].values()) for r in group),
                **details,
            )

        chosen = select_frames(rows, ids, min(6, max(2, len(ids))))
        if chosen:
            actions.append(
                local(
                    chosen,
                    source="existing depth-consistent instance projection",
                    photo_search_count=len(sampled),
                    available_valid_frames=len(frames),
                    sampling_applies_only_to_proposals=True,
                )
            )
        ranked = sorted(
            rows,
            key=lambda r: (sum(v > 0 for v in r["scores"].values()), sum(r["scores"].values())),
            reverse=True,
        )
        for row in ranked[:2]:
            if any(row["scores"].values()):
                actions.append(
                    local([row], source="single original photo; depth-consistent projected support")
                )
        pool = list({r["frame"]: r for r in chosen + ranked[:8]}.values())[:8]
        groups = [g for size in (2, 3) for g in combinations(pool, size)]
        groups.sort(key=lambda g: (min(quality(g).values()), sum(quality(g).values())), reverse=True)
        n = 0
        for group in groups[:12]:
            source = [r["frame"] for r in group]
            info["stitch_groups_checked"] += 1
            try:
                fidelity = self.ds.stitch_quality(source)
                if fidelity is None:
                    continue
                assessment = assess_batch(self.ds, source)
            except Exception as exc:
                actions.errors.append(_error("stitch", exc, frame_ids=source))
                continue
            scores = quality(group)
            actions.append(
                action(
                    "stitch",
                    scene,
                    ids,
                    {"frame_ids": source},
                    scores,
                    fidelity,
                    all(v > 0 for v in scores.values()),
                    source="existing source-frame graph; no panorama generated",
                    high_warp_risk=assessment["high_warp_risk"],
                    geometry_is_upper_bound_before_warp=True,
                    view_graph=assessment,
                )
            )
            n += 1
            if n == 2:
                break

    def proposals(self, ids):
        """Keep other tools' candidates if any individual search fails."""
        actions = _Batch()
        try:
            self._photo_actions(ids, actions)
        except Exception as exc:
            actions.errors.append(_error("photo", exc))
        try:
            specs = self.renderer.propose(ids, limit=3)
            actions.diagnostics["render"] = dict(
                candidate_count=len(specs), mesh="vh_clean_2.ply", rgb_rendered=False
            )
            for spec in specs:
                actions.append(
                    action(
                        "render",
                        self.ds.scene,
                        ids,
                        {"camera": spec["camera"]},
                        spec["quality"],
                        0.75,
                        spec["joint"],
                        source="existing medium camera search, low-resolution mesh ray casting; no RGB rendered",
                        quality_is_estimate=True,
                        coarse_score=spec["camera"].get("score"),
                    )
                )
        except Exception as exc:
            actions.errors.append(_error("render", exc))
        actions[:] = list({a["action_id"]: a for a in actions}.values())
        return actions

    def photo(self, fid, ids):
        masks, evidence = {}, {}
        for pid in ids:
            mask, rec = project_instance(self.points[pid], self.ds, fid, self.ds.axis_inv)
            rec.update(frame=fid, selected_panorama_pixels=int(mask.sum()))
            masks[pid] = clean_support(mask)
            evidence[str(pid)] = {"sources": [rec]}
        return (
            self.ds.frame(fid)[0],
            masks,
            dict(
                source_evidence=evidence,
                generated_rgb=False,
                geometry="raw RGB with depth-consistent projected instance support",
            ),
        )

    def _canvas(self, pid, frames):
        sources = [self._picture("local", [pid], {"frame_ids": [fid]}) for fid in frames]
        panels = [v for v in sources if pid in v["drawn_ids"]]
        if not panels:
            raise DataUnavailable(f"Object {pid}: no Local photograph marks this object")
        gap = 8
        sizes = [v["metadata"]["output_size"] for v in panels]
        w = max(width for width, _ in sizes)
        h = sum(height for _, height in sizes) + gap * (len(panels) - 1)
        image = Image.new("RGB", (w, h), "white")
        entries, y = [], 0
        for panel in panels:
            with Image.open(panel["image_path"]) as source:
                image.paste(source, (0, y))
                entries.append(
                    dict(
                        view_id=panel["view_id"],
                        image_path=panel["image_path"],
                        source_frames=panel["metadata"]["source_frames"],
                        drawn_ids=panel["drawn_ids"],
                        rectangle=[0, y, source.width, y + source.height],
                    )
                )
                y += source.height + gap
        return (
            np.asarray(image),
            sources,
            dict(
                local_mode="projected_canvas",
                canvas_object_id=pid,
                source_frames=[f for p in entries for f in p["source_frames"]],
                panels=entries,
                panel_count=len(entries),
                panel_gap_pixels=gap,
                single_camera_view=False,
                generated_rgb=False,
                numeric_identity="Every panel marks the same stable scene object ID.",
                source_layout="Separate original photographs stacked vertically; not a panorama.",
                annotation_method="Existing projected Local tight boxes and numeric markers, unchanged.",
            ),
        )

    def picture(self, tool, ids, parameters):
        """Execute one concrete image. An unmarked image is still a successful attachment."""

        def render():
            if self.render_pool is not None:
                return self.render_pool.render(self, parameters["camera"], ids)
            return self.renderer.annotated_view(parameters["camera"], ids)

        return self._picture(tool, ids, parameters, render=render if tool == "render" else None)

    def _picture(self, tool, ids, parameters, *, render=None):
        frames = parameters.get("frame_ids", [])
        invalid = set(frames) - set(self.ds.frame_ids) if frames else set()
        if invalid:
            raise DataUnavailable(
                f"Frames rejected or unavailable for {self.ds.scene}: {sorted(invalid)}"
            )
        key = digest(["projected-v2", tool, ids, parameters])
        path = self.directory / f"{key}.png"
        meta = path.with_suffix(".json")
        if meta.is_file():
            try:
                record = json.loads(meta.read_bytes())
                if record["requested_ids"] != ids or not set(record["qualified_ids"]) <= set(
                    record["drawn_ids"]
                ):
                    raise ValueError("Cached view has inconsistent proposal IDs")
                if tool in ("local", "stitch"):
                    rows = record["metadata"]["records"]
                    if [r["proposal_id"] for r in rows] != ids or any(
                        r["status"] == "drawn"
                        and (
                            "best_source_depth_support_fraction" not in r
                            or "partial_depth_support" not in r
                        )
                        for r in rows
                    ):
                        raise ValueError("Incomplete cached photo evidence")
                _verify(path)
                return dict(record, image_path=str(path), cache_hit=True)
            except (OSError, ValueError, SyntaxError, KeyError, TypeError) as exc:
                logger.warning("Rebuilding unreadable visual cache %s: %s", path, exc)
        info = {"source_frames": frames}
        aliases = {}
        sources = None
        if tool == "canvas":
            (pid,) = ids
            if "valid_frames" in parameters:
                rows = self.rows([pid], parameters["valid_frames"])
                frames = [row["frame"] for row in select_frames(rows, [pid], parameters["max_views"])]
                if not frames:
                    raise DataUnavailable(f"Object {pid}: no depth-confirmed photograph")
            image, sources, info = self._canvas(pid, frames)
            drawn, qualified = [pid], []
        elif tool == "render":
            image, drawn, extra = render()
            info.update(extra)
            annotation = info["annotation"]
            qualified = annotation["qualified_ids"]
            aliases = {str(group[0]): group[1:] for group in annotation["alias_groups"]}
            conflict = bool(
                annotation.get("marker_overlap_pixels")
                or any(r.get("previous_digit_occlusion_pixels") for r in annotation.get("records", []))
            )
            info.update(
                geometry_evidence_qualified=not conflict,
                diagnostic_only=conflict,
                alias_groups=annotation["alias_groups"],
                cutaway=False,
                claim_truth_verified=False,
            )
        elif tool in ("local", "stitch"):
            if tool == "local":
                (fid,) = frames
                rgb, masks, extra = self.photo(fid, ids)
            else:
                rgb, masks, extra = stitch(self.ds, frames, self.points, ids, self.directory)
            aliases = photo_aliases(self.points, ids)
            image, report = annotate(
                rgb,
                masks,
                extra["source_evidence"],
                ids,
                ensure_identity_state(self.ds.scene, ids),
                allow_upscale=tool == "stitch",
            )
            info.update(extra)
            info.update(report)
            drawn, qualified = report["drawn_ids"], report["qualified_ids"]
            geometry_ok = not report["layout_conflict"] and not aliases
            if tool == "stitch":
                geometry_ok = (
                    geometry_ok
                    and not info["view_graph"]["high_warp_risk"]
                    and (
                        info["geometry"]["selected_fallback_geometry_fraction"]
                        <= info["geometry_qualification"]["max_fallback_fraction"]
                    )
                )
            info["geometry_evidence_qualified"] = geometry_ok
        else:
            raise ValueError(f"Unknown visual tool {tool}")
        info.update(
            output_size=[image.shape[1], image.shape[0]],
            requested_but_unmarked_ids=sorted(set(ids) - set(drawn)),
        )
        kind = {
            "local": "local",
            "canvas": "local",
            "render": "render_medium",
            "stitch": "stitched_rgb",
        }[tool]
        record = dict(
            view_id=f"{self.ds.scene}:{tool}:{key}",
            kind=kind,
            drawn_ids=drawn,
            requested_ids=ids,
            qualified_ids=qualified,
            aliases=aliases,
            metadata=info,
        )
        if sources is not None:
            record["source_views"] = sources
        suffix = uuid.uuid4().hex
        image_tmp = path.with_suffix(f".{suffix}.png")
        meta_tmp = meta.with_suffix(f".{suffix}.json")
        try:
            Image.fromarray(image).save(image_tmp)
            meta_tmp.write_bytes(canonical(record))
            image_tmp.replace(path)
            meta_tmp.replace(meta)
        finally:
            image_tmp.unlink(missing_ok=True)
            meta_tmp.unlink(missing_ok=True)
        return dict(record, image_path=str(path), cache_hit=False)

    def initial(self, ids):
        """Rank all valid frames independently for each proposal, in request order."""
        views = _Batch()
        parts = views.diagnostics["parts"] = []
        for pid in ids:
            part = {"requested_ids": [pid], "tool": "local", "views": []}
            parts.append(part)
            try:
                view = self._picture(
                    "canvas", [pid], {"valid_frames": self.ds.frame_ids, "max_views": 5}
                )
                sources = view.pop("source_views")
                part["diagnostics"] = dict(
                    source_request=dict(
                        tool="local",
                        scene_id=self.ds.scene,
                        proposal_ids=[pid],
                        local_view_mode="projected",
                        max_views=5,
                    ),
                    source_result=dict(
                        views=sources,
                        selected_frames=[v["metadata"]["source_frames"][0] for v in sources],
                    ),
                )
                views.append(view)
                part.update(status="ok", views=[view])
            except DataUnavailable as exc:
                logger.warning("Initial Local for %s/%s: %s", self.ds.scene, pid, exc)
                part.update(status="unavailable", reason=str(exc))
            except Exception as exc:
                error = _error("local", exc, proposal_id=pid)
                views.errors.append(error)
                part.update(status="error", reason=str(exc), error=error)
        return views


def _rank_rendered(candidates, ids):
    """Select at most two cameras, adding a second only for new qualified coverage."""
    ranked = []
    for camera, report in candidates:
        obs = [r for r in report["records"] if r["status"] == "observed_support"]
        if not obs:
            continue
        w, h = camera["intr"]["width"], camera["intr"]["height"]
        area = sum(min(row["support_pixels"] / h / w, 0.05) for row in obs)
        score = (
            10 * sum(row["qualified_support"] for row in obs) / len(ids)
            + 2 * len(obs) / len(ids)
            + area
            + camera.get("score", 0) / 50
        )
        ranked.append((score, camera, set(report["qualified_ids"])))
    ranked.sort(key=lambda entry: -entry[0])
    selected, covered = [], set()
    while ranked and len(selected) < 2:
        best = 0
        if selected:
            best = max(range(len(ranked)), key=lambda i: (len(ranked[i][2] - covered), ranked[i][0]))
            if not ranked[best][2] - covered:
                break
        _, camera, qualified = ranked.pop(best)
        selected.append(camera)
        covered.update(qualified)
        if len(covered) == len(ids):
            break
    return selected, covered


def _medium_views(scene, ids, diagnostics):
    """Automatic Render ranks native-resolution observations on the full mesh."""
    search = scene._mesh_renderer(scene.ds.render_mesh)
    candidates = []

    def evaluate(group, limit):
        for spec in search.propose(group, limit=limit):
            camera = spec["camera"]
            if group != ids:
                camera = dict(camera, focus_target_ids=group)
            # Only final medium views request the renderer's 960 x 720 resize.
            native = dict(camera)
            native.pop("view_type", None)
            trial = scene.picture("render", ids, {"camera": native})
            if trial is not None:
                candidates.append((camera, trial["metadata"]["annotation"]))

    evaluate(ids, 10)
    selected, covered = _rank_rendered(candidates, ids)
    missing = sorted(set(ids) - covered)
    if missing:
        for pid in missing:
            evaluate([pid], 6)
        focused, expanded = _rank_rendered(candidates, ids)
        if len(expanded) >= len(covered):
            selected, covered = focused, expanded
    diagnostics["medium_search"] = dict(
        candidate_count=len(candidates),
        covered_ids=sorted(covered),
        focus_fallback_ids=missing,
        selected_cameras=selected,
    )
    return [{"camera": camera} for camera in selected]


def _coverage(views, ids, kind):
    required = set(ids)
    marked = {pid for view in views for pid in view["drawn_ids"]}
    joint = any(required <= set(v["drawn_ids"]) for v in views)
    missing = sorted(required - marked)
    return dict(
        missing_ids=missing,
        missing_marked_ids=missing,
        joint_view_available=joint,
        requested_coverage_satisfied=bool(views) and not missing and (kind != "joint" or joint),
        evidence_type="joint_marked"
        if joint
        else "separate_marked"
        if views and not missing
        else "partial"
        if views
        else "unavailable",
    )


def _readable(views):
    good, failures = [], []
    for view in views:
        if view is None:
            continue
        try:
            _verify(view["image_path"])
            good.append(view)
        except (KeyError, ValueError, OSError, SyntaxError, TypeError) as exc:
            failures.append(_error("cached_image", exc, view_id=view.get("view_id")))
    return good, failures


class Visuals:
    """Query-local delivery history and recording around a shared SceneViews."""

    def __init__(self, scene_views, recorder, encoder):
        self.scene = scene_views
        self.recorder = recorder
        self.image_merger = ImageMerger(encoder)
        self.memo = {}
        self.seen_images = set()

    def validate(self, scene, ids):
        if (
            scene != self.scene.ds.scene
            or not ids
            or any(type(i) is not int or i < 0 or i >= len(self.scene.points) for i in ids)
        ):
            raise ValueError(f"Invalid observation request for {scene}: {ids}")

    async def propose(self, scene, required):
        ids = sorted(set(required))
        self.validate(scene, ids)
        inputs = dict(
            scene_id=scene,
            proposal_ids=ids,
            data_signature=self.scene.signature,
            photo_samples=96,
            render_candidates=3,
        )
        key = digest(inputs)
        completed = self.recorder.checkpoint("candidates", key, inputs)
        if completed and not completed["output"]["errors"]:
            return dict(completed["output"], proposal_cache_hit=True)
        with self.recorder.operation("candidates", key, inputs) as op:
            actions = await asyncio.to_thread(self.scene.proposals, ids)
            errors = getattr(actions, "errors", [])
            output = dict(
                actions=list(actions),
                errors=errors,
                diagnostics=getattr(actions, "diagnostics", {}),
                status="ok" if not errors else "partial" if actions else "error",
                generated_images=False,
                model_requests=0,
                proposal_cache_hit=False,
            )
            op.complete(output)
            return output

    def _resume(self, kind, key, inputs):
        completed = self.recorder.checkpoint(kind, key, inputs)
        if not completed:
            return None
        result = completed["output"]
        if "image_artifacts" in completed:
            artifacts = completed["image_artifacts"]
        else:
            artifacts = self.recorder.load(completed["operation"] + "/image_artifacts.json.gz")
        by_id = {a["view_id"]: a for a in artifacts}
        for view in result["views"]:
            saved = by_id[view["view_id"]]
            for path in dict.fromkeys(
                [view["image_path"], saved.get("recorded_path", view["image_path"])]
            ):
                file = Path(path)
                if file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == saved["sha256"]:
                    view["image_path"] = path
                    break
                logger.warning("Checkpoint %s missing or changed image %s", key, file)
            else:
                self.recorder.event(
                    "visual_checkpoint_images_unreadable", key=key, view_id=view["view_id"]
                )
                return None
        return result

    def _complete(self, op, result):
        images = [
            dict(view_id=v["view_id"], **self.recorder.capture_file(v["image_path"]))
            for v in result["views"]
        ]
        if self.recorder.full_trace:
            op.artifact("image_artifacts", images)
            op.complete(result)
        else:
            op.complete(result, image_artifacts=images)

    async def _delivered(self, result):
        for attempt in result["diagnostics"].get("route_attempts", []):
            part = attempt["result"]
            if not part["diagnostics"].get("errors"):
                memo = deepcopy(part)
                delivered = {view["view_id"]: view["image_path"] for view in result["views"]}
                for view in memo["views"]:
                    if view["view_id"] in delivered:
                        view["image_path"] = delivered[view["view_id"]]
                self.memo[attempt["memo_key"]] = memo
        self.seen_images.update(await self.image_merger.hashes(result["views"]))
        return result

    def record(
        self,
        key,
        tool,
        ids,
        views,
        proposal=None,
        *,
        identity=None,
        observation_kind=None,
        diagnostics=None,
        mode="projected",
        reason=None,
        cache_hit=None,
    ):
        images = [v for v in (views or []) if v is not None]
        details = _coverage(images, ids, observation_kind)
        details.update(diagnostics or {})
        qualified = {pid for v in images for pid in v.get("qualified_ids", [])}
        details["missing_qualified_ids"] = sorted(set(ids) - qualified)
        details["joint_qualified_view"] = any(
            set(ids) <= set(v.get("qualified_ids", [])) for v in images
        )
        if mode == "projected_canvas":
            details["evidence_type"] = "per_object_multiview"
            details["missing_object_ids"] = details["missing_ids"]
        if mode == "projected":
            evidence = summarize_evidence(images, ids)
            details.update(evidence=evidence, evidence_type=evidence["coverage_type"])
            if tool == "render":
                ok = evidence["coverage_type"] in {"joint_visible", "separate_visible"}
            else:
                ok = not details["missing_qualified_ids"] and not any(v.get("aliases") for v in images)
            ok = ok and not details.get("errors")
        else:
            ok = details["requested_coverage_satisfied"]
        if proposal:
            details["proposal_execution"] = dict(
                action_id=proposal["action_id"],
                tool=proposal["tool"],
                executed=bool(images),
                fallback_used=not images,
            )
        status = ("ok" if ok else "partial") if images else "unavailable"
        if not reason:
            if status == "ok":
                reason = "Acquired requested views"
            elif images:
                reason = "Some requested objects lack qualified support or have equivalent identities"
            else:
                reason = f"{tool} returned no readable image for {ids}"
        output = dict(
            tool=tool,
            status=status,
            reason=reason,
            views=images,
            requested_ids=ids,
            diagnostics=details,
            identity_state=identity or {},
            cache_hit=cache_hit
            if cache_hit is not None
            else bool(images) and all(v.get("cache_hit", False) for v in images),
        )
        if self.recorder.full_trace:
            self.recorder.save(f"views/{key}.json", output)
        return output

    def _execute(self, request, known_views, details):
        tool = request["tool"]
        ids = request["proposal_ids"]
        if tool.startswith("cached_"):
            selected = []
            for vid in request["view_ids"]:
                if vid in (known_views or {}):
                    selected.append(deepcopy(known_views[vid]))
                else:
                    logger.warning("Unknown previously observed image %s", vid)
                    details["errors"].append(
                        {"view_id": vid, "message": "Unknown previously observed image"}
                    )
            views, failures = _readable(selected)
            details["unreadable_images"] = failures
            details["errors"].extend(failures)
            for view in views:
                view["cache_hit"] = True
            return views
        if request.get("local_view_mode") == "projected_canvas":
            views = self.scene.initial(request["ordered_proposal_ids"])
            details.update(getattr(views, "diagnostics", {}))
            details["errors"].extend(getattr(views, "errors", []))
            return views
        if tool == "render":
            if "camera_specs" in request:
                plans = [dict(camera=camera) for camera in request["camera_specs"]]
            else:
                plans = _medium_views(self.scene, ids, details)
        else:
            frames = request.get("fixed_frame_ids")
            if frames is None:
                rows = self.scene.rows(ids, self.scene.ds.frame_ids)
                details.update(
                    scanned_frames=self.scene.ds.frame_ids, invalid_frames=getattr(rows, "errors", [])
                )
                if tool == "local":
                    frames = [
                        row["frame"] for row in select_frames(rows, ids, min(6, request["max_views"]))
                    ]
                else:
                    frames, details["connected_group_attempts"] = select_connected(
                        self.scene.ds, rows, ids
                    )
            limit = min(6, request["max_views"]) if tool == "local" else 3
            if not frames or len(frames) > limit or not set(frames) <= set(self.scene.ds.frame_ids):
                raise DataUnavailable(f"Invalid or unavailable {tool} frame group: {frames}")
            details.update(
                selected_frames=frames,
                selection="explicit_frames_without_count_cap"
                if "fixed_frame_ids" in request
                else "all_available_frames_without_count_cap",
                thresholds=dict(
                    minimum_depth_confirmed_points=32,
                    minimum_rendered_bbox_side=12,
                    max_candidate_frames=len(request["frame_ids"] or self.scene.ds.frame_ids),
                    max_source_frames=limit,
                ),
            )
            plans = [{"frame_ids": [f]} for f in frames] if tool == "local" else [{"frame_ids": frames}]
        views = []
        for params in plans:
            try:
                view = self.scene.picture(tool, ids, params)
                if view is not None:
                    views.append(view)
            except DataUnavailable as exc:
                if len(plans) == 1:
                    raise
                details["errors"].append(_error(tool, exc, parameters=params))
            except Exception as exc:
                details["errors"].append(_error(tool, exc, parameters=params))
        return views

    async def _tool(self, key, request, goal, kind, known_views=None):
        inputs = dict(
            request=request,
            observation_goal=goal,
            observation_kind=kind,
            data_signature=self.scene.signature,
        )
        part = key + "-0"
        completed = await asyncio.to_thread(self._resume, "tool", part, inputs)
        if completed is not None:
            return completed
        with self.recorder.operation("tool", part, inputs) as op:
            tool = request["tool"]
            ids = request["proposal_ids"]
            details = {"errors": []}
            reason = None
            try:
                views = await asyncio.to_thread(self._execute, request, known_views, details)
            except DataUnavailable as exc:
                logger.warning("Visual %s/%s unavailable: %s", key, tool, exc)
                reason = str(exc)
                views = []
            except Exception as exc:
                details["errors"].append(_error(tool, exc))
                views = []
            mode = (
                "cached" if tool.startswith("cached_") else request.get("local_view_mode", "projected")
            )
            if mode != "cached":
                views, failures = await asyncio.to_thread(_readable, views)
                details["unreadable_images"] = failures
                details["errors"].extend(failures)
            if mode == "projected" and views:
                details["aliases"] = views[0].get("aliases", {})
                if tool == "stitch" and "view_graph" in views[0]["metadata"]:
                    details["view_graph"] = views[0]["metadata"]["view_graph"]
            if mode != "projected_canvas":
                for view in views:
                    view["requested_ids"] = ids
                    view.setdefault("metadata", {})["requested_but_unmarked_ids"] = sorted(
                        set(ids) - set(view["drawn_ids"])
                    )
            if details["errors"]:
                self.recorder.event("visual_tool_errors", key=key, tool=tool, errors=details["errors"])
                reason = " | ".join(e["message"] for e in details["errors"])
            result = self.record(
                key,
                tool.removeprefix("cached_"),
                ids,
                views,
                identity=request["identity_state"],
                observation_kind=kind,
                diagnostics=details,
                mode=mode,
                reason=reason,
            )
            await asyncio.to_thread(self._complete, op, result)
            return result

    def _request(self, scene, tool, targets, context, identity, *, initial=False, params=None):
        ordered = list(dict.fromkeys([*targets, *context]))
        ids = sorted(ordered)
        self.validate(scene, ids)
        if tool.removeprefix("cached_") not in ("local", "stitch", "render"):
            raise ValueError(f"Unknown visual tool {tool}")
        request = dict(
            scene_id=scene,
            tool=tool,
            proposal_ids=ids,
            modes=["medium"],
            frame_ids=[],
            identity_state=ensure_identity_state(scene, ids, identity),
            max_views=max(2, len(ids)) if tool == "local" else 2,
        )
        if initial:
            request.update(local_view_mode="projected_canvas", ordered_proposal_ids=ordered)
        if tool == "stitch":
            request["crop_outer_blank"] = True
        if params is not None:
            if tool.startswith("cached_"):
                request.update(view_ids=list(params["view_ids"]))
            elif tool == "render":
                request["camera_specs"] = [params["camera"]]
            else:
                frames = list(params["frame_ids"])
                request.update(frame_ids=sorted(set(frames)), fixed_frame_ids=frames)
        return request

    async def acquire(
        self,
        key,
        scene,
        tool,
        targets,
        context=(),
        identity=None,
        observation_goal="",
        observation_kind=None,
    ):
        if tool != "auto":
            request = self._request(scene, tool, targets, context, identity, initial=tool == "local")
            result = await self._tool(key, request, observation_goal, observation_kind)
            return await self._delivered(result)

        ids = sorted(set(targets) | set(context))
        self.validate(scene, ids)
        inputs = dict(
            scene_id=scene,
            target_ids=list(targets),
            context_ids=list(context),
            observation_kind=observation_kind,
            observation_goal=observation_goal,
            identity_state=identity or {},
            data_signature=self.scene.signature,
        )
        route = key + "-route"
        completed = await asyncio.to_thread(self._resume, "program", route, inputs)
        if completed is not None:
            return await self._delivered(completed)
        with self.recorder.operation("program", route, inputs) as op:
            attempts, alternatives = [], []
            chosen = None
            for index, actual in enumerate(("local", "stitch", "render")):
                memo_key = digest(
                    dict(tool=actual, scene=scene, targets=list(targets), context=list(context))
                )
                request = self._request(scene, actual, targets, context, identity)
                reused = memo_key in self.memo
                if reused:
                    part = deepcopy(self.memo[memo_key])
                    _, failures = await asyncio.to_thread(_readable, part["views"])
                    if failures:
                        self.recorder.event("visual_memo_unreadable", key=key, failures=failures)
                        reused = False
                if not reused:
                    part = await self._tool(
                        key + "-" + actual, request, observation_goal, observation_kind
                    )
                views = part["views"]
                repeated = [
                    v["view_id"]
                    for v, h in zip(views, await self.image_merger.hashes(views))
                    if h in self.seen_images
                ]
                coverage = _coverage(views, ids, observation_kind)
                attempt = dict(
                    tool=actual,
                    memo_key=memo_key,
                    request=request,
                    reused_in_case=reused,
                    result=part,
                    already_delivered_image_ids=repeated,
                    coverage=coverage,
                )
                attempts.append(attempt)
                if views:
                    marked = {pid for view in views for pid in view["drawn_ids"]}
                    alternatives.append(
                        ((len(set(targets) & marked), len(set(ids) & marked), index), part)
                    )
                    if coverage["requested_coverage_satisfied"]:
                        chosen = part
                        break
                attempt["reason_to_continue"] = (
                    part["reason"]
                    if not views
                    else f"Missing marked IDs: {coverage['missing_ids']}"
                    if coverage["missing_ids"]
                    else "No single image marks all requested IDs together"
                )
            if chosen is None and alternatives:
                chosen = max(alternatives, key=lambda item: item[0])[1]
            views = deepcopy(chosen["views"]) if chosen else []
            selected = chosen["tool"] if chosen else "auto"
            marked = {pid for v in views for pid in v["drawn_ids"]}
            reason = (
                f"Program selected {selected}; unmarked requested IDs: {sorted(set(ids) - marked)}."
                if chosen
                else "No image was obtained for this requested object set."
            )
            if (
                chosen
                and observation_kind == "joint"
                and not any(set(ids) <= set(v["drawn_ids"]) for v in views)
            ):
                reason += " No single image marks all requested IDs together."
            details = dict(
                route_attempts=attempts,
                requested_ids=ids,
                observation_kind=observation_kind,
                view_delivery_policy="all_returned_views_of_selected_tool",
                marked_target_ids=sorted(set(targets) & marked),
                marked_other_required_ids=sorted((set(ids) - set(targets)) & marked),
            )
            result = self.record(
                key,
                selected,
                ids,
                views,
                identity=ensure_identity_state(scene, ids, identity),
                mode="auto",
                observation_kind=observation_kind,
                diagnostics=details,
                reason=reason,
                cache_hit=all(
                    a["reused_in_case"] or a["result"].get("cache_hit", False) for a in attempts
                ),
            )
            await asyncio.to_thread(self._complete, op, result)
            return await self._delivered(result)

    async def acquire_proposal(
        self,
        key,
        scene,
        action,
        targets,
        context=(),
        identity=None,
        observation_goal="",
        observation_kind=None,
        known_views=None,
    ):
        ids = sorted(set(targets) | set(context))
        self.validate(scene, ids)
        if action["scene_id"] != scene or sorted(action["proposal_ids"]) != ids:
            raise ValueError(f"{key}: view selection does not match the current request")
        tool = action["tool"]
        inputs = dict(
            action=action,
            scene_id=scene,
            targets=list(targets),
            context=list(context),
            observation_goal=observation_goal,
            observation_kind=observation_kind,
            identity_state=identity or {},
            data_signature=self.scene.signature,
        )
        name = key + "-proposal"
        completed = await asyncio.to_thread(self._resume, "program", name, inputs)
        if completed is not None:
            return await self._delivered(completed)
        with self.recorder.operation("program", name, inputs) as op:
            request = self._request(scene, tool, targets, context, identity, params=action["parameters"])
            result = await self._tool(
                key + "-selected", request, observation_goal, observation_kind, known_views
            )
            op.artifact("selected_action_result", result)
            executed = bool(result["views"])
            execution = dict(
                action_id=action["action_id"], tool=tool, executed=executed, fallback_used=not executed
            )
            if not executed:
                execution.update(fallback_reason=result["reason"], selected_status=result["status"])
                self.recorder.event("proposal_no_image_fallback", key=key, **execution)
                logger.warning(
                    "No image from %s (%s): %s. Trying automatic acquisition.",
                    tool,
                    key,
                    result["reason"],
                )
                result = await self.acquire(
                    key + "-fallback",
                    scene,
                    "auto",
                    targets,
                    context,
                    identity,
                    observation_goal,
                    observation_kind,
                )
            result["diagnostics"]["proposal_execution"] = execution
            if self.recorder.full_trace:
                self.recorder.save(f"views/{key}.json", result)
            await asyncio.to_thread(self._complete, op, result)
            return await self._delivered(result)

    async def acquire_proposals(
        self,
        key,
        scene,
        actions,
        targets,
        context=(),
        identity=None,
        observation_goal="",
        observation_kind=None,
        known_views=None,
    ):
        inputs = dict(
            actions=actions,
            scene_id=scene,
            targets=list(targets),
            context=list(context),
            observation_goal=observation_goal,
            observation_kind=observation_kind,
            identity_state=identity or {},
            data_signature=self.scene.signature,
        )
        name = key + "-proposals"
        completed = await asyncio.to_thread(self._resume, "program", name, inputs)
        if completed is not None:
            return await self._delivered(completed)
        with self.recorder.operation("program", name, inputs) as op:
            parts, observations = [], []
            for index, action in enumerate(actions):
                part = await self.acquire_proposal(
                    f"{key}-action-{index}",
                    scene,
                    action,
                    targets,
                    context,
                    identity,
                    observation_goal,
                    observation_kind,
                    known_views,
                )
                identity = part["identity_state"]
                parts.append(part)
                execution = part["diagnostics"]["proposal_execution"]
                observations.append(
                    dict(
                        recommended_action_id=action["action_id"],
                        recommendation_executed=execution["executed"],
                        fallback_used=execution["fallback_used"],
                        tool=part["tool"],
                        status=part["status"],
                        view_ids=[v["view_id"] for v in part["views"]],
                    )
                )
            views, merge = await self.image_merger.merge(v for part in parts for v in part["views"])
            ids = sorted(set(targets) | set(context))
            joint = any(
                set(ids) <= set(v["drawn_ids"])
                and v["metadata"].get("single_camera_view") is not False
                and v["metadata"].get("local_mode") not in {"legacy_canvas", "projected_canvas"}
                for v in views
            )
            details = dict(
                action_observations=observations, image_merge=merge, joint_view_available=joint
            )
            coverage = _coverage(views, ids, observation_kind)
            if not joint and not coverage["missing_ids"] and views:
                details.update(
                    evidence_type="separate_marked",
                    requested_coverage_satisfied=observation_kind != "joint",
                )
            result = self.record(
                key,
                "multi",
                ids,
                views,
                identity=identity,
                observation_kind=observation_kind,
                mode="multi",
                diagnostics=details,
                reason=f"Combined {len(actions)} selected observation actions.",
                cache_hit=all(part["cache_hit"] for part in parts),
            )
            await asyncio.to_thread(self._complete, op, result)
            return await self._delivered(result)
