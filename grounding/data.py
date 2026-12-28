"""Validate prepared inputs and keep references out of the inference path."""

import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from .recorder import digest
from .rgbd import RGBDScene


def checksum(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def validate_box(box):
    b = np.asarray(box, dtype=float)
    if b.shape != (6,) or not np.isfinite(b).all() or (b[3:] < 0).any():
        raise ValueError(f"Invalid axis-aligned box [cx,cy,cz,dx,dy,dz]: {box!r}")
    return b


def indexed_records(path):
    records = json.loads(Path(path).read_bytes())
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path}: expected a nonempty JSON array")
    by_index = {}
    for item in records:
        i = item["case_index"]
        if type(i) is not int or i < 0 or i in by_index:
            raise ValueError(f"{path}: duplicate or invalid case index {i!r}")
        if not re.fullmatch(r"scene\d{4}_\d{2}", item["scene_id"]):
            raise ValueError(f"{path}, case {i}: invalid scene ID")
        by_index[i] = item
    return by_index


def inputs(path, *, dataset=None):
    records = indexed_records(path)
    for i, r in records.items():
        if dataset is not None and r.get("dataset", "scanrefer") != dataset:
            raise ValueError(f"Case {i}: inputs and references use different datasets")
        if not r["query"].strip():
            raise ValueError(f"Case {i}: empty query")
        catalog = {}
        for obj in r["scene_catalog"]:
            pid = obj["proposal_id"]
            if type(pid) is not int or pid < 0 or pid in catalog:
                raise ValueError(f"Case {i}: invalid or repeated scene proposal {pid!r}")
            validate_box(obj["box"])
            catalog[pid] = obj
        seen = set()
        for item in r["candidates"]:
            pid = item["proposal_id"]
            if (
                type(pid) is not int
                or pid not in catalog
                or pid in seen
                or item["box"] != catalog[pid]["box"]
            ):
                raise ValueError(f"Case {i}: duplicate or mismatched candidate {pid!r}")
            seen.add(pid)
        # Only these fields are passed to Grounder; evaluation reads a separate file.
        records[i] = {
            k: r[k] for k in ("case_index", "scene_id", "query", "scene_catalog", "candidates")
        }
    return records


def references(path):
    records = indexed_records(path)
    datasets = {r.get("dataset", "scanrefer") for r in records.values()}
    if datasets not in ({"scanrefer"}, {"nr3d"}):
        raise ValueError(f"{path}: expected one dataset, got {datasets}")
    for i, r in records.items():
        if r.get("dataset") == "nr3d":
            if type(r["target_id"]) is not int or r["target_id"] < 0:
                raise ValueError(f"Case {i}: invalid Nr3D object ID")
            if not all(type(r[k]) is bool for k in ("easy", "view_dep")):
                raise ValueError(f"Case {i}: invalid Nr3D split flags")
        validate_box(r["target_box"])
        if type(r["unique"]) is not bool:
            raise ValueError(f"Case {i}: unique must be a boolean")
    return records


def fingerprint(scene, mesh, *instance_files):
    """Bind cached images to the file identities, sizes and modification times."""
    paths = [scene.meta, *scene.calibration_files, mesh, scene.render_mesh, *scene.render_poses, *instance_files]
    for fid in sorted(scene.paths_by_id):
        paths.extend(scene.paths(fid))
    stamps = []
    for path in paths:
        stat = path.stat()
        if not stat.st_size:
            raise ValueError(f"Empty asset: {path}")
        stamps.append((str(path), stat.st_size, stat.st_mtime_ns))
    return digest(stamps)


def scene_assets(scene, paths):
    folder = Path(paths["scans"]) / scene
    mesh = folder / f"{scene}_vh_clean_2.ply"
    full = folder / f"{scene}_vh_clean.ply"
    for path, role in ((mesh, "camera search"), (full, "GPU rendering")):
        if not path.is_file():
            raise FileNotFoundError(f"{scene}: missing mesh for {role}: {path}")
    ds = RGBDScene(scene, paths["scans"], paths["frames"])
    ds.render_mesh = full
    ds.render_poses = []
    if "render_poses" in paths:
        poses = Path(paths["render_poses"]) / scene
        ds.render_poses = sorted(p for p in poses.glob("*.txt") if p.stem.isdigit())
        if not ds.render_poses:
            raise ValueError(f"{scene}: no numbered rendering poses in {poses}")
    if "mask3d" in paths:
        files = (Path(paths["mask3d"]) / f"{scene}.npz",)
    else:
        files = (folder / f"{scene}.aggregation.json", folder / f"{scene}_vh_clean_2.0.010000.segs.json")
    return ds, mesh, files


def instance_points(scene, paths):
    if "mask3d" in paths:
        from .scanrefer import load_points

        return load_points(Path(paths["mask3d"]) / f"{scene}.npz")
    from .nr3d import scene_instances

    points, _ = scene_instances(Path(paths["scans"]), scene)
    return points


def preflight(prepared, scans, frames, mask3d=None, render_poses=None):
    from plyfile import PlyData

    from .proposal_cleanup import xyz_box

    source = Path(prepared) / "inference_inputs.json"
    truth = Path(prepared) / "scoring_reference.json"
    refs = references(truth)
    dataset = next(iter(refs.values())).get("dataset", "scanrefer")
    records = inputs(source, dataset=dataset)
    if dataset == "nr3d" and mask3d is not None:
        raise ValueError("Nr3D uses ScanNet instances. Omit --mask3d.")
    if dataset == "scanrefer" and mask3d is None:
        raise ValueError("ScanRefer requires --mask3d.")
    if records.keys() != refs.keys():
        raise ValueError("Inputs and references have different case indices")
    paths = {
        k: str(Path(p).resolve(strict=True))
        for k, p in [("scans", scans), ("frames", frames)]
    }
    if mask3d is not None:
        paths["mask3d"] = str(Path(mask3d).resolve(strict=True))
    if render_poses is not None:
        paths["render_poses"] = str(Path(render_poses).resolve(strict=True))
    grouped = defaultdict(dict)
    for i, r in records.items():
        scene = r["scene_id"]
        if refs[i]["scene_id"] != scene:
            raise ValueError(f"Case {i}: mismatched reference scene")
        boxes = grouped[scene]
        for obj in r["scene_catalog"]:
            pid = obj["proposal_id"]
            if boxes.setdefault(pid, obj["box"]) != obj["box"]:
                raise ValueError(f"{scene}: inconsistent box for proposal {pid}")
    scenes = {}
    for name, boxes in sorted(grouped.items()):
        ds, mesh, files = scene_assets(name, paths)
        frame_ids = ds.check()
        for path in (mesh, ds.render_mesh):
            ply = PlyData.read(str(path), known_list_len={"face": {"vertex_indices": 3}})
            if (
                "vertex" not in ply
                or "face" not in ply
                or not ply["face"].count
                or not {"x", "y", "z", "red", "green", "blue"}.issubset(ply["vertex"].data.dtype.names)
            ):
                raise ValueError(f"{path}: expected a colored triangle mesh")
            del ply
        if ds.render_poses:
            centers = []
            for path in ds.render_poses:
                pose = np.loadtxt(path)
                if pose.shape == (4, 4) and np.isfinite(pose).all():
                    centers.append((ds.axis @ pose)[:3, 3].tolist())
            if not centers:
                raise ValueError(f"{name}: no valid camera centers in {render_poses}")
            ds.camera_centers = centers
        points = instance_points(name, paths)
        missing = sorted(i for i in boxes if i >= len(points) or not len(points[i]))
        if missing:
            raise ValueError(f"{name}: missing instance points for {missing}")
        for pid, box in boxes.items():
            if not np.allclose(xyz_box(points[pid]), box, atol=1e-5):
                raise ValueError(f"{name}: proposal {pid} no longer matches the prepared box")
        scenes[name] = {
            "frame_ids": frame_ids,
            "camera_centers": ds.camera_centers,
            "signature": fingerprint(ds, mesh, *files),
        }
        print(f"{name}: {len(frame_ids)} tracked frames, {len(boxes)} proposals", flush=True)
    return dict(
        paths=paths,
        scenes=scenes,
        prepared_inputs_sha256=checksum(source),
        references_sha256=checksum(truth),
        ready=True,
    )


def load_views(name, manifest, cache):
    from .visual import SceneViews

    ds, mesh, files = scene_assets(name, manifest["paths"])
    entry = manifest["scenes"][name]
    if fingerprint(ds, mesh, *files) != entry["signature"]:
        raise ValueError(f"{name}: assets changed since preflight. Regenerate the manifest.")
    ds.frame_ids = entry["frame_ids"]
    ds.camera_centers = entry["camera_centers"]
    if not ds.camera_centers or (not ds.render_poses and len(ds.frame_ids) != len(ds.camera_centers)):
        raise ValueError(f"{name}: mismatched frame and pose counts in manifest")
    if not ds.frame_ids or not set(ds.frame_ids) <= ds.paths_by_id.keys():
        raise ValueError(f"{name}: invalid manifest frame list")
    return SceneViews(ds, instance_points(name, manifest["paths"]), mesh, cache, digest([entry, source_version()]))


def source_version():
    return digest({p.name: checksum(p) for p in Path(__file__).parent.glob("*.py")})
