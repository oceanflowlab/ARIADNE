"""Local ScanRefer, ScanNet and SeqVLM Mask3D input readers.

Only open trusted local NPZ archives. NumPy uses pickle for the ragged
ins_pcds array. Proposal geometry is already axis-aligned. Only the raw
ScanNet vertices need the scene transform.
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Annotated
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile
from plyfile import PlyData, PlyParseError
from pydantic import BaseModel, Field, NonNegativeInt, TypeAdapter, model_validator

from .proposal_cleanup import ProposalGroups, group_proposals, xyz_box
from .rgbd import read_metadata

SceneId = Annotated[str, Field(pattern=r"^scene[0-9]{4}_[0-9]{2}$")]
Text = Annotated[str, Field(pattern=r"\S")]
ObjectId = NonNegativeInt | Annotated[str, Field(pattern=r"^[0-9]+$")]


class Annotation(BaseModel):
    scene_id: SceneId
    object_id: ObjectId
    object_name: Text
    description: Text
    token: list[Text] = Field(default_factory=list, min_length=1)

    @model_validator(mode="before")
    @classmethod
    def from_subset(cls, row):
        fields = {
            "scan_id": "scene_id",
            "target_id": "object_id",
            "obj_name": "object_name",
            "caption": "description",
        }
        if not isinstance(row, dict) or not fields.keys() & row.keys():
            return row
        if not fields.keys() <= row.keys() or cls.model_fields.keys() & row.keys():
            raise ValueError(
                "Expected a complete ScanRefer row or a SeqVLM subset row, without mixed fields"
            )
        return {name: row[key] for key, name in fields.items()}

    @property
    def query(self) -> str:
        # The ScanRefer subset captions use the official tokenization.
        return " ".join(self.token) if self.token else self.description


class _Instance(BaseModel):
    objectId: NonNegativeInt
    label: Text
    segments: list[NonNegativeInt] = Field(min_length=1)


class _Aggregation(BaseModel):
    segGroups: list[_Instance] = Field(min_length=1)


class _Segmentation(BaseModel):
    segIndices: list[NonNegativeInt] = Field(min_length=1)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated JSON key {key!r}")
        result[key] = value
    return result


def _read_json(path: Path, schema):
    try:
        data = json.loads(
            path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys
        )
        return TypeAdapter(schema).validate_python(data, strict=True)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def read_annotations(path: Path) -> list[Annotation]:
    return _read_json(path, Annotated[list[Annotation], Field(min_length=1)])


def read_class_map(path: Path) -> dict[str, dict[str, str]]:
    """Use a precomputed top-1 Mask3D class per (scene_id, object_name)."""
    return _read_json(path, dict[SceneId, dict[Text, Text]])


def read_label_map(path: Path) -> dict[str, int]:
    """Use the first row for each raw category, as in the ScanRefer evaluation."""
    mapping = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE)
        if not {"raw_category", "nyu40id"}.issubset(rows.fieldnames or ()):
            raise ValueError(f"{path}: expected TSV columns raw_category and nyu40id")
        for row in rows:
            label, value = row["raw_category"], row["nyu40id"]
            if (
                not label
                or not label.strip()
                or not value
                or not value.isdecimal()
                or int(value) > 40
            ):
                raise ValueError(
                    f"{path}:{rows.line_num}: invalid raw_category or nyu40id"
                )
            mapping.setdefault(label, int(value))
    if not mapping:
        raise ValueError(f"{path}: empty ScanNet label map")
    return mapping


def _aligned_vertices(folder: Path, scene: str) -> np.ndarray:
    metadata = folder / f"{scene}.txt"
    axis = read_metadata(metadata)["axisAlignment"]
    rotation = axis[:3, :3]
    if not (
        np.allclose(axis[3], [0, 0, 0, 1])
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        and np.isclose(np.linalg.det(rotation), 1, atol=1e-4)
    ):
        raise ValueError(f"{metadata}: axisAlignment must be a rigid transformation")
    mesh = folder / f"{scene}_vh_clean_2.ply"
    try:
        # ScanNet faces are triangles. Use the same memory mapping as preflight.
        vertices = PlyData.read(
            str(mesh), known_list_len={"face": {"vertex_indices": 3}}
        )["vertex"]
        xyz = np.column_stack([vertices[key] for key in "xyz"])
    except (KeyError, ValueError, PlyParseError) as exc:
        raise ValueError(f"{mesh}: invalid vertex XYZ: {exc}") from exc
    if xyz.dtype.kind not in "fiu" or not np.isfinite(xyz).all():
        raise ValueError(f"{mesh}: expected finite numeric vertex XYZ")
    # Keep ScanNet float32 precision through alignment and box construction.
    axis = axis.astype(np.result_type(xyz.dtype, np.float32), copy=False)
    return xyz @ axis[:3, :3].T + axis[:3, 3]


def read_scene_instances(scans: Path, scene: str):
    """Load the ScanNet instance groups and aligned vertices shared by both benchmarks."""
    folder = scans / scene
    aggregation = folder / f"{scene}.aggregation.json"
    segmentation = folder / f"{scene}_vh_clean_2.0.010000.segs.json"
    instances = _read_json(aggregation, _Aggregation).segGroups
    segments = _read_json(segmentation, _Segmentation).segIndices
    vertices = _aligned_vertices(folder, scene)
    if len(segments) != len(vertices):
        raise ValueError(
            f"{segmentation}: {len(segments)} segment IDs for {len(vertices)} vertices"
        )
    return instances, segments, vertices


def read_targets(scans: Path, scene: str, label_map: dict[str, int]) -> dict[int, dict]:
    """Index scoring data by ScanNet objectId, independent of annotation order."""
    instances, segments, vertices = read_scene_instances(scans, scene)
    aggregation = scans / scene / f"{scene}.aggregation.json"

    # Compute each segment's extrema once, including for unannotated objects.
    numbers, inverse = np.unique(segments, return_inverse=True)
    indices = {int(number): i for i, number in enumerate(numbers)}
    low = np.full((len(numbers), 3), np.inf, dtype=vertices.dtype)
    high = np.full_like(low, -np.inf)
    np.minimum.at(low, inverse, vertices)
    np.maximum.at(high, inverse, vertices)
    boxes, classes = {}, {}
    seen_objects, seen_segments = set(), set()
    for instance in instances:
        oid = instance.objectId
        if oid in seen_objects:
            raise ValueError(f"{aggregation}: duplicate objectId {oid}")
        seen_objects.add(oid)
        rows = []
        for segment in instance.segments:
            if segment not in indices or segment in seen_segments:
                raise ValueError(
                    f"{aggregation}: objectId {oid}: missing or repeated segment {segment}"
                )
            seen_segments.add(segment)
            rows.append(indices[segment])
        if instance.label in {"wall", "floor", "ceiling"}:
            continue
        boxes[oid] = xyz_box(np.vstack((low[rows], high[rows]))).tolist()
        classes[oid] = label_map.get(instance.label, 0)

    counts = Counter(classes.values())
    return {
        oid: {"target_box": box, "unique": counts[classes[oid]] == 1}
        for oid, box in boxes.items()
    }


def _xyz(cloud, pid: int) -> np.ndarray:
    points = np.asarray(cloud)
    name = f"ins_pcds[{pid}]"
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"{name}: expected N x D with D >= 3, got {points.shape}")
    xyz = points[:, :3]
    # Equal-sized clouds saved with dtype=object can form one 3-D object array.
    if xyz.dtype.kind == "O":
        xyz = np.asarray(xyz.tolist()).reshape(xyz.shape)
    if xyz.dtype.kind not in "fiu" or not np.isfinite(xyz).all():
        raise ValueError(f"{name}: expected finite numeric XYZ")
    return np.ascontiguousarray(xyz, dtype=np.result_type(xyz.dtype, np.float32))


def _read_mask3d(path: Path, *extra: str):
    try:
        with NpzFile(path, allow_pickle=True) as data:
            arrays = []
            for key in ("ins_pcds", *extra):
                if data.files.count(key) != 1:
                    raise ValueError(f"Missing or duplicate array {key}")
                array = data[key]
                if not isinstance(array, np.ndarray):
                    raise TypeError(f"Expected NumPy array for {key}")
                arrays.append(array)
        clouds, *metadata = arrays
        if clouds.ndim not in (1, 3):
            raise ValueError(
                f"ins_pcds: expected a sequence of point clouds, got {clouds.shape}"
            )
        return [_xyz(cloud, pid) for pid, cloud in enumerate(clouds)], *metadata
    except (BadZipFile, KeyError, TypeError, ValueError, EOFError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_points(path: Path) -> list[np.ndarray]:
    """Read trusted Mask3D ins_pcds as aligned N x 3 arrays in original ID order.

    points[proposal_id] includes even empty, low-point and suppressed proposals.
    No scene geometry, labels, images or filtering are needed for this lookup.
    """
    (points,) = _read_mask3d(path)
    return points


def _scores(path: Path, scores: np.ndarray) -> np.ndarray:
    """Parse SeqVLM decimal strings and preserve native numeric precision."""
    if scores.dtype.kind in "USO":
        values = []
        for pid, value in enumerate(scores):
            try:
                if isinstance(value, bytes):
                    value = value.decode("ascii")
                if isinstance(value, str):
                    if not re.fullmatch(
                        r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?",
                        value,
                    ):
                        raise ValueError("expected a decimal score")
                    value = float(value)
                elif isinstance(value, bool) or not isinstance(
                    value, (int, float, np.integer, np.floating)
                ):
                    raise ValueError("expected a number or decimal string")
                values.append(value)
            except ValueError as exc:
                raise ValueError(f"{path}: ins_scores[{pid}]={value!r}: {exc}") from exc
        scores = np.asarray(values)
    if scores.dtype.kind not in "fiu":
        raise ValueError(f"{path}: invalid ins_scores dtype {scores.dtype}")
    invalid = np.flatnonzero(~np.isfinite(scores) | (scores < 0) | (scores > 1))
    if invalid.size:
        pid = int(invalid[0])
        raise ValueError(
            f"{path}: ins_scores[{pid}]={scores[pid]!r}: expected a finite number in [0, 1]"
        )
    return scores


def read_proposals(path: Path) -> ProposalGroups:
    """Validate all three parallel arrays before filtering any proposal."""
    points, labels, scores = _read_mask3d(path, "ins_labels", "ins_scores")
    if labels.shape != (len(points),) or scores.shape != (len(points),):
        raise ValueError(
            f"{path}: expected one ins_labels and ins_scores entry per proposal, "
            f"got {labels.shape} and {scores.shape} for {len(points)} clouds"
        )
    names = TypeAdapter(list[Text])
    try:
        labels = names.validate_python(labels.tolist(), strict=True)
    except ValueError as exc:
        raise ValueError(f"{path}: invalid ins_labels: {exc}") from exc
    return group_proposals(points, labels, _scores(path, scores))
