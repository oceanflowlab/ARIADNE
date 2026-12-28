"""Prepare Nr3D queries with ground-truth or predicted categories on ScanNet instances."""

import argparse
import ast
import csv
from collections import Counter
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import BaseModel, Field, NonNegativeInt

from grounding.nr3d import scene_instances
from grounding.proposal_cleanup import xyz_box
from grounding.scanrefer import SceneId, Text, _read_json
from prepare_scanrefer import clip_selector, write_prepared


class Query(BaseModel):
    scan_id: SceneId
    obj_name: Text
    caption: Text
    target_id: NonNegativeInt
    easy: bool
    view_dep: bool


class CategoryMatch(BaseModel):
    scene_id: SceneId
    query: Text
    matched_targets: str


class PredictedObject(BaseModel):
    bbox_id: NonNegativeInt
    target: Text
    bbox_3d: list[float] = Field(min_length=6, max_length=6)


def class_matches(spazer: Path, utterances: Path):
    # Link tokenized captions to the original utterances. Never join on the answer.
    names = {}
    with utterances.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            tokens = ast.literal_eval(row["tokens"])
            if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
                raise ValueError(f"{utterances}: invalid token list for {row['scan_id']}")
            for text in {row["utterance"], " ".join(tokens)}:
                key = row["scan_id"], text
                if key in names:
                    raise ValueError(f"{utterances}: ambiguous Nr3D query {key}")
                names[key] = row["utterance"]

    # Import only the matched category names. Discard top-k IDs, views and predictions.
    source = spazer / "output_nr3d/output_gpt-4o_nr3d_view_candidate.json"
    matches = {}
    for row in _read_json(source, list[CategoryMatch]):
        key = row.scene_id, row.query
        classes = ast.literal_eval(row.matched_targets)
        if key in matches or not isinstance(classes, set) or not all(isinstance(x, str) for x in classes):
            raise ValueError(f"{source}: invalid or duplicate category match for {key}")
        matches[key] = classes

    def lookup(scene, caption):
        try:
            return matches[scene, names[scene, caption]]
        except KeyError as exc:
            raise ValueError(f"No published category match for {scene}: {caption}") from exc

    return lookup


def scene_catalog(scans: Path, scene: str, spazer: Path | None):
    clouds, names = scene_instances(scans, scene)
    boxes = {i: xyz_box(clouds[i]).tolist() for i in names}
    if spazer is None:
        labels = names
    else:
        source = spazer / "data/processed_object_info/nr3d/pred" / f"{scene}.json"
        objects = _read_json(source, list[PredictedObject])
        labels = {obj.bbox_id: obj.target for obj in objects}
        if len(labels) != len(objects) or labels.keys() != boxes.keys():
            raise ValueError(f"{source}: object IDs disagree with ScanNet")
        for obj in objects:
            if not np.allclose(obj.bbox_3d, boxes[obj.bbox_id], rtol=0, atol=1e-6):
                raise ValueError(f"{source}: mismatched geometry for object {obj.bbox_id}")
    catalog = [
        dict(proposal_id=i, semantic_label=label, box=boxes[i], objectness=1.0)
        for i, label in labels.items()
    ]
    return catalog, names, boxes


def prepare(annotations, scans, output, *, clip_model=None, spazer=None, utterances=None):
    if (clip_model is None) == (spazer is None) or (spazer is None) != (utterances is None):
        raise ValueError("Choose --clip-model for GT categories or --spazer with --utterances for predictions")
    rows = _read_json(annotations, Annotated[list[Query], Field(min_length=1)])
    select = clip_selector(clip_model) if clip_model else None
    lookup = class_matches(spazer, utterances) if spazer else None
    inputs, references, scenes = [], [], {}
    for i, row in enumerate(rows):
        scene = row.scan_id
        if scene not in scenes:
            scenes[scene] = scene_catalog(scans, scene, spazer)
        catalog, names, boxes = scenes[scene]
        labels = [obj["semantic_label"] for obj in catalog]
        if lookup is not None:
            classes = lookup(scene, row.caption)
            if not classes.issubset(labels):
                raise ValueError(f"Case {i}: predicted categories absent from {scene}")
        else:
            classes = {select(scene, row.obj_name, labels)}
        # An empty SPAZER class match retains the whole catalog.
        candidates = [obj for obj in catalog if not classes or obj["semantic_label"] in classes]
        identity = dict(case_index=i, dataset="nr3d", scene_id=scene)
        inputs.append(dict(
            **identity, query=row.caption, object_name=row.obj_name, scene_catalog=catalog,
            label_source="predicted" if spazer else "gt", candidates=candidates,
        ))

        target = row.target_id
        if target not in names:
            raise ValueError(f"Case {i}: unknown target ID {target} in {scene}")
        references.append(dict(
            **identity, target_id=target, target_box=boxes[target], easy=row.easy, view_dep=row.view_dep,
            unique=Counter(names.values())[names[target]] == 1,
        ))
    write_prepared(output, inputs, references)
    return len(inputs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--annotations", required=True, type=Path, help="SeqVLM nr3d_250.json")
    cli.add_argument("--scans", required=True, type=Path, help="ScanNet scans directory")
    cli.add_argument("--output", required=True, type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--clip-model", type=Path, help="CLIP model directory for ground-truth categories")
    mode.add_argument("--spazer", type=Path, help="SPAZER checkout for predicted categories")
    cli.add_argument("--utterances", type=Path, help="VLM-Grounder nr3d_250.csv for --spazer")
    args = cli.parse_args()
    count = prepare(**vars(args))
    print(f"Prepared {count} Nr3D cases in {args.output}")


if __name__ == "__main__":
    main()
