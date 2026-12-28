r"""Prepare separate ARIADNE inference inputs and scoring references for ScanRefer.

Example for the public 250-query subset:
  python prepare_scanrefer.py --annotations data/scanrefer_250.json --scans scans \
      --mask3d data/Mask3d/scannet200 --output prepared/scanrefer \
      --label-map data/scannetv2-labels.combined.tsv \
      --frames posed_images --clip-model models/clip

Annotations are a JSON array in case order, including any preselected subset.
Each row needs scene_id (sceneNNNN_NN), object_id (zero-based integer or
decimal string), object_name and description. If token is present, its strings
joined with spaces supply the query. Otherwise the query is description.
SeqVLM subset rows with scan_id, target_id, obj_name and caption are also
accepted. Use one complete format per row. The caption is used directly.
Object names are used verbatim, including any underscores.

For S = scene_id, scans/S/ must contain S.aggregation.json (segGroups with
objectId, label and segments), S_vh_clean_2.0.010000.segs.json (segIndices),
S_vh_clean_2.ply (raw vertex XYZ in segmentation order) and S.txt (axisAlignment).
The label TSV maps raw_category to nyu40id. Count the target class across all
scene instances except wall, floor and ceiling. Unmapped categories share ID 0.

Use the ZSVG3D Mask3D release linked in the README. Ragged arrays require pickle.
ins_pcds holds P aligned N x D clouds (D >= 3, first three columns XYZ).
ins_labels and ins_scores are length-P vectors of class strings and finite
scores in [0, 1] (numbers or decimal strings). Their original zero-based
positions are the only proposal IDs.

Supply either a top-1 class map or a local CLIP directory. Example class map:
  {"scene0000_00": {"office chair": "chair", "tv": "monitor"}}
The keys are exact annotation object names. Each value must be a Mask3D label
in that scene after removing clouds with fewer than 40 points. CLIP compares
the object name and distinct remaining labels by cosine similarity, each
formatted as "a {name} in a scene". No network access or downloads are needed.

Group boxes at 3D IoU >= 0.90, keeping the first ID, label, score and box.
For each query, check detections of the selected class with score > 0.1.
Both the detection and its group representative must qualify for a Local
view in at least one tracked RGB-D frame each. If no group qualifies,
retry without the class constraint.
Both output files are JSON arrays in annotation order. inference_inputs.json
contains proposals with boxes [cx, cy, cz, dx, dy, dz] in aligned meters.
Only scoring_reference.json contains target_box and unique.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from grounding.rgbd import RGBDScene
from grounding.scanrefer import (
    read_annotations,
    read_class_map,
    read_label_map,
    read_proposals,
    read_targets,
)


def clip_selector(directory: Path):
    if not directory.is_dir():
        raise FileNotFoundError(f"Expected a local CLIP model directory: {directory}")
    try:
        import torch
        from transformers import AutoTokenizer, CLIPTextModelWithProjection
    except ImportError as exc:
        raise ImportError(
            "--clip-model requires torch and transformers, or use --class-map"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(
        directory,
        model_max_length=512,
        use_fast=True,
        clean_up_tokenization_spaces=True,
        local_files_only=True,
    )
    model, info = CLIPTextModelWithProjection.from_pretrained(
        directory, local_files_only=True, output_loading_info=True
    )
    # Full CLIP checkpoints also contain unused image weights. All text
    # weights, including the projection, must come from this checkpoint.
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(
                f"{directory}: invalid CLIP text checkpoint, {key}: {info[key]}"
            )
    model.eval()

    def encode(scene, names):
        tokens = tokenizer(
            [f"a {name} in a scene" for name in names],
            padding=True,
            return_tensors="pt",
        )
        features = model(**tokens).text_embeds
        lengths = torch.linalg.vector_norm(features, dim=-1, keepdim=True)
        if not torch.isfinite(lengths).all() or (lengths == 0).any():
            raise ValueError(f"{scene}: invalid CLIP text embeddings for {names!r}")
        return features / lengths

    scene_features = {}

    def select(scene, name, labels):
        with torch.inference_mode():
            if scene not in scene_features:
                # Match SeqVLM's set of all non-low-point member labels.
                classes = list(set(labels))
                scene_features[scene] = classes, encode(scene, classes)
            classes, features = scene_features[scene]
            query = encode(scene, [name])
            return classes[int((query @ features.T).argmax())]

    return select


def _mapped_selector(path: Path):
    mapping = read_class_map(path)

    def select(scene, name, labels):
        if name not in mapping.get(scene, {}):
            raise ValueError(f"{path}: no class for {scene}, object_name {name!r}")
        label = mapping[scene][name]
        if label not in labels:
            raise ValueError(
                f"{path}: {scene}, {name!r}: no eligible Mask3D label {label!r}"
            )
        return label

    return select


def prepare(
    annotations: Path,
    scans: Path,
    mask3d: Path,
    output: Path,
    *,
    frames: Path,
    label_map: Path | None = None,
    class_map: Path | None = None,
    clip_model: Path | None = None,
) -> int:
    """Validate all scenes before replacing either file. Return the case count."""
    if class_map is not None and clip_model is not None:
        raise ValueError("Choose either --class-map or --clip-model")
    rows = read_annotations(annotations)
    categories = read_label_map(
        label_map or scans.parent / "scannetv2-labels.combined.tsv"
    )
    select = (
        clip_selector(clip_model)
        if clip_model is not None
        else _mapped_selector(class_map or mask3d / "class_map.json")
    )

    # Process one scene at a time so decoded frames and point clouds stay bounded.
    by_scene = defaultdict(list)
    for index, row in enumerate(rows):
        by_scene[row.scene_id].append((index, row))
    inputs, references = [None] * len(rows), [None] * len(rows)
    for number, (scene, queries) in enumerate(by_scene.items(), 1):
        print(f"[{number}/{len(by_scene)}] Checking visibility in {scene}", flush=True)
        targets = read_targets(scans, scene, categories)
        groups = read_proposals(mask3d / f"{scene}.npz")
        labels = list(groups.members_by_label)
        names = dict.fromkeys(row.object_name for _, row in queries)
        matched = {name: select(scene, name, labels) for name in names} if labels else {}
        candidates = groups.candidates(RGBDScene(scene, scans, frames), set(matched.values()))
        for index, row in queries:
            oid = int(row.object_id)
            if oid not in targets:
                raise ValueError(
                    f"{annotations}: case {index}: {scene} has no eligible objectId {oid}"
                )
            identity = {"case_index": index, "scene_id": scene}
            inputs[index] = {
                **identity,
                "query": row.query,
                "object_name": row.object_name,
                "candidates": candidates[matched[row.object_name]] if labels else [],
                "scene_catalog": groups.catalog,
            }
            references[index] = {**identity, **targets[oid]}

    write_prepared(output, inputs, references)
    return len(rows)


def write_prepared(output: Path, inputs: list, references: list):
    """Only replace the evaluation inputs after both JSON files have been written."""
    output.mkdir(parents=True, exist_ok=True)
    files = {"inference_inputs.json": inputs, "scoring_reference.json": references}
    with TemporaryDirectory(dir=output) as staging:
        for filename, data in files.items():
            with (Path(staging) / filename).open("w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False, allow_nan=False)
                file.write("\n")
        for filename in files:
            (Path(staging) / filename).replace(output / filename)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--annotations",
        required=True,
        type=Path,
        metavar="FILE",
        help="ScanRefer JSON array",
    )
    parser.add_argument(
        "--scans",
        required=True,
        type=Path,
        metavar="DIR",
        help="ScanNet scans directory",
    )
    parser.add_argument(
        "--mask3d",
        required=True,
        type=Path,
        metavar="DIR",
        help="ZSVG3D Mask3D prediction directory (scannet200)",
    )
    parser.add_argument(
        "--frames",
        required=True,
        type=Path,
        metavar="DIR",
        help="Parent of the ScanNet RGB-D frame directories used for visibility checks",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        metavar="DIR",
        help="Destination for both JSON arrays",
    )
    parser.add_argument(
        "--label-map",
        type=Path,
        metavar="FILE",
        help="ScanNet TSV (default: scannetv2-labels.combined.tsv beside scans/)",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--class-map",
        type=Path,
        metavar="FILE",
        help="Precomputed top-1 classes (default: class_map.json inside --mask3d)",
    )
    source.add_argument(
        "--clip-model",
        type=Path,
        metavar="DIR",
        help="Local Hugging Face CLIP weights and tokenizer (requires torch and transformers)",
    )
    args = parser.parse_args()
    count = prepare(**vars(args))
    print(f"Prepared {count} ScanRefer cases in {args.output}")


if __name__ == "__main__":
    main()
