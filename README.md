# <img src="ariadne.svg" alt="" width="42" height="42" align="absmiddle"> ARIADNE: Disambiguation-Guided Active Perception for Zero-Shot 3D Visual Grounding

![ARIADNE method overview. A stitched view reveals which of two red chairs faces the whiteboard.](assets/method.png)

[![Paper](https://img.shields.io/badge/Paper-OpenReview-b31b1b)](https://openreview.net/forum?id=ISGH4DAv4F)
[![Project Page](https://img.shields.io/badge/Project-Page-2f6f73)](https://matthewdm0816.github.io/ARIADNE/)

**Wentao Mo, Yang Liu** · Wangxuan Institute of Computer Technology, Peking University · ICLR 2027

ARIADNE locates objects in 3D scenes from natural language descriptions. When several objects match a description, it identifies the details that distinguish them and selects views that reveal those details. It uses a pretrained multimodal language model without task-specific training.

This repository includes [ScanRefer](#scanrefer-data) and [Nr3D](#run-ariadne-on-nr3d). Both use the same [view generation pipeline](#how-ariadne-builds-views).

## Installation

Use Linux with an NVIDIA GPU and EGL for rendering. In a fresh Python 3.12 environment, run the following commands from the repository root.

```bash
python -m pip install -r requirements-clip.txt
hf download openai/clip-vit-base-patch16 --local-dir models/clip --include '*.json' '*.txt' 'pytorch_model.bin'
```

## ScanRefer data

We evaluate on the [250 ScanRefer validation queries sampled by VLM-Grounder](https://github.com/Sage-PhysicalAI/VLM-Grounder/blob/main/outputs/query_analysis/scanrefer_250.csv). Download [SeqVLM's annotations](https://github.com/JiawLin/SeqVLM/issues/4#issuecomment-3625921960), which include the object name extracted from each description, and the ScanNet label map.

```bash
mkdir -p data
curl -fL --retry 3 https://raw.githubusercontent.com/JiawLin/SeqVLM/main/data/scanrefer_250.json -o data/scanrefer_250.json
curl -fL --retry 3 https://raw.githubusercontent.com/JiawLin/SeqVLM/main/data/scannetv2-labels.combined.tsv -o data/scannetv2-labels.combined.tsv
```

Download [Mask3D proposals](https://pan.baidu.com/s/1X9rPZsfzNH_WDBbY6y02og?pwd=i368) (code `i368`) from the [ZSVG3D authors](https://github.com/CurryYuan/ZSVG3D/issues/14#issuecomment-4660710224). Extract `mask3d_pred.tar.gz` under `data/` to obtain `data/Mask3d/scannet200`.

## ScanNet scenes

Use your existing [ScanNet v2](https://www.scan-net.org/) scans, including the original `.sens` files, both mesh resolutions and instance annotations. Set `SCANS` to the scans directory and `FRAMES` to the directory containing one folder per scene.

- Export RGB-D images and camera poses every 20 frames using [SeqVLM's frame extraction script](https://github.com/JiawLin/SeqVLM/blob/main/preprocess/extract_posed_image.py).
- For `scene0011_00`, also export all frames at their original resolution to `$FRAMES/scene0011_00/sensor_data/` using [SimpleRecon's ScanNet reader](https://github.com/nianticlabs/simplerecon/tree/main/data_scripts/scannet_wrangling_scripts). ARIADNE uses these frames for view selection and stitching, and the sampled poses for rendering.

```bash
export SCANS=/path/to/scannet/scans
export FRAMES=/path/to/posed_images
```

## Prepare ScanRefer

Following [ZSVG3D](https://github.com/CurryYuan/ZSVG3D/blob/main/zsvg/loc_interpreters_pred.py#L105-L133) and [SeqVLM](https://github.com/JiawLin/SeqVLM/blob/main/seqvlm/feat_handler.py#L36-L57), we use CLIP to match each object name to a Mask3D category in the scene. ARIADNE then [checks visibility](grounding/rgbd.py) against the ScanNet depth maps so each candidate has at least one usable view. Use the same RGB-D frames for preparation and preflight.

```bash
python prepare_scanrefer.py \
  --annotations data/scanrefer_250.json \
  --scans "$SCANS" \
  --mask3d data/Mask3d/scannet200 \
  --frames "$FRAMES" \
  --label-map data/scannetv2-labels.combined.tsv \
  --clip-model models/clip \
  --output prepared/scanrefer

python preflight.py \
  --prepared-experiment prepared/scanrefer \
  --scans "$SCANS" \
  --frames "$FRAMES" \
  --render-poses "$FRAMES" \
  --mask3d data/Mask3d/scannet200
```

## MLLM connection

The main experiment uses **Seed 2.0 Lite**. Choose an OpenAI-compatible Chat Completions endpoint that supports images and tool calling. Replace the base URL and model ID below with your provider's values, then enter your API key at the prompt.

```bash
export OPENAI_BASE_URL="https://api.example.com/v1"
export MODEL_NAME="your-model-id"
read -rsp "API key (hidden) " OPENAI_API_KEY && export OPENAI_API_KEY && echo
```

## Run ARIADNE on ScanRefer

```bash
python run_grounding.py \
  --prepared-experiment prepared/scanrefer \
  --output outputs/scanrefer \
  --visual-cache cache/visuals \
  --model "$MODEL_NAME"
```

The command evaluates all 250 queries. To try one query first, add `--case-indices 0` and change `--output` to `outputs/example`.

Run the same command again to resume an interrupted evaluation. See `outputs/scanrefer/summary.json` for accuracy and `outputs/scanrefer/results.json` for individual queries.

<details>
<summary>Optional comparison with self-hosted Qwen models</summary>

It is possible to switch to other open-weight models, like [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) and [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) with SGLang. You can serve the model on other supported hardware with sufficient memory. Model serving and EGL rendering can run on separate machines.

In a separate [SGLang environment](https://docs.sglang.io/docs/get-started/examples), start one model. Adjust [`--tp-size`](https://docs.sglang.io/docs/advanced_features/server_arguments) to the number of accelerators you use.

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3.8-27B \
  --host 127.0.0.1 --port 30000 --tp-size 2 --dtype bfloat16 \
  --context-length 262144 --enable-multimodal \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder
```

In the ARIADNE environment, run the following command once the server is ready. This example connects to a local server without sending your hosted API key. The `--local-qwen` flag disables thinking, sets `temperature=0` and `top_p=0.1`, and requests strict validation of tool arguments.

```bash
env -u OPENAI_API_KEY OPENAI_BASE_URL=http://127.0.0.1:30000/v1 \
  python run_grounding.py --prepared-experiment prepared/scanrefer \
  --model Qwen/Qwen3.8-27B --local-qwen \
  --visual-cache cache/visuals --output outputs/qwen3.8-27b
```

For Qwen3.6-27B, replace `Qwen/Qwen3.8-27B` in both commands with `Qwen/Qwen3.6-27B` and use `--output outputs/qwen3.6-27b`.

</details>

## Run ARIADNE on Nr3D

Start with the [ScanNet scenes](#scannet-scenes) and [model connection](#mllm-connection) above. Both Nr3D settings use the original ScanNet object IDs and instance masks. Download [SeqVLM's 250 queries](https://github.com/JiawLin/SeqVLM/blob/main/data/nr3d_250.json) and choose either category setting below.

```bash
mkdir -p data
curl -fL --retry 3 https://raw.githubusercontent.com/JiawLin/SeqVLM/main/data/nr3d_250.json -o data/nr3d_250.json
```

### Further Data Preparation

#### Ground-truth categories

CLIP matches the object name in the query to a category among the annotated scene objects.

```bash
python prepare_nr3d.py --annotations data/nr3d_250.json --scans "$SCANS" \
  --clip-model models/clip --output prepared/nr3d-gt
```

#### Predicted categories

We use [SPAZER's predicted object categories and category matches](https://github.com/JZ-9962/SPAZER) to form the candidate set. [VLM-Grounder's original utterances](https://github.com/Sage-PhysicalAI/VLM-Grounder/blob/main/outputs/query_analysis/nr3d_250.csv) link each tokenized query to its match. When no category matches, all eligible objects remain candidates.

```bash
curl -fL --retry 3 https://raw.githubusercontent.com/Sage-PhysicalAI/VLM-Grounder/main/outputs/query_analysis/nr3d_250.csv -o data/nr3d_250.csv
git clone --depth 1 --filter=blob:none --sparse https://github.com/JZ-9962/SPAZER.git data/SPAZER
git -C data/SPAZER sparse-checkout set --no-cone \
  '/data/processed_object_info/nr3d/pred/' '/output_nr3d/output_gpt-4o_nr3d_view_candidate.json'

python prepare_nr3d.py --annotations data/nr3d_250.json --scans "$SCANS" \
  --spazer data/SPAZER --utterances data/nr3d_250.csv --output prepared/nr3d-pred
```

### Run on  Nr3D

Set `RUN` to `nr3d-gt` or `nr3d-pred`. The summary reports overall accuracy and the Easy, Hard, View-dependent and View-independent splits.

```bash
RUN=nr3d-gt
python preflight.py --prepared-experiment "prepared/$RUN" \
  --scans "$SCANS" --frames "$FRAMES" --render-poses "$FRAMES"
python run_grounding.py --prepared-experiment "prepared/$RUN" \
  --model "$MODEL_NAME" --visual-cache cache/visuals --output "outputs/$RUN"
```

## How ARIADNE builds views

For each candidate, ARIADNE [projects its 3D points into the captured frames](grounding/rgbd.py) and checks their depth against the observed depth map. It [selects up to five photos](grounding/visual.py), [draws a tight box around the visible part of the object](grounding/annotations.py) and labels it with the same ID in every photo. It stacks the photos vertically into one image per candidate for the initial comparison.

If candidates remain ambiguous, ARIADNE can select another photo, [stitch overlapping frames](grounding/stitch.py), or [render a new view of the scene mesh](grounding/render.py).

## Results

ScanRefer validation accuracy (%).

| Method | Unique @0.25 / @0.50 | Multiple @0.25 / @0.50 | Overall @0.25 / @0.50 |
| --- | :---: | :---: | :---: |
| ARIADNE (%) | 81.8 / 77.3 | 55.4 / 47.8 | 62.4 / 55.6 |

Nr3D object identification accuracy (%).

| Method | Category labels | Easy | Hard | View-dependent | View-independent | Overall |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| ARIADNE (%) | Predicted | 75.0 | 59.7 | 64.6 | 70.1 | 68.0 |
| ARIADNE (%) | Ground truth | 91.2 | 74.6 | 75.0 | 88.9 | 83.6 |

## Citation

```bibtex
@inproceedings{mo2027ariadne,
  title = {{ARIADNE}: Disambiguation-Guided Active Perception for Zero-Shot {3D} Visual Grounding},
  author = {Mo, Wentao and Liu, Yang},
  booktitle = {International Conference on Learning Representations},
  year = {2027},
  url = {https://openreview.net/forum?id=ISGH4DAv4F}
}
```

## Acknowledgements

We thank the authors of [ScanNet](https://www.scan-net.org/), [ScanRefer](https://github.com/daveredrum/ScanRefer), [ReferIt3D](https://github.com/referit3d/referit3d), [Mask3D](https://github.com/jonasschult/mask3d), [ZSVG3D](https://github.com/CurryYuan/ZSVG3D), [VLM-Grounder](https://github.com/Sage-PhysicalAI/VLM-Grounder), [SeqVLM](https://github.com/JiawLin/SeqVLM) and [SPAZER](https://github.com/JZ-9962/SPAZER) for sharing their code and data.
