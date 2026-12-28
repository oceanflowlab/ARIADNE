"""Run ARIADNE on prepared ScanRefer or Nr3D queries and score the predictions."""

import argparse
import asyncio
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from filelock import FileLock

from grounding.data import checksum, inputs, load_views, references, source_version
from grounding.engine import Grounder, Settings
from grounding.evaluation import evaluate
from grounding.observation_advice import ObservationAdvice
from grounding.observation_transport import TransportSettings
from grounding.recorder import Recorder, digest, redact
from grounding.render_devices import RenderDevicePool, render_gpu_ids
from grounding.visual import Visuals


class ScheduledVisuals(Visuals):
    """Queries share one scene's mutable frame cache. GPU work uses separate processes."""

    async def propose(self, scene, required):
        async with self.scene.frames_lock:
            return await super().propose(scene, required)

    async def _tool(self, key, request, *args, **kwargs):
        if request["tool"] in ("local", "stitch"):
            async with self.scene.frames_lock:
                return await super()._tool(key, request, *args, **kwargs)
        return await super()._tool(key, request, *args, **kwargs)


def parse_args():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepared-experiment", type=Path, required=True)
    cli.add_argument(
        "--data-manifest", type=Path, help="Default: manifest.json in the prepared directory"
    )
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--visual-cache", type=Path, required=True)
    cli.add_argument("--model", required=True, help="Model ID served by OPENAI_BASE_URL")
    cli.add_argument(
        "--local-qwen",
        action="store_true",
        help="Use self-hosted Qwen settings (no thinking, temperature 0, top_p 0.1, strict tools)",
    )
    cli.add_argument(
        "--prompt-version",
        choices=("frozen", "alternative"),
        default="frozen",
        help="Select a complete set of instructions for all five stages (default: frozen)",
    )
    cli.add_argument(
        "--full-trace",
        action="store_true",
        help="Also archive model messages, image copies and detailed per-operation traces",
    )
    cli.add_argument("--workers", type=int, help="Concurrent queries (default: one per selected GPU)")
    cli.add_argument(
        "--render-gpus", type=int, nargs="+", help="Physical EGL indices for Render, e.g. 0 or 0 1"
    )
    cli.add_argument(
        "--case-indices", type=int, nargs="+", help="Only process the specified case_index values"
    )
    return cli.parse_args()


def load_run(args):
    prepared = args.prepared_experiment
    source = prepared / "inference_inputs.json"
    truth = prepared / "scoring_reference.json"
    manifest = json.loads((args.data_manifest or prepared / "manifest.json").read_bytes())
    if (
        not manifest["ready"]
        or manifest["prepared_inputs_sha256"] != checksum(source)
        or manifest["references_sha256"] != checksum(truth)
    ):
        raise ValueError("Prepared data and manifest do not match. Run preflight.py again.")
    records, refs = inputs(source), references(truth)
    indices = args.case_indices if args.case_indices is not None else sorted(records)
    if not indices or len(indices) != len(set(indices)) or set(indices) - records.keys():
        raise ValueError("Select distinct case indices present in the prepared data")
    return {i: records[i] for i in indices}, {i: refs[i] for i in indices}, manifest


async def predict(
    record, recorder, views, model_name, settings, transport, *, prompt_version="frozen", local_qwen=False
):
    base = {"case_index": record["case_index"], "scene_id": record["scene_id"]}
    if not record["candidates"]:
        return dict(base, status="no_candidates", proposal_id=None, pred_box=None)
    if len(record["candidates"]) == 1:
        result = await Grounder(None, None, recorder, settings=settings).run(record)
        return dict(
            base,
            status="prediction",
            proposal_id=result["proposal_id"],
            pred_box=result["box"],
            stop_reason=result["stop_reason"],
        )
    from grounding.model import ModelDecisions, encode_image_to_base64

    model = ModelDecisions(
        recorder, model_key=model_name, prompt_version=prompt_version, local_qwen=local_qwen
    )
    try:
        visuals = ScheduledVisuals(views, recorder, encode_image_to_base64)
        advice = ObservationAdvice(visuals, recorder, settings=transport, execute=True)
        result = await Grounder(
            model, visuals, recorder, settings=settings, observation_advice=advice
        ).run(record)
        return dict(
            base,
            status="prediction",
            proposal_id=result["proposal_id"],
            pred_box=result["box"],
            stop_reason=result["stop_reason"],
        )
    finally:
        await model.aclose()


async def run(args):
    records, refs, manifest = load_run(args)
    settings = Settings(batch_size=4, verification_rounds=5, seed=0)
    transport = TransportSettings(history_weight=0.15, graph_weight=0.25)
    devices = render_gpu_ids(args.render_gpus)
    workers = len(devices) if args.workers is None else args.workers
    if workers < 1:
        raise ValueError("--workers must be positive")
    pool = RenderDevicePool(devices)
    spec = dict(
        model=args.model,
        local_qwen=args.local_qwen,
        prompt_version=args.prompt_version,
        full_trace=args.full_trace,
        endpoint_digest=digest(os.environ.get("OPENAI_BASE_URL", "")),
        settings=asdict(settings),
        transport=asdict(transport),
        cases=sorted(records),
        manifest=digest(manifest),
        source=source_version(),
        runner=checksum(__file__),
        visual_cache=str(args.visual_cache.resolve()),
        object_box_numbers_in_model_text=False,
        local_view_mode="projected_canvas",
        automatic_visual_tools=True,
        output_retries=8,
    )
    out = Recorder(args.output, full_trace=args.full_trace)
    if (out.root / "run.json").exists():
        if out.load("run.json") != spec:
            raise ValueError(
                "Existing output belongs to a different run. Choose a new --output directory."
            )
    elif any(p.name != ".run.lock" for p in out.root.iterdir()):
        raise ValueError("Please use an empty output directory.")
    out.save("run.json", spec)
    out.save("run_config.json", dict(spec, model_concurrency=workers, render_gpu_ids=devices))
    predictions, pending = {}, {}
    gate = asyncio.Semaphore(workers)
    grouped = defaultdict(list)
    for case in records.values():
        grouped[case["scene_id"]].append(case)
    remaining = {name: len(group) for name, group in grouped.items()}
    scenes = {}
    started = time.time()

    async def open_scene(scene):
        views = await asyncio.to_thread(load_views, scene, manifest, args.visual_cache)
        views.frames_lock = asyncio.Lock()
        views.render_pool = pool
        return views

    async def one(case):
        i, scene = case["case_index"], case["scene_id"]
        async with gate:
            rec = Recorder(
                out.root / "cases" / f"{i:04d}_{scene}",
                asset_root=out.root / "recorded_images",
                full_trace=args.full_trace,
            )
            try:
                if (rec.root / "prediction.json").exists():
                    row = rec.load("prediction.json")
                elif (rec.root / "result.json").exists():
                    result = rec.load("result.json")
                    row = dict(
                        case_index=i,
                        scene_id=scene,
                        status="prediction",
                        proposal_id=result["proposal_id"],
                        pred_box=result["box"],
                        stop_reason=result["stop_reason"],
                    )
                    rec.save("prediction.json", row)
                else:
                    views = None
                    if len(case["candidates"]) > 1:
                        if scene not in scenes:
                            scenes[scene] = asyncio.create_task(open_scene(scene))
                        views = await scenes[scene]
                    row = await predict(
                        case,
                        rec,
                        views,
                        args.model,
                        settings,
                        transport,
                        prompt_version=args.prompt_version,
                        local_qwen=args.local_qwen,
                    )
                    rec.save("prediction.json", row)
                if (rec.root / "pending.json").exists() and rec.load("pending.json").get(
                    "status"
                ) != "resolved":
                    rec.save(
                        "pending.json",
                        dict(
                            status="resolved",
                            previous_error=rec.load("pending.json"),
                            resolved_at=time.time(),
                        ),
                    )
                scored = evaluate({i: row}, {i: refs[i]})[0][0]
                rec.save(
                    "evaluation.json",
                    dict(scored, usage=rec.usage_summary(), run_config_sha256=digest(spec)),
                )
                return i, row, None
            except Exception as exc:
                error = dict(
                    case_index=i,
                    type=type(exc).__name__,
                    message=redact(str(exc)),
                    traceback=redact(traceback.format_exc()),
                    resume_from="first incomplete operation",
                )
                print(
                    f"[pending] case {i} ({scene}): {error['type']}: {error['message']}",
                    file=sys.stderr,
                    flush=True,
                )
                rec.save("pending.json", error)
                rec.event("case_pending", error=error)
                return (
                    i,
                    dict(
                        case_index=i,
                        scene_id=scene,
                        status="error",
                        error_type=error["type"],
                        pred_box=None,
                    ),
                    error,
                )
            finally:
                remaining[scene] -= 1
                if not remaining[scene]:
                    scenes.pop(scene, None)

    def save_progress(status):
        rows, summary = evaluate(predictions, refs)
        out.save("predictions.json", [predictions[i] for i in sorted(predictions)])
        out.save("results.json", rows)
        out.save("summary.json", summary)
        out.save(
            "progress.json",
            dict(
                status=status,
                started_at=started,
                updated_at=time.time(),
                summary=summary,
                pending=pending,
            ),
        )
        return summary

    tasks = [asyncio.create_task(one(case)) for group in grouped.values() for case in group]
    try:
        for task in asyncio.as_completed(tasks):
            i, row, error = await task
            predictions[i] = row
            if error:
                pending[i] = error
            save_progress("running")
            print(f"[{len(predictions)}/{len(records)}] case {i}: {row['status']}", flush=True)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    summary = save_progress("pending" if pending else "complete")
    print(json.dumps(summary, indent=2))
    if pending:
        failures = ", ".join(f"case {i}" for i in sorted(pending))
        raise RuntimeError(f"Unfinished queries: {failures}. Repeat the command to resume.")


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / ".run.lock", timeout=0):
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
