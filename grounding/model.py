"""Pydantic AI decisions with selectable instructions and optional message capture."""

import asyncio
import base64
import hashlib
import json
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path

from PIL import Image
from pydantic import TypeAdapter
from pydantic_ai.usage import UsageLimits
from pydantic_core import to_jsonable_python

from . import prompts, prompts_alternative
from .image_context import describe_image
from .recorder import digest
from .schema import OUTPUT_TYPES, ObservationPlan, check_output
from .vlm import ChatClient


def encode_image_to_base64(path):
    with Image.open(path) as image:
        buf = BytesIO()
        if image.mode not in ("L", "RGB", "CMYK"):
            image = image.convert("RGB")
        image.save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")


class ModelDecisions:
    def __init__(
        self, recorder, model_key, output_retries=8, *, transport=None, prompt_version="frozen",
        local_qwen=False,
    ):
        import pydantic_ai
        from pydantic_ai.usage import RunUsage

        self.recorder = recorder
        self.model_key = model_key
        if not model_key.strip() or output_retries < 0:
            raise ValueError("Specify a model name and a nonnegative retry count.")
        if prompt_version == "frozen":
            instructions = prompts
            # The frozen file has separate model-directed and program-directed planners.
            self.stage_prompts = {**prompts.STAGES, "next": prompts.AUTOMATIC_OBSERVATION_PROMPT}
        elif prompt_version == "alternative":
            instructions = prompts_alternative
            self.stage_prompts = dict(instructions.STAGES)
        else:
            raise ValueError(f"Unknown prompt version: {prompt_version}")
        self.prompt_version = prompt_version
        self.output_types = {**OUTPUT_TYPES, "next": ObservationPlan}
        self.system_prompts = {stage: instructions.SYSTEM for stage in OUTPUT_TYPES}
        for stage in ("batch", "verify", "final"):
            self.system_prompts[stage] += "\n" + instructions.IMAGE_GUIDANCE
        self.client = ChatClient(transport, local_qwen=local_qwen)
        self.backend = backend = self.client.model(model_key)
        self.encode_image = encode_image_to_base64
        self.model_config = {
            "model_key": model_key,
            "api_model": backend.model_name,
            "endpoint_sha256": digest(self.client.url),
        }
        self.usage = RunUsage()
        self.lock = asyncio.Lock()
        self.agents = {}
        for stage, output_type in self.output_types.items():
            agent = pydantic_ai.Agent(
                backend,
                system_prompt=self.system_prompts[stage],
                output_type=output_type,
                deps_type=dict,
                output_retries=output_retries,
                instrument=recorder.instrumentation(),
            )

            def validator_for(stage_name):
                async def validate(ctx, output):
                    try:
                        check_output(
                            stage_name, output, ctx.deps["payload"], image_count=ctx.deps["image_count"]
                        )
                    except ValueError as exc:
                        ctx.deps["operation"].feedback(str(exc))
                        raise pydantic_ai.ModelRetry(str(exc)) from exc
                    return output

                return validate

            agent.output_validator(validator_for(stage))
            self.agents[stage] = agent

    async def aclose(self):
        await self.client.aclose()

    async def ask(self, key, stage, payload, views=()):
        import pydantic_ai

        views = list(views)
        if stage not in self.output_types:
            raise ValueError(f"Unknown decision stage: {stage}")
        if stage in ("batch", "verify", "final") and not views:
            raise ValueError(f"{stage} requires at least one image.")
        if stage in ("claims", "next") and views:
            raise ValueError(f"{stage} only accepts text.")
        descriptions = [describe_image(view, payload, i, len(views)) for i, view in enumerate(views, 1)]
        # The single interface records exact prompts and the output format. No
        # logging, API calls or retry loops are scattered through the controller.
        identity = {
            "stage": stage,
            "prompt_version": self.prompt_version,
            "payload": payload,
            "views": list(views),
            "image_sha256": [
                hashlib.sha256(Path(v["image_path"]).read_bytes()).hexdigest() for v in views
            ],
            "system_prompt": self.system_prompts[stage],
            "stage_prompt": self.stage_prompts[stage],
            "model_key": self.model_key,
            "output_schema": TypeAdapter(self.output_types[stage]).json_schema(),
            "model_config": self.model_config,
            "model_settings": to_jsonable_python(getattr(self.backend, "settings", None)),
            "image_descriptions": descriptions,
        }
        async with self.lock:
            completed = self.recorder.checkpoint("model", key, identity)
            if completed is not None:
                parsed = TypeAdapter(self.output_types[stage]).validate_python(completed["output"])
                check_output(stage, parsed, payload, image_count=len(views))
                return parsed
            with self.recorder.operation("model", key, identity) as op:
                text = (
                    self.stage_prompts[stage]
                    + "\nINPUT DATA:\n"
                    + json.dumps(payload, ensure_ascii=False)
                )
                legacy_only = bool(views) and all(
                    v.get("metadata", {}).get("local_mode") == "legacy_canvas" for v in views
                )
                if legacy_only:
                    mapping = [
                        {"image_number": i, "proposal_id": v["metadata"]["canvas_object_id"]}
                        for i, v in enumerate(views, 1)
                    ]
                    text += (
                        "\nORIGINAL LOCAL CANVASES: Each image is the unchanged original canvas for one object. "
                        "Every red box within that image identifies the same mapped object. "
                        "Use this one-based image-number to stable object-ID mapping:\n"
                        + json.dumps(mapping)
                    )
                elif views and all(
                    v.get("metadata", {}).get("local_mode") == "projected_canvas" for v in views
                ):
                    mapping = [
                        {
                            "image_number": i,
                            "proposal_id": v["metadata"]["canvas_object_id"],
                            "panel_count": v["metadata"]["panel_count"],
                        }
                        for i, v in enumerate(views, 1)
                    ]
                    text += (
                        "\nPER-OBJECT LOCAL CANVASES: Each image stacks separate original photographs vertically. "
                        "Every panel uses the current tight box and the same stable object number. "
                        "The panels are different photographs, not one continuous panorama. "
                        "Use this one-based image-number to stable object-ID mapping:\n"
                        + json.dumps(mapping)
                    )
                parts = [text]
                image_inputs = []
                if views:
                    for view, metadata in zip(views, descriptions):
                        path = Path(view["image_path"])
                        encoded = await asyncio.to_thread(self.encode_image, str(path))
                        parts.append("IMAGE METADATA:\n" + json.dumps(metadata, ensure_ascii=False))
                        data_url = "data:image/jpeg;base64," + encoded
                        parts.append(
                            pydantic_ai.ImageUrl(url=data_url, vendor_metadata={"detail": "high"})
                        )
                        if self.recorder.full_trace:
                            image_inputs.append(
                                {
                                    "view_id": view["view_id"],
                                    "source_path": str(path),
                                    "source_sha256": identity["image_sha256"][len(image_inputs)],
                                    "sent_data_url": data_url,
                                    "metadata": metadata,
                                    "metadata_sent_as_separate_text": True,
                                }
                            )
                if self.recorder.full_trace:
                    op.artifact(
                        "sent_input",
                        {
                            "system_prompt": self.system_prompts[stage],
                            "user_text": text,
                            "images_in_message_order": image_inputs,
                            "output_schema": identity["output_schema"],
                            "model": getattr(self.backend, "model_name", self.model_key),
                            "model_settings": identity["model_settings"],
                            "model_config": self.model_config,
                        },
                    )
                before = to_jsonable_python(self.usage)
                capture = (
                    pydantic_ai.capture_run_messages() if self.recorder.full_trace else nullcontext()
                )
                with capture as messages:
                    try:
                        result = await self.agents[stage].run(
                            parts,
                            deps={"payload": payload, "operation": op, "image_count": len(views)},
                            usage=self.usage,
                            usage_limits=UsageLimits(request_limit=None),
                        )
                    finally:
                        if messages is not None:
                            op.framework_messages(messages)
                            op.artifact(
                                "usage", {"before": before, "after": to_jsonable_python(self.usage)}
                            )
                # Messages are the raw framework model replies, before the
                # output validator. Parsed output is stored separately.
                op.complete(
                    result.output, usage_before=before, usage_after=to_jsonable_python(self.usage)
                )
                return result.output
