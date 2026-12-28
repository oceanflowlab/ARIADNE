"""Keep resumable checkpoints and usage by default. Full traces are opt-in."""

import gzip
import hashlib
import json
import os
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path

from pydantic_core import to_jsonable_python


def canonical(value):
    return json.dumps(
        to_jsonable_python(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def redact(value):
    # A proxy error may echo its Authorization header into a trace or exception.
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        return value
    if len(key) < 8:
        return value.replace("Bearer " + key, "Bearer [redacted]")
    return value.replace(key, "[redacted]")


class Recorder:
    def __init__(self, root, asset_root=None, *, full_trace=False):
        self.root = Path(root).resolve()
        self.full_trace = full_trace
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.started = time.monotonic()
        self.session_id = uuid.uuid4().hex
        self.asset_root = Path(asset_root).resolve() if asset_root else self.root / "assets"
        self._instrumentation = None

    def instrumentation(self):
        """Pydantic AI emits model spans; export them locally through this recorder."""
        if self._instrumentation is None:
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor
            from pydantic_ai.models.instrumented import InstrumentationSettings

            provider = TracerProvider()
            provider.add_span_processor(SimpleSpanProcessor(_RecorderSpanExporter(self)))
            self._instrumentation = InstrumentationSettings(
                tracer_provider=provider,
                include_content=self.full_trace,
                include_binary_content=self.full_trace,
                version=3,
            )
        return self._instrumentation

    def save(self, name, value, *, compressed=False):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = canonical(value)
        if os.environ.get("OPENAI_API_KEY"):
            raw = redact(raw.decode("utf-8")).encode("utf-8")
        if compressed:
            raw = gzip.compress(raw, compresslevel=3, mtime=0)
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        temporary.write_bytes(raw)
        temporary.replace(path)
        return str(path.relative_to(self.root))

    def load(self, name):
        path = self.root / name
        raw = path.read_bytes()
        if path.suffix == ".gz":
            raw = gzip.decompress(raw)
        return json.loads(raw)

    def event(self, event, **data):
        if event == "run_started" and not self.full_trace:
            record = data.pop("record", {})
            data.update(case_index=record.get("case_index"), scene_id=record.get("scene_id"))
        item = {
            "event": event,
            "time": time.time(),
            "elapsed_seconds": time.monotonic() - self.started,
            "recorder_session": self.session_id,
            **to_jsonable_python(data),
        }
        with self.lock, (self.root / "events.jsonl").open("a", encoding="utf-8") as out:
            out.write(redact(json.dumps(item, ensure_ascii=False)) + "\n")

    def capture_file(self, source):
        source = Path(source)
        raw = source.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        if not self.full_trace:
            return {"sha256": checksum}
        self.asset_root.mkdir(parents=True, exist_ok=True)
        target = self.asset_root / (checksum + source.suffix.lower())
        if not target.exists():
            temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
            temporary.write_bytes(raw)
            temporary.replace(target)
        return {
            "original_path": str(source),
            "recorded_path": str(target),
            "sha256": checksum,
            "bytes": len(raw),
        }

    def usage_summary(self):
        total = {"requests": 0, "input_tokens": 0, "output_tokens": 0}
        path = self.root / "events.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                e = json.loads(line)
                if e["event"] == "framework_span" and e.get("model_operation") == "chat":
                    total["requests"] += 1
                    total["input_tokens"] += e.get("input_tokens", 0)
                    total["output_tokens"] += e.get("output_tokens", 0)
        return total

    def checkpoint(self, kind, key, inputs):
        path = f"completed/{kind}-{key}.json"
        if not (self.root / path).is_file():
            return None
        value = self.load(path)
        if value["input_sha256"] != digest(inputs):
            raise RuntimeError(
                f"Saved {kind}/{key} belongs to different inputs; use a new run directory."
            )
        self.event("operation_resumed", kind=kind, key=key, completed_file=path)
        return value

    @contextmanager
    def operation(self, kind, key, inputs):
        op = RecordedOperation(self, kind, key, inputs)
        try:
            yield op
        except BaseException as exc:
            op.fail(exc)
            raise

    def transition(self, name, before, after, **details):
        if not self.full_trace:
            return
        path = self.save(
            f"states/{uuid.uuid4().hex}.json.gz",
            {"before": before, "after": after, "details": details},
            compressed=True,
        )
        self.event("state_transition", name=name, artifact=path)

    def finish(self, output):
        self.save("result.json", output)
        self.event("completed", result_file="result.json", proposal_id=output.get("proposal_id"))


class RecordedOperation:
    def __init__(self, recorder, kind, key, inputs):
        self.recorder, self.kind, self.key = recorder, kind, key
        self.directory = (
            f"operations/{kind}-{key}-{uuid.uuid4().hex[:12]}" if recorder.full_trace else None
        )
        self.inputs = inputs
        self.started = time.monotonic()
        if recorder.full_trace:
            path = self.artifact("input", inputs)
            recorder.event("operation_start", kind=kind, key=key, input_file=path)

    def artifact(self, name, value):
        if not self.recorder.full_trace:
            return None
        return self.recorder.save(self.directory + "/" + name + ".json.gz", value, compressed=True)

    def framework_messages(self, messages):
        from pydantic_ai.messages import ModelMessagesTypeAdapter

        # Preserve the framework's native serialization, including retry messages
        # and the data URLs containing the actual JPEG sent to the provider.
        serialized = json.loads(ModelMessagesTypeAdapter.dump_json(messages))
        return self.artifact("framework_messages", serialized)

    def feedback(self, reason):
        self.recorder.event(
            "format_feedback", kind=self.kind, key=self.key, operation=self.directory, reason=reason
        )

    def complete(self, output, **metadata):
        path = self.artifact("output", output)
        record = {
            "input_sha256": digest(self.inputs),
            "output": to_jsonable_python(output),
            "elapsed_seconds": time.monotonic() - self.started,
            **metadata,
        }
        if self.recorder.full_trace:
            record["operation"] = self.directory
        self.recorder.save(f"completed/{self.kind}-{self.key}.json", record)
        self.recorder.event(
            "operation_complete",
            kind=self.kind,
            key=self.key,
            output_file=path or f"completed/{self.kind}-{self.key}.json",
            elapsed_seconds=record["elapsed_seconds"],
            **metadata,
        )

    def fail(self, exc):
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        path = self.artifact("error", error)
        self.recorder.event(
            "operation_pending",
            kind=self.kind,
            key=self.key,
            error_file=path,
            error=f"{type(exc).__name__}: {exc}",
        )


class _RecorderSpanExporter:
    """Duck-typed OpenTelemetry exporter. It never sends content to a cloud service."""

    def __init__(self, recorder):
        self.recorder = recorder

    def export(self, spans):
        from opentelemetry.sdk.trace.export import SpanExportResult

        for span in spans:
            if not self.recorder.full_trace and span.attributes.get("gen_ai.operation.name") != "chat":
                continue
            name = None
            if self.recorder.full_trace:
                name = (
                    f"framework_trace/{span.context.trace_id:032x}-{span.context.span_id:016x}.json.gz"
                )
                self.recorder.save(name, json.loads(span.to_json()), compressed=True)
            self.recorder.event(
                "framework_span",
                name=span.name,
                artifact=name,
                start_time=span.start_time,
                end_time=span.end_time,
                model_operation=span.attributes.get("gen_ai.operation.name"),
                input_tokens=span.attributes.get("gen_ai.usage.input_tokens", 0),
                output_tokens=span.attributes.get("gen_ai.usage.output_tokens", 0),
            )
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=30000):
        return True
