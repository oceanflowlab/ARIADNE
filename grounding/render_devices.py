"""Reserve a GPU per render and isolate each EGL context in its own process."""

import getpass
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from filelock import FileLock, Timeout

from .recorder import canonical


def render_gpu_ids(requested=None):
    """Use explicit physical EGL indices or the device(s) assigned to this job."""
    if requested is not None:
        if not requested or any(type(v) is not int or v < 0 for v in requested):
            raise ValueError("Specify nonnegative EGL device indices.")
        return list(dict.fromkeys(requested))
    if "EGL_DEVICE_ID" in os.environ:
        raw = os.environ["EGL_DEVICE_ID"]
        if not raw.isdecimal():
            raise ValueError("EGL_DEVICE_ID must be a device index.")
        return [int(raw)]
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        ids = [s.strip() for s in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
        if not all(i.isdecimal() for i in ids):
            raise ValueError(
                "Specify physical EGL indices with --render-gpus for this device assignment."
            )
        return list(dict.fromkeys(map(int, ids)))
    # A single implicit device avoids taking unassigned cards on a shared host.
    return [0]


class RenderDevicePool:
    """Coordinate both threads and cooperating processes sharing the lock directory."""

    def __init__(self, devices, lock_directory=None, timeout=600):
        self.devices = render_gpu_ids(devices)
        if os.name != "posix" and self.devices != [0]:
            raise ValueError("Explicit EGL device selection requires Linux.")
        self.timeout = timeout
        self.lock_directory = Path(
            lock_directory or (Path(tempfile.gettempdir()) / f"ariadne-render-{getpass.getuser()}")
        )
        self.lock_directory.mkdir(parents=True, exist_ok=True)
        self._cursor = 0
        self._guard = threading.Lock()

    @contextmanager
    def acquire(self):
        start = time.monotonic()
        while True:
            with self._guard:
                for offset in range(len(self.devices)):
                    idx = (self._cursor + offset) % len(self.devices)
                    gpu = self.devices[idx]
                    lock = FileLock(self.lock_directory / f"gpu-{gpu}.lock")
                    try:
                        lock.acquire(timeout=0)
                    except Timeout:
                        continue
                    self._cursor = (idx + 1) % len(self.devices)
                    break
                else:
                    lock = None
            if lock is not None:
                break
            time.sleep(0.10)
        try:
            yield gpu, time.monotonic() - start
        finally:
            lock.release()

    def render(self, scene, camera, ids):
        with (
            self.acquire() as (gpu, wait),
            tempfile.TemporaryDirectory(prefix="ariadne-render-") as temp,
        ):
            folder = Path(temp)
            request = dict(
                scene=scene.ds.scene,
                camera=camera,
                ids=ids,
                axis=scene.ds.axis.tolist(),
                mesh=str(scene.mesh_path.resolve()),
                full_mesh=str(scene.ds.render_mesh.resolve()),
            )
            (folder / "request.json").write_bytes(canonical(request))
            np.savez(folder / "points.npz", **{str(pid): scene.points[pid] for pid in ids})
            env = os.environ.copy()
            env.pop("OPENAI_API_KEY", None)
            env.pop("OPENAI_BASE_URL", None)
            if sys.platform.startswith("linux"):
                env.update(
                    PYOPENGL_PLATFORM="egl", EGL_DEVICE_ID=str(gpu), CUDA_VISIBLE_DEVICES=str(gpu)
                )
            env["OPENCV_OPENCL_RUNTIME"] = "disabled"
            python = env.get("ARIADNE_RENDER_PYTHON", sys.executable)
            command = [python, "-B", "-m", "grounding.render_devices", str(folder)]
            try:
                result = subprocess.run(
                    command,
                    cwd=Path(__file__).resolve().parents[1],
                    env=env,
                    timeout=self.timeout,
                    capture_output=True,
                    encoding="utf-8",
                    errors="replace",
                )
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(f"Render on GPU {gpu} exceeded {self.timeout}s") from exc
            if result.returncode:
                raise RuntimeError(
                    f"GPU {gpu} failed to render {scene.ds.scene}: {result.stderr.strip() or result.stdout.strip()}"
                )
            info = json.loads((folder / "output.json").read_bytes())
            image = np.load(folder / "image.npy", allow_pickle=False)
            info["metadata"].update(render_gpu_id=gpu, render_queue_wait_seconds=wait)
            return image, info["drawn"], info["metadata"]


def _worker(folder):
    from .render import MeshRenderer

    request = json.loads((folder / "request.json").read_bytes())
    ids = request["ids"]
    clouds = [None] * (max(ids) + 1)
    with np.load(folder / "points.npz", allow_pickle=False) as data:
        for pid in ids:
            clouds[pid] = data[str(pid)]
    renderer = MeshRenderer(
        Path(request["mesh"]),
        np.asarray(request["axis"]),
        clouds,
        render_mesh=Path(request["full_mesh"]),
        scene_id=request["scene"],
    )
    image, drawn, metadata = renderer.annotated_view(request["camera"], ids)
    np.save(folder / "image.npy", image, allow_pickle=False)
    (folder / "output.json").write_bytes(canonical(dict(drawn=drawn, metadata=metadata)))


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
