"""Indexed, vertex-colored ScanNet meshes and offscreen OpenGL rasterization."""

import os
import sys
from functools import cached_property

import numpy as np
import trimesh


def load_mesh(path, alignment):
    mesh = trimesh.load(str(path), process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError(f"{path}: expected a nonempty triangle mesh")
    if not mesh.visual.defined or mesh.visual.kind != "vertex":
        raise ValueError(f"{path}: missing vertex colors")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError(f"{path}: non-finite vertex coordinates")
    mesh.apply_transform(alignment)
    return mesh


def _load_gl():
    # Select EGL before importing PyOpenGL on headless Linux. Windows uses
    # pyrender's hidden native context. EGL_DEVICE_ID belongs to the caller.
    if sys.platform.startswith("linux"):
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import pyrender

    return pyrender


def _device():
    from OpenGL import GL

    name = GL.glGetString(GL.GL_RENDERER)
    if not name:
        raise RuntimeError("No active OpenGL context for ARIADNE Render")
    name = name.decode("utf-8", errors="replace")
    if any(
        word in name.lower()
        for word in (
            "llvmpipe",
            "softpipe",
            "swrast",
            "swiftshader",
            "software rasterizer",
            "gdi generic",
            "microsoft basic render",
        )
    ):
        raise RuntimeError(f"Render requires hardware OpenGL, but the driver selected {name}")
    return name


def cv_to_gl(pose_c2w: np.ndarray) -> np.ndarray:
    """OpenCV camera pose -> OpenGL (pyrender) camera pose."""
    return pose_c2w @ np.diag([1.0, -1.0, -1.0, 1.0])


class Rasterizer:
    """Keep vertex arrays on the host, creating and closing GL resources on the calling thread."""

    def __init__(self, path, alignment):
        self.path = path
        self.alignment = alignment
        self.device = None

    @cached_property
    def buffers(self):
        mesh = load_mesh(self.path, self.alignment)
        v = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
        f = np.ascontiguousarray(mesh.faces, dtype=np.int32)
        tri = v[f]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        vn = np.zeros_like(v)
        np.add.at(vn, f.reshape(-1), np.repeat(fn, 3, axis=0))
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        col = np.ascontiguousarray(mesh.visual.vertex_colors.astype(np.float32) / 255.0)
        if col.shape[1] == 3:
            col = np.concatenate([col, np.ones((len(col), 1), np.float32)], 1)
        return dict(positions=v, normals=vn, color_0=col, indices=f)

    def render(self, spec):
        """Render the chosen camera with FLAT shading, face culling and metric depth."""
        intr = spec["intr"]
        buffers = self.buffers
        try:
            pyrender = _load_gl()
            renderer = pyrender.OffscreenRenderer(intr.width, intr.height)
        except Exception as exc:
            raise RuntimeError(
                f"Cannot initialize offscreen OpenGL for {self.path}. Check the GPU driver and EGL device: {exc}"
            ) from exc
        try:
            self.device = _device()
            material = pyrender.MetallicRoughnessMaterial(
                alphaMode="OPAQUE",
                baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                metallicFactor=0.0,
                roughnessFactor=0.9,
            )
            primitive = pyrender.Primitive(
                **buffers, material=material, mode=pyrender.constants.GLTF.TRIANGLES
            )
            scene = pyrender.Scene(ambient_light=np.ones(3), bg_color=[1, 1, 1, 0])
            scene.add(pyrender.Mesh(primitives=[primitive]))
            camera = pyrender.IntrinsicsCamera(
                intr.fx,
                intr.fy,
                intr.cx,
                intr.cy,
                znear=spec.get("znear", 0.05),
                zfar=spec.get("zfar", 40.0),
            )
            scene.main_camera_node = scene.add(camera, pose=cv_to_gl(spec["pose"]))
            scene.bg_color = np.array([c / 255 for c in (38, 42, 46)] + [0.0])
            return renderer.render(scene, flags=pyrender.RenderFlags.FLAT)
        finally:
            renderer.delete()
