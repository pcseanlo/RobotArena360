"""Evaluator-local Gaussian geometry-buffer renderer for receiver-free shadows.

Built on Eden's gsplat backend (:class:`eden.utils.batch_splat_renderer.BatchSplatRenderer`),
which replaced the retired 2DGS ``eden.utils.splat_renderer.SplatRenderer`` (Eden #892). The
public surface the evaluator and ``nyx_shadow_composite`` call is kept unchanged:
``add_splats`` / ``add_camera`` / ``register_subset`` / ``render`` / ``render_buffers``.

Differences from the 2DGS renderer this replaces:

* ``depth`` is gsplat's alpha-normalised *expected* depth. There is no median depth, so
  ``depth_ratio`` is accepted for API compatibility but ignored.
* ``normal`` is estimated from the depth map by finite differences (the 2DGS rasteriser also
  produced a per-Gaussian ``render_normal``; gsplat does not). ``render_normal`` and
  ``distortion`` are therefore never returned; callers already fall back when they are absent.
* Only the native-catcher / plane-catcher shadow modes consume the clean RGB from ``render``;
  they are unaffected. ``gaussian-depth`` uses depth/alpha (unchanged in kind);
  ``gaussian-gbuffer`` gets the depth-gradient normal instead of the rasterised one.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from eden.options.splat import PCDOptions
from eden.utils.batch_splat_renderer import BatchSplatRenderer, SplatEntry
from eden.utils.batch_splat_renderer.batch_rasterization import batch_render
from eden.utils.batch_splat_renderer.gaussiandata import GaussianData


class GaussianDepthSplatRenderer:
    """Single-view Gaussian renderer returning RGB plus depth / alpha / normal buffers.

    Parameters
    ----------
    sh_degree: int
        Maximum SH degree to evaluate. PLYs carrying more coefficients are truncated so colours
        match the legacy renderer, which was constructed with the same degree.
    bg_color: tuple[float, float, float]
        Background colour composited behind the splats.
    device: torch.device
        CUDA device to render on.
    """

    def __init__(
        self,
        sh_degree: int = 3,
        bg_color: tuple[float, float, float] = (0.5, 0.5, 0.5),
        device: torch.device | str = "cuda",
    ):
        self.device = torch.device(device)
        self.sh_degree = int(sh_degree)
        self.bg_color = torch.tensor(bg_color, dtype=torch.float32, device=self.device)
        self.cameras: dict[str, dict[str, float | int]] = {}
        self.subset_models: dict[str, GaussianData] = {}
        self._renderer: BatchSplatRenderer | None = None
        self._gaussians: GaussianData | None = None

    # ------------------------------------------------------------------ setup

    def add_camera(self, name: str, fov_x: float, fov_y: float, width: int, height: int) -> None:
        """Register a pinhole camera. ``fov_x`` / ``fov_y`` are in radians (legacy signature).

        gsplat derives the horizontal FOV from the aspect ratio with square pixels, which is how
        the evaluator computes ``fov_x`` anyway, so only ``fov_y`` is used.
        """
        self.cameras[name] = {
            "fov_y_deg": math.degrees(float(fov_y)),
            "width": int(width),
            "height": int(height),
        }

    def add_splat(self, name: str, pcd_options: PCDOptions) -> None:
        self.add_splats({name: pcd_options})

    def add_splats(self, splats: dict[str, PCDOptions]) -> None:
        """Load every PCD and bake its placement into one shared Gaussian set.

        The legacy renderer applied ``transform(pos, quat)`` *before* ``scale(scale)``, so its
        effective world translation was ``scale * pos``. Eden's loader bakes scale first and then
        translates by ``pos``, so the stored legacy-style position is pre-scaled here (the same
        conversion ``NyxSplatEnvBase._build_light_fields`` performs).
        """
        if self._renderer is not None:
            raise RuntimeError("add_splats() may only be called once per renderer")
        entries = [
            SplatEntry(
                ply_path=pcd.path,
                pos=tuple(float(v) * float(pcd.scale) for v in pcd.pos),
                quat=tuple(float(v) for v in pcd.quat),
                scale=float(pcd.scale),
            )
            for pcd in splats.values()
        ]
        self._renderer = BatchSplatRenderer(entries, num_envs=1, device=self.device)
        template = self._renderer._loaded.template
        max_k = (self.sh_degree + 1) ** 2
        sh = template.sh if template.sh.shape[1] <= max_k else template.sh[:, :max_k].contiguous()
        self._gaussians = GaussianData(
            xyz=template.xyz,
            rot=template.rot,
            scale=template.scale,
            opacity=template.opacity,
            sh=sh,
        )

    @property
    def world_xyz(self) -> torch.Tensor:
        """World-frame centres of every loaded Gaussian, ``(G, 3)``."""
        return self._require_gaussians().xyz

    def register_subset(self, name: str, mask: torch.Tensor) -> None:
        """Persist a world-space Gaussian subset for surface-only rendering."""
        gaussians = self._require_gaussians()
        mask = torch.as_tensor(mask, device=self.device, dtype=torch.bool).reshape(-1)
        if mask.numel() != gaussians.xyz.shape[0]:
            raise ValueError(
                f"Gaussian subset mask has {mask.numel()} entries; expected {gaussians.xyz.shape[0]}"
            )
        if not bool(mask.any()):
            raise ValueError(f"Gaussian subset '{name}' is empty")
        self.subset_models[name] = GaussianData(
            xyz=gaussians.xyz[mask].clone(),
            rot=gaussians.rot[mask].clone(),
            scale=gaussians.scale[mask].clone(),
            opacity=gaussians.opacity[mask].clone(),
            sh=gaussians.sh[mask].clone(),
        )

    # ----------------------------------------------------------------- render

    def render(self, name: str, pos: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
        """Render the clean splat background from a world camera pose.

        Parameters
        ----------
        name: str
            Registered camera name.
        pos: array-like (3,)
            Camera position in the world frame.
        rot: array-like (3, 3)
            Camera rotation in the world frame (Genesis / OpenGL convention, as returned by
            ``Camera.get_transform()``); the OpenCV flip happens inside ``batch_render``.

        Returns
        -------
        torch.Tensor
            ``(H, W, 3)`` float RGB in ``[0, 1]``.
        """
        rgb, _, _ = self._rasterize(name, pos, rot, self._require_gaussians())
        return rgb.clamp(0.0, 1.0).clone()

    def render_buffers(
        self,
        name: str,
        pos: torch.Tensor,
        rot: torch.Tensor,
        *,
        subset: str | None = None,
        depth_ratio: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Render RGB, alpha, expected depth and a depth-gradient normal.

        ``depth_ratio`` selected the 2DGS median depth in the legacy renderer; gsplat only
        produces expected depth, so the argument is ignored.
        """
        if subset is not None and subset not in self.subset_models:
            raise KeyError(f"Unknown splat subset: {subset}")
        del depth_ratio  # no median depth in gsplat
        gaussians = self._require_gaussians() if subset is None else self.subset_models[subset]
        rgb, depth_acc, alpha = self._rasterize(name, pos, rot, gaussians)

        # gsplat "RGB+D" returns alpha-weighted accumulated depth; normalise to expected depth
        # and zero it where nothing was hit so unprojection treats those pixels as invalid.
        depth = torch.where(alpha > 1e-6, depth_acc / alpha.clamp_min(1e-6), torch.zeros_like(depth_acc))
        normal = self._depth_to_normal(name, pos, rot, depth[..., 0]) * alpha

        return {
            "rgb": rgb.clamp(0.0, 1.0).clone(),
            "alpha": alpha.clone(),
            "depth": depth.clone(),
            "normal": normal.clone(),
        }

    # --------------------------------------------------------------- internal

    def _require_gaussians(self) -> GaussianData:
        if self._gaussians is None:
            raise RuntimeError("No splats loaded; call add_splats() first")
        return self._gaussians

    def _camera(self, name: str) -> dict[str, float | int]:
        if name not in self.cameras:
            raise KeyError(f"Unknown splat camera: {name}")
        return self.cameras[name]

    def _rasterize(
        self, name: str, pos: torch.Tensor, rot: torch.Tensor, gaussians: GaussianData
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cam = self._camera(name)
        height, width = int(cam["height"]), int(cam["width"])
        cam_pos = torch.as_tensor(pos, dtype=torch.float32, device=self.device).reshape(1, 3)
        cam_rot = torch.as_tensor(rot, dtype=torch.float32, device=self.device).reshape(1, 9)
        bg = self.bg_color.view(1, 1, 1, 3).expand(1, height, width, 3).contiguous()
        with torch.no_grad():
            rgb, depth, alpha = batch_render(
                gaussians,
                cam_pos,
                cam_rot,
                height,
                width,
                # numpy on purpose: Eden sets torch's default device to CUDA, so a bare
                # torch.tensor(...) would land on the GPU and fail to convert.
                fovy=np.array([cam["fov_y_deg"]], dtype=np.float32),
                bg_imgs=bg,
                return_alpha=True,
            )
        return rgb[0], depth[0], alpha[0]

    def _depth_to_normal(self, name: str, pos: torch.Tensor, rot: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        """Finite-difference world-space normal from a z-depth map, ``(H, W, 3)``.

        Mirrors the legacy ``depth_to_normal``: unproject each pixel, difference along rows
        and columns, normalise the cross product, and leave a one-pixel zero border.
        """
        cam = self._camera(name)
        height, width = int(cam["height"]), int(cam["width"])
        focal = height / (2.0 * math.tan(math.radians(cam["fov_y_deg"]) / 2.0))
        cx, cy = width / 2.0, height / 2.0

        v, u = torch.meshgrid(
            torch.arange(height, device=self.device, dtype=torch.float32),
            torch.arange(width, device=self.device, dtype=torch.float32),
            indexing="ij",
        )
        # OpenCV camera frame (x right, y down, z forward), matching gsplat's z-depth.
        dirs_cv = torch.stack([(u - cx) / focal, (v - cy) / focal, torch.ones_like(u)], dim=-1)
        rot_gl = torch.as_tensor(rot, dtype=torch.float32, device=self.device).reshape(3, 3)
        rot_cv = rot_gl.clone()
        rot_cv[:, 1] *= -1
        rot_cv[:, 2] *= -1
        cam_pos = torch.as_tensor(pos, dtype=torch.float32, device=self.device).reshape(3)
        points = depth[..., None] * dirs_cv @ rot_cv.T + cam_pos

        output = torch.zeros_like(points)
        dx = points[2:, 1:-1] - points[:-2, 1:-1]
        dy = points[1:-1, 2:] - points[1:-1, :-2]
        output[1:-1, 1:-1] = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
        return output
