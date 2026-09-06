"""Evaluator-local Gaussian geometry-buffer extension for receiver-free shadows."""

from __future__ import annotations

import torch

from eden.utils.splat_renderer import SplatRenderer
from eden.utils.splat_renderer.scene.gaussian_model import GaussianInferenceModel


class GaussianDepthSplatRenderer(SplatRenderer):
    """Extend Eden's RGB renderer without modifying Eden's public API."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.subset_models: dict[str, GaussianInferenceModel] = {}

    def register_subset(self, name: str, mask: torch.Tensor) -> None:
        """Persist a world-space Gaussian subset for surface-only rendering."""
        mask = torch.as_tensor(mask, device=self.device, dtype=torch.bool).reshape(-1)
        if mask.numel() != self.big_model._xyz.shape[0]:
            raise ValueError(
                f"Gaussian subset mask has {mask.numel()} entries; expected {self.big_model._xyz.shape[0]}"
            )
        if not bool(mask.any()):
            raise ValueError(f"Gaussian subset '{name}' is empty")

        model = GaussianInferenceModel(self.sh_degree)
        for attribute in (
            "_xyz",
            "_rotation",
            "_opacity",
            "_features_rest",
            "_features_dc",
            "_scaling",
        ):
            setattr(model, attribute, getattr(self.big_model, attribute)[mask].clone().requires_grad_())
        self.subset_models[name] = model

    def render_buffers(
        self,
        name: str,
        pos: torch.Tensor,
        rot: torch.Tensor,
        *,
        subset: str | None = None,
        depth_ratio: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Render RGB, alpha, depth, normals, and available auxiliary buffers.

        ``depth_ratio`` selects the 2DGS surface depth: 0 (default) keeps the
        expected depth used by existing modes; 1 uses the median depth, which
        is sharper at silhouettes for bounded tabletop scenes.
        """
        if name not in self.cameras:
            raise KeyError(f"Unknown splat camera: {name}")
        if subset is not None and subset not in self.subset_models:
            raise KeyError(f"Unknown splat subset: {subset}")

        self.cameras[name].set_extrinsics(rot @ self.p_mat, pos)
        model = self.big_model if subset is None else self.subset_models[subset]
        render_kwargs = {"early_return": False}
        if float(depth_ratio) != 0.0:
            render_kwargs["depth_ratio"] = float(depth_ratio)
        render_pkg = model.render(self.cameras[name], self.bg_color, **render_kwargs)
        output: dict[str, torch.Tensor] = {
            "rgb": render_pkg["render"].permute(1, 2, 0).clone(),
        }
        for source_key, output_key in {
            "rend_alpha": "alpha",
            "surf_depth": "depth",
            "surf_normal": "normal",
            "rend_normal": "render_normal",
            "rend_dist": "distortion",
        }.items():
            value = render_pkg.get(source_key)
            if value is not None:
                output[output_key] = value.permute(1, 2, 0).clone()
        return output
