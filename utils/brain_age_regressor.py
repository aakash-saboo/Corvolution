"""Frozen brain-age PointNet++ regressor for differentiable INR training."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Batch, Data

from utils.utils import calculate_mean_curvature

# The brain-age regressor package is vendored in EXTERNAL_DATA/brain_age_regressor.
_BRAIN_AGE_SRC = Path(__file__).resolve().parents[1] / "EXTERNAL_DATA" / "brain_age_regressor" / "src"
if _BRAIN_AGE_SRC.is_dir() and str(_BRAIN_AGE_SRC) not in sys.path:
    sys.path.insert(0, str(_BRAIN_AGE_SRC))

from brain_age.config import Config, validate_config
from brain_age.data.coarsening import load_levels
from brain_age.models.factory import build_model, requires_graph


def _check_curvature_consistency(cfg: Config, state: dict) -> None:
    ckpt_has_curv = state.get("curv_mean") is not None
    if cfg.data.use_curvature != ckpt_has_curv:
        raise ValueError(
            f"Config use_curvature={cfg.data.use_curvature} does not match "
            f"checkpoint (curvature stats "
            f"{'present' if ckpt_has_curv else 'absent'})"
        )


class FrozenBrainAgeRegressor(nn.Module):
    """Loads a trained brain-age model and runs differentiable inference."""

    def __init__(self, config_path: str, checkpoint_path: str, device: torch.device) -> None:
        super().__init__()
        cfg = Config.from_yaml(config_path)
        validate_config(cfg)

        levels = load_levels(cfg.data.graph_cache)[0] if requires_graph(cfg.model) else None
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        _check_curvature_consistency(cfg, state)

        self.model = build_model(cfg.model, levels).to(device)
        self.model.load_state_dict(state["model_state"])
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        self.use_curvature = cfg.data.use_curvature
        self.normalize = cfg.data.normalize

        if self.normalize and state.get("norm_mean") is not None:
            self.register_buffer("norm_mean", state["norm_mean"].float())
            self.register_buffer("norm_std", state["norm_std"].float())
        else:
            self.register_buffer("norm_mean", torch.zeros(3))
            self.register_buffer("norm_std", torch.ones(3))

        if self.use_curvature and state.get("curv_mean") is not None:
            self.register_buffer("curv_mean", state["curv_mean"].float().reshape(()))
            self.register_buffer("curv_std", state["curv_std"].float().reshape(()))
        else:
            self.register_buffer("curv_mean", torch.zeros(()))
            self.register_buffer("curv_std", torch.ones(()))

    def build_normalized_features_from_curvature(
        self, verts: Tensor, curv: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Normalize vertex coordinates and precomputed curvature into model features.

        Args:
            verts: (B, N, 3) vertex coordinates.
            curv: (B, N) per-vertex mean curvature.

        Returns:
            x: (B, N, C) feature tensor (C=3 or 4 with curvature).
            pos: (B, N, 3) normalized spatial coordinates.
        """
        if verts.dim() == 2:
            verts = verts.unsqueeze(0)
        if curv.dim() == 1:
            curv = curv.unsqueeze(0)

        x = verts
        if self.normalize:
            x = (x - self.norm_mean.view(1, 1, 3)) / self.norm_std.view(1, 1, 3)

        if self.use_curvature:
            curv_norm = curv
            if self.normalize:
                curv_norm = (curv_norm - self.curv_mean) / self.curv_std
            x = torch.cat([x, curv_norm.unsqueeze(-1)], dim=-1)

        pos = x[..., :3]
        return x, pos

    def build_features(
        self, verts: Tensor, faces: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Build normalized PointNet++ features from differentiable mesh vertices.

        Args:
            verts: (B, N, 3) vertex coordinates.
            faces: (F, 3) or (B, F, 3) face indices.

        Returns:
            x: (B, N, C) feature tensor (C=3 or 4 with curvature).
            pos: (B, N, 3) normalized spatial coordinates.
        """
        if verts.dim() == 2:
            verts = verts.unsqueeze(0)
        batch_size = verts.shape[0]

        if faces.dim() == 2:
            batched_faces = faces.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            batched_faces = faces

        curv = calculate_mean_curvature(verts, batched_faces).squeeze(-1)
        return self.build_normalized_features_from_curvature(verts, curv)

    def predict_ages_from_features(self, x: Tensor, pos: Tensor) -> Tensor:
        """Predict brain age for a batch of pre-built feature tensors.

        Args:
            x: (G, N, C) per-graph node features.
            pos: (G, N, 3) per-graph normalized coordinates.

        Returns:
            (G,) predicted ages.
        """
        data_list = [Data(x=x[g], pos=pos[g]) for g in range(x.shape[0])]
        pyg_batch = Batch.from_data_list(data_list).to(x.device)
        return self.model(pyg_batch)

    def predict_ages(self, verts: Tensor, faces: Tensor) -> Tensor:
        """Predict brain age for each mesh in the batch.

        Args:
            verts: (B, N, 3) vertex coordinates (differentiable).
            faces: (F, 3) or (B, F, 3) face indices.

        Returns:
            (B,) predicted ages.
        """
        x, pos = self.build_features(verts, faces)
        return self.predict_ages_from_features(x, pos)
