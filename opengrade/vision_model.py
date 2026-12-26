"""Pretrained MobileNetV3-Small vision-backbone color-grade predictor (VisionGradeNet)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from opengrade.neural_model import (
    FEATURE_DIM,
    PARAM_DIM,
    apply_neural_params_to_rgb,
    decode_raw_params,
    extract_color_features,
)

VISION_WEIGHTS_PATH = Path(__file__).parent / "weights" / "vision_grade_net.pt"
VISION_INPUT_SIZE = 160


def apply_vision_params_to_rgb(rgb: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Apply predicted 20-dim vision grade parameters to [0, 1] RGB."""
    return apply_neural_params_to_rgb(rgb, params)


def _prep_vision_tensor(rgb: np.ndarray):
    import torch

    arr = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    img = Image.fromarray(arr).resize((VISION_INPUT_SIZE, VISION_INPUT_SIZE), Image.Resampling.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    return torch.from_numpy(x.transpose(2, 0, 1))


def build_vision_model(pretrained_backbone: bool = True):
    """Construct VisionGradeNet using MobileNetV3-Small + OKLab color features."""
    import torch
    import torch.nn as nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    class VisionGradeNet(nn.Module):
        def __init__(self):
            super().__init__()
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained_backbone else None
            backbone = mobilenet_v3_small(weights=weights)
            self.features = backbone.features
            self.pool = backbone.avgpool
            # MobileNetV3-Small outputs 576-d pooled visual features
            for p in self.features.parameters():
                p.requires_grad = False

            in_dim = (576 + FEATURE_DIM) * 2
            self.head = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, PARAM_DIM),
            )

        def encode_image(self, img_t: torch.Tensor, feat_t: torch.Tensor) -> torch.Tensor:
            v = self.pool(self.features(img_t)).flatten(1)
            return torch.cat([v, feat_t], dim=-1)

        def forward(
            self,
            src_img: torch.Tensor,
            src_feat: torch.Tensor,
            ref_img: torch.Tensor,
            ref_feat: torch.Tensor,
        ) -> torch.Tensor:
            e_src = self.encode_image(src_img, src_feat)
            e_ref = self.encode_image(ref_img, ref_feat)
            return self.head(torch.cat([e_src, e_ref], dim=-1))

    return VisionGradeNet()


@lru_cache(maxsize=1)
def _load_vision_model(weights_path: str = str(VISION_WEIGHTS_PATH)):
    path = Path(weights_path)
    if not path.exists():
        return None
    import torch

    model = build_vision_model(pretrained_backbone=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state"])
    model.eval()
    return model


def predict_vision_grade(
    source_norm_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    weights_path: Optional[Path] = None,
) -> Optional[np.ndarray]:
    """Predict 20-dim grade parameters using the trained VisionGradeNet."""
    path = str(weights_path or VISION_WEIGHTS_PATH)
    model = _load_vision_model(path)
    if model is None:
        return None

    import torch

    src_t = _prep_vision_tensor(source_norm_rgb).unsqueeze(0)
    ref_t = _prep_vision_tensor(reference_rgb).unsqueeze(0)
    src_f = torch.from_numpy(extract_color_features(source_norm_rgb)).unsqueeze(0)
    ref_f = torch.from_numpy(extract_color_features(reference_rgb)).unsqueeze(0)

    with torch.no_grad():
        raw = model(src_t, src_f, ref_t, ref_f)[0].numpy()
    return decode_raw_params(raw)
