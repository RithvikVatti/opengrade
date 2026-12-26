"""Local PyTorch neural color-grade predictor (ColorMatchNet) and differentiable evaluator."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from opengrade.color_engine import _oklab_to_rgb, _rgb_to_oklab

FEATURE_DIM = 61
PARAM_DIM = 20
DEFAULT_WEIGHTS_PATH = Path(__file__).parent / "weights" / "colormatch_net.pt"


def extract_color_features(rgb: np.ndarray, max_samples: int = 12000) -> np.ndarray:
    """Extract a 61-dim composition-invariant perceptual OKLab color descriptor."""
    lab = _rgb_to_oklab(np.clip(rgb.astype(np.float32), 0.0, 1.0)).reshape(-1, 3)
    if lab.shape[0] > max_samples:
        step = max(1, lab.shape[0] // max_samples)
        lab = lab[::step]

    L = np.clip(lab[:, 0], 0.0, 1.0)
    a = lab[:, 1]
    b = lab[:, 2]

    # 1. Three luminance zones (Shadows <0.33, Midtones 0.33..0.66, Highlights >0.66): 3 * 6 = 18
    zone_feats = []
    masks = [L < 0.33, (L >= 0.33) & (L <= 0.66), L > 0.66]
    global_mean = np.mean(lab, axis=0)
    global_std = np.std(lab, axis=0) + 1e-4
    for m in masks:
        if np.any(m):
            sub = lab[m]
            zone_feats.append(np.mean(sub, axis=0))
            zone_feats.append(np.std(sub, axis=0))
        else:
            zone_feats.append(global_mean)
            zone_feats.append(global_std)
    zone_vec = np.concatenate(zone_feats, axis=0)  # (18,)

    # 2. 16-bin Luma histogram (16,)
    luma_hist, _ = np.histogram(L, bins=16, range=(0.0, 1.0))
    luma_hist = luma_hist.astype(np.float32) / max(1, L.shape[0])

    # 3. 12-bin Chroma-weighted Hue histogram (12,)
    chroma = np.sqrt(a * a + b * b)
    hue = np.arctan2(b, a)  # [-pi, pi]
    hue_hist, _ = np.histogram(hue, bins=12, range=(-np.pi, np.pi), weights=chroma)
    hue_sum = float(np.sum(hue_hist))
    if hue_sum > 1e-6:
        hue_hist = hue_hist.astype(np.float32) / hue_sum
    else:
        hue_hist = np.zeros(12, dtype=np.float32)

    # 4. Global OKLab quantiles (5%, 25%, 50%, 75%, 95%) -> 5 * 3 = 15
    q = np.quantile(lab, [0.05, 0.25, 0.50, 0.75, 0.95], axis=0).reshape(-1).astype(np.float32)

    feat = np.concatenate([zone_vec, luma_hist, hue_hist, q], axis=0).astype(np.float32)
    return feat


def decode_raw_params(raw: np.ndarray) -> np.ndarray:
    """Map unconstrained network outputs (20,) into bounded, stable grading parameters."""
    out = np.empty(PARAM_DIM, dtype=np.float32)
    out[0:3] = 0.18 * np.tanh(raw[0:3])          # Lift RGB [-0.18, 0.18]
    out[3:6] = 1.0 + 0.35 * np.tanh(raw[3:6])    # Gamma RGB [0.65, 1.35]
    out[6:9] = 1.0 + 0.35 * np.tanh(raw[6:9])    # Gain RGB [0.65, 1.35]
    out[9:15] = 0.10 * np.tanh(raw[9:15])        # Shadow/Mid/High OKLab (a, b) split-tone
    out[15:19] = 0.14 * np.tanh(raw[15:19])      # 4-knot tone-curve deltas
    out[19] = 1.0 + 0.50 * np.tanh(raw[19])      # Saturation [0.5, 1.5]
    return out


def apply_neural_params_to_rgb(rgb: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Apply bounded 20-dim neural grade parameters to [0, 1] RGB (NumPy, LUT-safe)."""
    x = np.clip(rgb.astype(np.float32), 0.0, 1.0)

    lift = params[0:3]
    gamma = np.maximum(params[3:6], 0.2)
    gain = params[6:9]

    # 1. Lift / Gamma / Gain in RGB
    x = x * gain + lift * (1.0 - x)
    x = np.power(np.clip(x, 0.0, 1.0), 1.0 / gamma)

    # 2. Smooth 4-knot Tone Curve + 3-zone OKLab Split-Toning + Saturation
    lab = _rgb_to_oklab(x)
    L = np.clip(lab[..., 0], 0.0, 1.0)

    knots_x = np.array([0.0, 0.20, 0.40, 0.60, 0.80, 1.0], dtype=np.float32)
    knots_y = np.array(
        [0.0, 0.20 + params[15], 0.40 + params[16], 0.60 + params[17], 0.80 + params[18], 1.0],
        dtype=np.float32,
    )
    knots_y = np.clip(knots_y, 0.0, 1.0)
    lab[..., 0] = np.interp(L, knots_x, knots_y)

    # Smooth zone weights for Shadows, Midtones, Highlights
    w_sh = np.clip(1.0 - L / 0.45, 0.0, 1.0) ** 2
    w_hi = np.clip((L - 0.55) / 0.45, 0.0, 1.0) ** 2
    w_mid = np.clip(1.0 - w_sh - w_hi, 0.0, 1.0)

    sat = float(params[19])
    lab[..., 1] = lab[..., 1] * sat + w_sh * params[9] + w_mid * params[11] + w_hi * params[13]
    lab[..., 2] = lab[..., 2] * sat + w_sh * params[10] + w_mid * params[12] + w_hi * params[14]

    return np.clip(_oklab_to_rgb(lab), 0.0, 1.0).astype(np.float32)


def build_torch_model():
    """Construct the PyTorch ColorMatchNet module."""
    import torch
    import torch.nn as nn

    class ColorMatchNet(nn.Module):
        def __init__(self, in_dim: int = FEATURE_DIM * 2, hidden: int = 256, out_dim: int = PARAM_DIM):
            super().__init__()
            self.input_proj = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
            )
            self.block1 = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
            )
            self.block2 = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
            )
            self.head = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden, 128),
                nn.SiLU(),
                nn.Linear(128, out_dim),
            )

        def forward(self, src_feat: torch.Tensor, ref_feat: torch.Tensor) -> torch.Tensor:
            x = torch.cat([src_feat, ref_feat], dim=-1)
            h = self.input_proj(x)
            h = h + self.block1(h)
            h = h + self.block2(h)
            return self.head(h)

    return ColorMatchNet()


@lru_cache(maxsize=1)
def _load_trained_model(weights_path: str = str(DEFAULT_WEIGHTS_PATH)):
    path = Path(weights_path)
    if not path.exists():
        return None
    import torch

    model = build_torch_model()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state"])
    model.eval()
    return model


def predict_neural_grade(
    source_norm_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    weights_path: Optional[Path] = None,
) -> Optional[np.ndarray]:
    """Predict bounded 20-dim grade parameters using the trained local ColorMatchNet."""
    path = str(weights_path or DEFAULT_WEIGHTS_PATH)
    model = _load_trained_model(path)
    if model is None:
        return None

    import torch

    src_feat = extract_color_features(source_norm_rgb)
    ref_feat = extract_color_features(reference_rgb)
    with torch.no_grad():
        raw = model(
            torch.from_numpy(src_feat).unsqueeze(0),
            torch.from_numpy(ref_feat).unsqueeze(0),
        )[0].numpy()
    return decode_raw_params(raw)
