"""Adaptive 6-Zone (1/6th-per-node) Film Simulation Engine (Obscura, Vintage Film, Fuji Sims)."""

from __future__ import annotations

from typing import Dict

import numpy as np

from opengrade.color_engine import (
    ColorMatchTransform,
    _rgb_to_oklab,
    log_to_rec709,
)

# Each simulation defines 6 tonal zone nodes (1/6th of scene each): [dL, da, db]
# Z1: Deep Blacks (0-1/6), Z2: Shadows (1/6-2/6), Z3: Low Mids (2/6-3/6),
# Z4: High Mids (3/6-4/6), Z5: Highlights (4/6-5/6), Z6: Speculars (5/6-1)
VIBE_PROFILES: Dict[str, Dict[str, object]] = {
    "obscura": {
        "label": "Obscura (Foggy Teal)",
        "desc": "6-zone atmospheric teal-sage mist, matte blacks, preserved warm practicals",
        "target_luma": 0.36,
        "contrast": 1.02,
        "sat": 0.88,
        "vibrance": 0.0,
        "shadow_lift": 0.045,
        "highlight_cap": 0.88,
        "fog": 0.28,
        "zones6": [
            [+0.035, -0.028, -0.016],
            [-0.010, -0.026, -0.014],
            [-0.005, -0.020, -0.010],
            [0.000, -0.014, -0.006],
            [-0.025, -0.008, +0.002],
            [-0.055, 0.000, +0.006],
        ],
    },
    "vintage_film": {
        "label": "Vintage Film (Top Gun)",
        "desc": "No grain — 6-zone rich contrast, high vibrance, golden skin & deep shadows",
        "target_luma": 0.44,
        "contrast": 1.24,
        "sat": 1.16,
        "vibrance": 0.25,
        "shadow_lift": 0.0,
        "highlight_cap": 0.96,
        "fog": 0.0,
        "zones6": [
            [-0.024, -0.014, -0.010],
            [-0.014, -0.006, -0.002],
            [+0.006, +0.012, +0.024],
            [+0.012, +0.016, +0.030],
            [+0.010, +0.018, +0.034],
            [-0.010, +0.014, +0.028],
        ],
    },
    "fuji_classic_chrome": {
        "label": "Fuji Classic Chrome",
        "desc": "Documentary editorial: crisp contrast, muted blues/greens, warm skin",
        "target_luma": 0.45,
        "contrast": 1.18,
        "sat": 0.84,
        "vibrance": 0.10,
        "shadow_lift": 0.01,
        "highlight_cap": 0.94,
        "fog": 0.0,
        "zones6": [
            [-0.015, -0.010, -0.018],
            [-0.008, -0.006, -0.012],
            [0.000, +0.004, +0.010],
            [+0.006, +0.008, +0.014],
            [+0.004, +0.010, +0.016],
            [-0.010, +0.006, +0.012],
        ],
    },
    "fuji_eterna": {
        "label": "Fuji Eterna Cinema",
        "desc": "Soft cinema dynamic range, gentle roll-off, clean neutral shadows",
        "target_luma": 0.47,
        "contrast": 0.98,
        "sat": 0.90,
        "vibrance": 0.05,
        "shadow_lift": 0.025,
        "highlight_cap": 0.92,
        "fog": 0.08,
        "zones6": [
            [+0.020, -0.012, -0.006],
            [+0.010, -0.008, -0.004],
            [0.000, +0.002, +0.005],
            [0.000, +0.004, +0.008],
            [-0.012, +0.006, +0.010],
            [-0.028, +0.004, +0.008],
        ],
    },
    "fuji_velvia": {
        "label": "Fuji Velvia 50",
        "desc": "Vivid slide film: deep blacks, punchy contrast & rich color vibrance",
        "target_luma": 0.45,
        "contrast": 1.26,
        "sat": 1.24,
        "vibrance": 0.30,
        "shadow_lift": 0.0,
        "highlight_cap": 0.98,
        "fog": 0.0,
        "zones6": [
            [-0.028, -0.008, -0.014],
            [-0.016, -0.004, -0.008],
            [+0.006, +0.008, +0.016],
            [+0.012, +0.012, +0.020],
            [+0.010, +0.012, +0.022],
            [0.000, +0.008, +0.016],
        ],
    },
    "editorial": {
        "label": "Editorial",
        "desc": "Clean magazine look, neutral whites, balanced contrast",
        "target_luma": 0.47,
        "contrast": 1.12,
        "sat": 0.92,
        "vibrance": 0.08,
        "shadow_lift": 0.0,
        "highlight_cap": 0.96,
        "fog": 0.0,
        "zones6": [
            [-0.010, -0.008, -0.012],
            [-0.004, -0.004, -0.006],
            [0.000, +0.004, +0.006],
            [+0.004, +0.006, +0.008],
            [0.000, +0.006, +0.008],
            [-0.008, +0.004, +0.006],
        ],
    },
    "nostalgic": {
        "label": "Nostalgic 90s",
        "desc": "Warm amber midtones, soft lifted shadows, golden print",
        "target_luma": 0.50,
        "contrast": 0.96,
        "sat": 1.06,
        "vibrance": 0.12,
        "shadow_lift": 0.04,
        "highlight_cap": 0.92,
        "fog": 0.05,
        "zones6": [
            [+0.030, +0.010, +0.022],
            [+0.015, +0.014, +0.028],
            [+0.005, +0.018, +0.036],
            [0.000, +0.020, +0.040],
            [-0.010, +0.020, +0.042],
            [-0.025, +0.016, +0.034],
        ],
    },
    "clean": {
        "label": "Clean Rec.709",
        "desc": "Pure color-accurate camera normalization",
        "target_luma": 0.48,
        "contrast": 1.02,
        "sat": 1.0,
        "vibrance": 0.0,
        "shadow_lift": 0.0,
        "highlight_cap": 1.0,
        "fog": 0.0,
        "zones6": [[0.0, 0.0, 0.0]] * 6,
    },
}


def fit_vibe_grade(
    source_rgb: np.ndarray,
    vibe: str,
    camera_profile: str = "rec709",
    max_samples: int = 25000,
) -> ColorMatchTransform:
    """Analyze each 1/6th tonal band of the clip and adapt the 6-zone film simulation to it."""
    if vibe not in VIBE_PROFILES:
        raise ValueError(f"Unknown vibe: {vibe}")

    spec = VIBE_PROFILES[vibe]
    src_norm = log_to_rec709(source_rgb, camera_profile)
    src_lab = _rgb_to_oklab(src_norm).reshape(-1, 3)
    if src_lab.shape[0] > max_samples:
        step = max(1, src_lab.shape[0] // max_samples)
        src_lab = src_lab[::step]

    src_L = np.clip(src_lab[:, 0], 0.0, 1.0)
    src_mean = np.mean(src_lab, axis=0)
    src_median = float(np.median(src_L))
    src_std = float(np.std(src_L))

    target_luma = float(spec["target_luma"])
    if src_median < 0.32 and target_luma < 0.40:
        luma_shift = float(np.clip(0.25 * (0.34 - src_median), 0.0, 0.05))
    else:
        luma_shift = float(np.clip(0.45 * (target_luma - src_median), -0.10, 0.10))

    base_contrast = float(spec["contrast"])
    contrast_factor = float(np.clip(0.17 / max(src_std, 0.08), 0.80, 1.18))
    adaptive_contrast = float(np.clip(1.0 + (base_contrast - 1.0) * contrast_factor, 0.88, 1.32))
    if src_median < 0.30 and adaptive_contrast > 1.05:
        adaptive_contrast = 1.0 + 0.35 * (adaptive_contrast - 1.0)

    grid_L = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    shadow_lift = float(spec.get("shadow_lift", 0.0))
    highlight_cap = float(spec.get("highlight_cap", 1.0))

    curved_L = 0.5 + (grid_L - 0.5) * adaptive_contrast + luma_shift * (4.0 * grid_L * (1.0 - grid_L))
    curved_L = np.clip(curved_L, 0.0, 1.0)
    if shadow_lift > 0.0 or highlight_cap < 1.0:
        curved_L = shadow_lift + (highlight_cap - shadow_lift) * curved_L
    luma_lut = np.clip(curved_L, 0.0, 1.0).astype(np.float32)

    src_c = float(np.mean(np.sqrt(src_lab[:, 1] ** 2 + src_lab[:, 2] ** 2)))
    base_sat = float(spec["sat"]) + float(spec.get("vibrance", 0.0)) * 0.35
    sat_scale = float(np.clip(base_sat * (0.06 / max(src_c, 0.025)) ** 0.12, 0.72, 1.38))

    transport = np.eye(3, dtype=np.float32)
    transport[1, 1] = sat_scale
    transport[2, 2] = sat_scale

    # Adapt each 1/6th zone's dL to how dark/bright the clip already is in that band
    zone_shifts = np.array(spec["zones6"], dtype=np.float32).copy()
    if src_median < 0.32:
        # Protect dark zones (Z1-Z2) from getting crushed further on dark scenes
        zone_shifts[0, 0] = max(zone_shifts[0, 0], 0.020)
        zone_shifts[1, 0] = max(zone_shifts[1, 0], 0.010)

    return ColorMatchTransform(
        src_mean=src_mean.astype(np.float32),
        ref_mean=src_mean.astype(np.float32),
        transport_matrix=transport,
        luma_lut=luma_lut,
        zone_shifts=zone_shifts,
        neural_params=None,
    )
