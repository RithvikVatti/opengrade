"""Automatic paired color-grade dataset generator for training ColorMatchNet."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

from opengrade.neural_model import (
    FEATURE_DIM,
    PARAM_DIM,
    apply_neural_params_to_rgb,
    decode_raw_params,
    extract_color_features,
)


def _generate_synthetic_scene(rng: np.random.Generator, size: int = 64) -> np.ndarray:
    """Generate a diverse natural-statistics image (sky, foliage, skin tones, shadows, highlights)."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    img = np.zeros((size, size, 3), dtype=np.float32)

    # Background gradient (sky / room / backdrop)
    c_top = rng.uniform(0.15, 0.90, size=3).astype(np.float32)
    c_bot = rng.uniform(0.05, 0.70, size=3).astype(np.float32)
    img = c_top * (1.0 - y[..., None]) + c_bot * y[..., None]

    # Random color patches (objects, foliage, neon, shadows)
    n_patches = int(rng.integers(3, 8))
    for _ in range(n_patches):
        cx, cy = rng.uniform(0.1, 0.9, size=2)
        rx, ry = rng.uniform(0.12, 0.45, size=2)
        mask = np.exp(-0.5 * (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2))[..., None]
        patch_col = rng.uniform(0.03, 0.95, size=3).astype(np.float32)
        img = img * (1.0 - 0.7 * mask) + patch_col * (0.7 * mask)

    # Inject a realistic skin-tone subject region ~60% of the time
    if rng.random() < 0.6:
        cx, cy = rng.uniform(0.25, 0.75, size=2)
        r = rng.uniform(0.12, 0.25)
        mask = np.exp(-0.5 * (((x - cx) / r) ** 2 + ((y - cy) / r) ** 2))[..., None]
        skin_base = np.array([0.72, 0.52, 0.42], dtype=np.float32) * rng.uniform(0.65, 1.15)
        img = img * (1.0 - 0.85 * mask) + np.clip(skin_base, 0.05, 0.95) * (0.85 * mask)

    # Subtle sensor texture
    img += rng.normal(0.0, 0.015, size=img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def _identity_grade() -> np.ndarray:
    """Exact identity grade parameters (no change)."""
    out = np.zeros(PARAM_DIM, dtype=np.float32)
    out[3:6] = 1.0  # gamma = 1
    out[6:9] = 1.0  # gain = 1
    out[19] = 1.0   # sat = 1
    return out


def _sample_cinematic_grade(rng: np.random.Generator) -> np.ndarray:
    """Sample realistic cinematic color-grade parameters in raw (unbounded) space."""
    if rng.random() < 0.20:
        return _identity_grade()

    raw = rng.normal(0.0, 0.30, size=PARAM_DIM).astype(np.float32)
    archetype = int(rng.integers(0, 6))
    if archetype == 0:  # Teal & Orange
        raw[9] = -0.45; raw[10] = -0.35
        raw[13] = 0.35; raw[14] = 0.45
    elif archetype == 1:  # Kodak 2383 Warm Print
        raw[0:3] = np.array([-0.10, -0.04, 0.04], dtype=np.float32)
        raw[13] = 0.30; raw[14] = 0.50
        raw[16] = -0.20; raw[17] = 0.20
    elif archetype == 2:  # Moody Matte / Bleach Bypass
        raw[0:3] = np.array([0.18, 0.18, 0.20], dtype=np.float32)
        raw[19] = -0.60
        raw[15] = 0.20; raw[18] = -0.20
    elif archetype == 3:  # Cool Noir
        raw[9:15] = np.array([-0.25, -0.45, -0.15, -0.30, -0.10, -0.15], dtype=np.float32)
    elif archetype == 4:  # Subtle near-identity grade
        raw *= 0.25
    elif archetype == 5:  # CineStill 800T / Golden Vintage film print
        raw[9:15] = np.array([-0.18, -0.25, 0.08, 0.14, 0.16, 0.24], dtype=np.float32)
        raw[16] = -0.18; raw[17] = 0.22
    return decode_raw_params(raw)


def load_base_scenes(samples_dir: Path | None = None, num_synthetic: int = 240, seed: int = 42) -> List[np.ndarray]:
    """Load real sample images (if any) plus diverse synthetic scenes."""
    scenes: List[np.ndarray] = []
    if samples_dir is not None and samples_dir.exists():
        for p in sorted(samples_dir.iterdir()):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                img = Image.open(p).convert("RGB")
                img.thumbnail((128, 128), Image.Resampling.LANCZOS)
                scenes.append(np.asarray(img, dtype=np.float32) / 255.0)

    rng = np.random.default_rng(seed)
    for _ in range(num_synthetic):
        scenes.append(_generate_synthetic_scene(rng, size=64))
    return scenes


def build_paired_dataset(
    num_pairs: int = 6000,
    samples_dir: Path | None = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (src_features, ref_features, target_params) training pairs."""
    scenes = load_base_scenes(samples_dir=samples_dir, num_synthetic=240, seed=seed)
    scene_feats = [extract_color_features(s, max_samples=4096) for s in scenes]

    rng = np.random.default_rng(seed + 1)
    src_feats = np.empty((num_pairs, FEATURE_DIM), dtype=np.float32)
    ref_feats = np.empty((num_pairs, FEATURE_DIM), dtype=np.float32)
    targets = np.empty((num_pairs, PARAM_DIM), dtype=np.float32)

    n_scenes = len(scenes)
    for i in range(num_pairs):
        idx_src = int(rng.integers(0, n_scenes))
        # Mix same-scene (50%) and cross-scene (50%) reference grading pairs
        idx_ref = idx_src if (rng.random() < 0.5) else int(rng.integers(0, n_scenes))

        src_scene = scenes[idx_src]
        # 35% of training pairs simulate desaturated Log-normalized (e.g. Apple Log 2) indoor/outdoor clips
        if rng.random() < 0.35:
            src_scene = np.clip(0.5 + (src_scene - 0.5) * rng.uniform(0.55, 0.85), 0.0, 1.0)
            src_feat = extract_color_features(src_scene, max_samples=4096)
        else:
            src_feat = scene_feats[idx_src]

        gt_params = _sample_cinematic_grade(rng)
        graded_ref = apply_neural_params_to_rgb(scenes[idx_ref], gt_params)

        src_feats[i] = src_feat
        ref_feats[i] = extract_color_features(graded_ref, max_samples=4096)
        targets[i] = gt_params

    return src_feats, ref_feats, targets
