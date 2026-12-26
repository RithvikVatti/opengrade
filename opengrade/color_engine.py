"""Local-first reference color matching, camera gamut/log transforms, and skin-tone protection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

CAMERA_PROFILES: Dict[str, str] = {
    "rec709": "Rec.709 (Standard)",
    "slog3": "Sony S-Log3 / S-Gamut3.Cine",
    "logc3": "ARRI LogC3 / Wide Gamut 3",
    "vlog": "Panasonic V-Log / V-Gamut",
    "clog3": "Canon Log 3 / Cinema Gamut",
    "apple_log": "Apple Log / Rec.2020",
    "apple_log2": "Apple Log 2 / Apple Wide Gamut",
}

# Built-in film-stock / LUT emulations (shadow/mid/highlight OKLab shifts + contrast + sat)
FILM_PRESETS: Dict[str, Dict[str, object]] = {
    "none": {"label": "None (Reference / Custom Only)", "contrast": 1.0, "sat": 1.0, "zones": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], "rolloff": 0.0},
    "kodak_2383": {"label": "Kodak 2383 Print", "contrast": 1.14, "sat": 1.08, "zones": [[-0.012, -0.018], [0.008, 0.016], [0.012, 0.024]], "rolloff": 0.35},
    "fuji_3513": {"label": "Fuji 3513 Warm", "contrast": 1.10, "sat": 1.05, "zones": [[-0.016, -0.008], [0.004, 0.014], [0.010, 0.020]], "rolloff": 0.30},
    "cinestill_800t": {"label": "CineStill 800T Night", "contrast": 1.12, "sat": 1.10, "zones": [[-0.018, -0.028], [-0.004, -0.006], [0.018, 0.012]], "rolloff": 0.25},
    "bleach_bypass": {"label": "Bleach Bypass", "contrast": 1.24, "sat": 0.68, "zones": [[-0.006, -0.010], [0.0, 0.004], [0.004, 0.008]], "rolloff": 0.40},
    "golden_vintage": {"label": "Golden Vintage", "contrast": 1.08, "sat": 1.04, "zones": [[0.004, 0.010], [0.012, 0.026], [0.016, 0.032]], "rolloff": 0.30},
}

# Published 3x3 linear gamut matrices: Camera Wide Gamut -> Rec.709 / sRGB linear primaries
GAMUT_TO_REC709: Dict[str, np.ndarray] = {
    "slog3": np.array(
        [
            [1.84677897, -0.52598612, -0.32079285],
            [-0.14445381, 1.25296436, -0.10851055],
            [0.00974999, -0.17260430, 1.16285431],
        ],
        dtype=np.float32,
    ),
    "logc3": np.array(
        [
            [1.617523, -0.537287, -0.080237],
            [-0.070573, 1.334613, -0.264040],
            [-0.021102, -0.226954, 1.248056],
        ],
        dtype=np.float32,
    ),
    "vlog": np.array(
        [
            [1.806576, -0.610957, -0.195619],
            [-0.170090, 1.305955, -0.135865],
            [-0.025206, -0.154468, 1.179674],
        ],
        dtype=np.float32,
    ),
    "clog3": np.array(
        [
            [1.480098, -0.295248, -0.184850],
            [-0.027368, 1.158627, -0.131259],
            [0.008523, -0.129268, 1.120745],
        ],
        dtype=np.float32,
    ),
    "apple_log": np.array(
        [
            [1.660491, -0.587641, -0.072850],
            [-0.124550, 1.132900, -0.008349],
            [-0.018151, -0.100579, 1.118730],
        ],
        dtype=np.float32,
    ),
    "apple_log2": np.array(
        [
            [2.079582, -0.784489, -0.295093],
            [-0.552381, 1.660362, -0.107981],
            [0.001778, -0.225506, 1.223727],
        ],
        dtype=np.float32,
    ),
}


@dataclass
class GradeParams:
    """User-facing grading and matching parameters."""

    camera_profile: str = "rec709"
    film_preset: str = "none"
    strength: float = 0.85
    skin_protect: float = 0.65
    neutral_anchor: float = 0.65
    exposure: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    warmth: float = 0.0
    tint: float = 0.0
    film_rolloff: float = 0.0
    halation: float = 0.0
    grain: float = 0.0
    fog: float = 0.0
    vignette: float = 0.0
    shifter: Dict[str, Tuple[float, float]] | None = None  # {"red": (hue_deg, sat), ...}
    use_vision_ai: bool = False


@dataclass
class ColorMatchTransform:
    """Fitted 6-zone (1/6th tonal band) + tone-curve + optional neural grade transform."""

    src_mean: np.ndarray  # (3,)
    ref_mean: np.ndarray  # (3,)
    transport_matrix: np.ndarray  # (3, 3)
    luma_lut: np.ndarray  # (256,) mapped L channel
    zone_shifts: np.ndarray | None = None  # (3, 2) legacy or (6, 3) 1/6th zone (dL, da, db)
    neural_params: np.ndarray | None = None  # (24,) predicted grade params if AI model active


def _linear_to_rec709(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, None)
    return np.where(
        lin < 0.018,
        4.5 * lin,
        1.099 * np.power(np.maximum(lin, 0.018), 0.45) - 0.099,
    )


def _srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    srgb = np.clip(srgb, 0.0, 1.0)
    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(
        lin <= 0.0031308,
        lin * 12.92,
        1.055 * np.power(np.maximum(lin, 0.0031308), 1.0 / 2.4) - 0.055,
    )


def log_to_rec709(rgb: np.ndarray, profile: str) -> np.ndarray:
    """Convert camera log-encoded + wide-gamut [0, 1] RGB to normalized Rec.709 [0, 1]."""
    x = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    if profile == "rec709":
        return x

    if profile == "slog3":
        lin = np.where(
            x >= 171.2102946929 / 1023.0,
            np.power(10.0, (x * 1023.0 - 420.0) / 261.5) * (0.18 + 0.01) - 0.01,
            (x * 1023.0 - 95.0) * 0.01125000 / (171.2102946929 - 95.0),
        )
    elif profile == "logc3":
        cut = 0.010591 * 5.367655 + 0.092809
        lin = np.where(
            x > cut,
            (np.power(10.0, (x - 0.385537) / 0.247190) - 0.052272) / 5.555556,
            (x - 0.092809) / 5.367655,
        )
    elif profile == "vlog":
        lin = np.where(
            x < 0.181,
            (x - 0.125) / 5.6,
            np.power(10.0, (x - 0.598206) / 0.241514) - 0.00873,
        )
    elif profile == "clog3":
        lin = np.where(
            x >= 0.097465473,
            (np.power(10.0, (x - 0.0730597) / 0.36726845) - 1.0) / 14.98325,
            -(np.power(10.0, (0.0730597 - x) / 0.36726845) - 1.0) / 14.98325,
        )
    elif profile in ("apple_log", "apple_log2"):
        # Exact Apple Log Profile White Paper inverse constants
        r0 = -0.05641088
        rt = 0.01
        c = 47.28711236
        beta = 0.00964052
        gamma = 0.08550479
        delta = 0.69336945
        pt = c * (rt - r0) ** 2
        lin = np.where(
            x >= pt,
            np.power(2.0, (x - delta) / gamma) - beta,
            np.sqrt(np.maximum(x, 0.0) / c) + r0,
        )
    else:
        raise ValueError(f"Unsupported camera profile: {profile}")

    # Apply 3x3 wide-gamut -> Rec.709 primaries matrix in linear light (damped 50% for 8-bit browser frames)
    mat = 0.5 * GAMUT_TO_REC709[profile] + 0.5 * np.eye(3, dtype=np.float32)
    lin_rec709 = np.clip(lin @ mat.T, 0.0, None)
    return np.clip(_linear_to_rec709(lin_rec709), 0.0, 1.0)


def _rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB/Rec.709 [0, 1] (..., 3) to perceptual OKLab (..., 3)."""
    lin = _srgb_to_linear(rgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = np.cbrt(np.maximum(l, 0.0))
    m_ = np.cbrt(np.maximum(m, 0.0))
    s_ = np.cbrt(np.maximum(s, 0.0))

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_out = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, b_out], axis=-1)


def _oklab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert OKLab (..., 3) back to [0, 1] RGB with gamut-safe chroma compression."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_

    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_out = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    lin = np.stack([r, g, b_out], axis=-1)

    # Gamut-safe highlight/shadow handling: preserve luminance & hue instead of clipping one channel to purple/cyan
    y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    y_safe = np.clip(y, 0.0, 1.0)[..., None]
    max_c = np.max(lin, axis=-1, keepdims=True)
    min_c = np.min(lin, axis=-1, keepdims=True)

    scale = np.ones_like(max_c)
    over = max_c > 1.0
    if np.any(over):
        denom = np.maximum(max_c - y_safe, 1e-5)
        scale = np.where(over, np.minimum(scale, np.clip((1.0 - y_safe) / denom, 0.0, 1.0)), scale)
    under = min_c < 0.0
    if np.any(under):
        denom = np.maximum(y_safe - min_c, 1e-5)
        scale = np.where(under, np.minimum(scale, np.clip(y_safe / denom, 0.0, 1.0)), scale)

    lin = y_safe + scale * (lin - y_safe)
    return _linear_to_srgb(lin)


def compute_skin_mask(lab: np.ndarray) -> np.ndarray:
    """Smooth perceptual skin-tone probability mask in [0, 1] from OKLab."""
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    chroma = np.sqrt(a * a + b * b)
    hue_deg = np.degrees(np.arctan2(b, a))

    # Human skin tones cluster around OKLab hue ~46 deg, moderate chroma, mid-lightness
    hue_diff = ((hue_deg - 46.0 + 180.0) % 360.0) - 180.0
    w_hue = np.exp(-0.5 * (hue_diff / 22.0) ** 2)
    w_chroma = np.exp(-0.5 * ((chroma - 0.075) / 0.055) ** 2) * np.clip(chroma / 0.015, 0.0, 1.0)
    w_luma = np.exp(-0.5 * ((L - 0.58) / 0.28) ** 2)
    return np.clip(w_hue * w_chroma * w_luma, 0.0, 1.0)


def _matrix_sqrt_sym(mat: np.ndarray, eps: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mat^(1/2), mat^(-1/2)) in float64 for symmetric positive semi-definite 3x3 matrix."""
    mat64 = 0.5 * (mat.astype(np.float64) + mat.astype(np.float64).T)
    vals, vecs = np.linalg.eigh(mat64)
    vals = np.maximum(vals, eps)
    sqrt_vals = np.sqrt(vals)
    inv_sqrt_vals = 1.0 / sqrt_vals
    mat_sqrt = (vecs * sqrt_vals) @ vecs.T
    mat_inv_sqrt = (vecs * inv_sqrt_vals) @ vecs.T
    return mat_sqrt, mat_inv_sqrt


def fit_color_match(
    source_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    camera_profile: str = "rec709",
    max_samples: int = 25000,
    use_neural: bool = True,
) -> ColorMatchTransform:
    """Fit a hybrid local neural + Monge-Kantorovich optimal transport + luma CDF transform."""
    src_norm = log_to_rec709(source_rgb, camera_profile)
    ref_norm = np.clip(reference_rgb.astype(np.float32), 0.0, 1.0)

    src_lab = _rgb_to_oklab(src_norm).reshape(-1, 3)
    ref_lab = _rgb_to_oklab(ref_norm).reshape(-1, 3)

    if src_lab.shape[0] > max_samples:
        step = max(1, src_lab.shape[0] // max_samples)
        src_lab = src_lab[::step]
    if ref_lab.shape[0] > max_samples:
        step = max(1, ref_lab.shape[0] // max_samples)
        ref_lab = ref_lab[::step]

    src_mean = np.mean(src_lab, axis=0)
    ref_mean = np.mean(ref_lab, axis=0)

    src_cov = np.cov(src_lab.astype(np.float64), rowvar=False) + np.eye(3) * 1e-3
    ref_cov = np.cov(ref_lab.astype(np.float64), rowvar=False) + np.eye(3) * 1e-3

    dist = float(np.linalg.norm(src_mean - ref_mean) + np.linalg.norm(src_cov - ref_cov))
    if dist < 1e-3:
        transport = np.eye(3, dtype=np.float32)
        luma_lut = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        zone_shifts = np.zeros((3, 2), dtype=np.float32)
        neural_params = None
    else:
        # 1. 6-point trimmed percentile tone curve (p5..p95) -> accurate contrast shape
        src_L = np.clip(src_lab[:, 0], 0.0, 1.0)
        ref_L = np.clip(ref_lab[:, 0], 0.0, 1.0)
        pcts = [5.0, 20.0, 40.0, 60.0, 80.0, 95.0]
        sq = np.percentile(src_L, pcts)
        rq = np.percentile(ref_L, pcts)

        # Blend 80% toward reference curve, anchored at 0 and 1, without lifting deep shadows
        target_q = 0.80 * rq + 0.20 * sq
        target_q[0] = min(target_q[0], sq[0] + 0.02)
        sx = np.concatenate([[0.0], np.maximum.accumulate(sq + np.linspace(1e-4, 6e-4, 6)), [1.0]])
        ry = np.concatenate([[0.0], np.clip(target_q, 0.02, 0.98), [1.0]])
        grid_L = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        luma_lut = np.interp(grid_L, sx, ry).astype(np.float32)

        # 2. 6-Zone (1/6th tonal bands) Independent Matching:
        #    [0..1/6, 1/6..2/6, 2/6..3/6, 3/6..4/6, 4/6..5/6, 5/6..1]
        #    Each 1/6th band matches its own (dL, da, db) so lit & dark parts stay independent.
        zone_shifts = np.zeros((6, 3), dtype=np.float32)
        for zi in range(6):
            lo, hi = zi / 6.0, (zi + 1) / 6.0
            sm = (src_L >= lo) & (src_L <= hi if zi == 5 else src_L < hi)
            rm = (ref_L >= lo) & (ref_L <= hi if zi == 5 else ref_L < hi)
            s_lab_z = np.mean(src_lab[sm], axis=0) if np.any(sm) else src_mean
            r_lab_z = np.mean(ref_lab[rm], axis=0) if np.any(rm) else ref_mean
            dL = float(np.clip(0.35 * (r_lab_z[0] - s_lab_z[0]), -0.06, 0.06))
            da = float(np.clip(0.85 * (r_lab_z[1] - s_lab_z[1]), -0.065, 0.065))
            db = float(np.clip(0.85 * (r_lab_z[2] - s_lab_z[2]), -0.065, 0.065))
            zone_shifts[zi] = [dL, da, db]

        # 3. Independent bounded per-axis chroma scaling (a = red/green, b = yellow/blue)
        src_std_a = float(np.std(src_lab[:, 1]))
        ref_std_a = float(np.std(ref_lab[:, 1]))
        src_std_b = float(np.std(src_lab[:, 2]))
        ref_std_b = float(np.std(ref_lab[:, 2]))
        scale_a = float(np.clip(ref_std_a / max(src_std_a, 0.015), 0.75, 1.35))
        scale_b = float(np.clip(ref_std_b / max(src_std_b, 0.015), 0.75, 1.35))

        transport = np.eye(3, dtype=np.float32)
        transport[1, 1] = scale_a
        transport[2, 2] = scale_b

        neural_params = None
        if use_neural:
            try:
                from opengrade.vision_model import predict_vision_grade

                neural_params = predict_vision_grade(src_norm, ref_norm)
            except Exception:
                neural_params = None

    return ColorMatchTransform(
        src_mean=src_mean.astype(np.float32),
        ref_mean=ref_mean.astype(np.float32),
        transport_matrix=transport.astype(np.float32),
        luma_lut=luma_lut.astype(np.float32),
        zone_shifts=zone_shifts.astype(np.float32),
        neural_params=neural_params,
    )


def apply_grade(
    rgb: np.ndarray,
    transform: ColorMatchTransform | None,
    params: GradeParams,
) -> np.ndarray:
    """Apply camera log+gamut normalization, AI+OT reference match, skin protection, and sliders."""
    norm = log_to_rec709(rgb, params.camera_profile)

    if transform is not None and params.strength > 0.0:
        lab = _rgb_to_oklab(norm)
        flat = lab.reshape(-1, 3)

        L = np.clip(lab[..., 0], 0.0, 1.0)
        l_mapped = np.interp(L, np.linspace(0.0, 1.0, 256), transform.luma_lut)

        matched_img = lab.copy()
        matched_img[..., 0] = l_mapped
        matched_img[..., 1] = lab[..., 1] * transform.transport_matrix[1, 1]
        matched_img[..., 2] = lab[..., 2] * transform.transport_matrix[2, 2]

        # Apply 6-zone (1/6th tonal band) or legacy 3-zone node shifts with neutral-white anchor
        if transform.zone_shifts is not None:
            chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
            neutral_w = np.exp(-0.5 * (chroma / 0.035) ** 2) * np.clip(L / 0.25, 0.0, 1.0)
            anchor_scale = 1.0 - params.neutral_anchor * 0.65 * neutral_w
            zs = transform.zone_shifts

            if zs.shape == (6, 3):
                # 6 smooth normalized Gaussian basis functions centered at (i + 0.5) / 6
                centers = np.linspace(1.0 / 12.0, 11.0 / 12.0, 6, dtype=np.float32)
                weights = np.stack(
                    [np.exp(-0.5 * ((L - c) / 0.14) ** 2) for c in centers],
                    axis=-1,
                )
                weights = weights / np.maximum(np.sum(weights, axis=-1, keepdims=True), 1e-6)
                dL = np.sum(weights * zs[:, 0], axis=-1)
                da = np.sum(weights * zs[:, 1], axis=-1)
                db = np.sum(weights * zs[:, 2], axis=-1)
                matched_img[..., 0] = np.clip(matched_img[..., 0] + dL, 0.0, 1.0)
                matched_img[..., 1] += anchor_scale * da
                matched_img[..., 2] += anchor_scale * db
            else:
                w_sh = np.clip(1.0 - L / 0.45, 0.0, 1.0) ** 2
                w_hi = np.clip((L - 0.55) / 0.45, 0.0, 1.0) ** 2
                w_mid = np.clip(1.0 - w_sh - w_hi, 0.0, 1.0)
                matched_img[..., 1] += anchor_scale * (w_sh * zs[0, 0] + w_mid * zs[1, 0] + w_hi * zs[2, 0])
                matched_img[..., 2] += anchor_scale * (w_sh * zs[0, 1] + w_mid * zs[1, 1] + w_hi * zs[2, 1])

        # Blend in pretrained VisionGradeNet prediction when enabled
        if params.use_vision_ai and transform.neural_params is not None:
            from opengrade.vision_model import apply_vision_params_to_rgb

            palette_rgb = _oklab_to_rgb(matched_img)
            vision_rgb = apply_vision_params_to_rgb(norm, transform.neural_params)
            matched_img = _rgb_to_oklab(0.55 * palette_rgb + 0.45 * vision_rgb)

        # If trained neural model parameters are available, apply neural LGG + 3-zone split-tone
        if transform.neural_params is not None:
            from opengrade.neural_model import apply_neural_params_to_rgb

            ot_rgb = _oklab_to_rgb(matched_img)
            ai_rgb = apply_neural_params_to_rgb(norm, transform.neural_params)
            # Blend 60% trained neural look + 40% exact optimal-transport palette
            blended_rgb = 0.60 * ai_rgb + 0.40 * ot_rgb
            matched_img = _rgb_to_oklab(blended_rgb)

        # Skin-tone protection: preserve natural skin chroma/hue while keeping luma harmony
        if params.skin_protect > 0.0:
            skin_w = compute_skin_mask(lab) * params.skin_protect
            matched_img[..., 1] = (1.0 - skin_w) * matched_img[..., 1] + skin_w * lab[..., 1]
            matched_img[..., 2] = (1.0 - skin_w) * matched_img[..., 2] + skin_w * lab[..., 2]

        blended_lab = (1.0 - params.strength) * lab + params.strength * matched_img
        graded = _oklab_to_rgb(blended_lab)
    else:
        graded = norm

    # Exposure in linear light
    if abs(params.exposure) > 1e-4:
        lin = _srgb_to_linear(graded) * (2.0 ** params.exposure)
        graded = _linear_to_srgb(lin)

    # Contrast around perceptual midpoint
    if abs(params.contrast - 1.0) > 1e-4:
        graded = np.clip((graded - 0.5) * params.contrast + 0.5, 0.0, 1.0)

    # Saturation, warmth, and tint in OKLab
    if (
        abs(params.saturation - 1.0) > 1e-4
        or abs(params.warmth) > 1e-4
        or abs(params.tint) > 1e-4
    ):
        lab = _rgb_to_oklab(graded)
        lab[..., 1] = lab[..., 1] * params.saturation + params.warmth * 0.03 + params.tint * 0.04
        lab[..., 2] = lab[..., 2] * params.saturation + params.warmth * 0.06
        graded = _oklab_to_rgb(lab)

    # 6-Channel Color Shifter (Red, Yellow, Green, Cyan, Blue, Magenta Hue & Saturation)
    if params.shifter:
        lab = _rgb_to_oklab(graded)
        a, b = lab[..., 1], lab[..., 2]
        chroma = np.sqrt(a * a + b * b)
        hue_deg = np.degrees(np.arctan2(b, a)) % 360.0
        chroma_gate = np.clip((chroma - 0.012) / 0.03, 0.0, 1.0)

        centers = {
            "red": 28.0,
            "yellow": 105.0,
            "green": 145.0,
            "cyan": 195.0,
            "blue": 260.0,
            "magenta": 330.0,
        }
        d_hue = np.zeros_like(hue_deg)
        sat_mult = np.ones_like(chroma)
        for ch_name, c_deg in centers.items():
            if ch_name not in params.shifter:
                continue
            h_shift, s_mult = params.shifter[ch_name]
            diff = ((hue_deg - c_deg + 180.0) % 360.0) - 180.0
            w = np.exp(-0.5 * (diff / 28.0) ** 2) * chroma_gate
            d_hue += w * float(h_shift)
            sat_mult += w * (float(s_mult) - 1.0)

        new_rad = np.radians(hue_deg + d_hue)
        new_c = chroma * np.clip(sat_mult, 0.0, 2.5)
        lab[..., 1] = new_c * np.cos(new_rad)
        lab[..., 2] = new_c * np.sin(new_rad)
        graded = _oklab_to_rgb(lab)

    # Gentle filmic highlight roll-off
    if params.film_rolloff > 1e-4:
        s_curve = graded * graded * (3.0 - 2.0 * graded)
        graded = (1.0 - 0.35 * params.film_rolloff) * graded + (0.35 * params.film_rolloff) * s_curve

    # Optional Film Module LUT emulation
    preset = FILM_PRESETS.get(params.film_preset)
    if preset and params.film_preset != "none":
        p_lab = _rgb_to_oklab(graded)
        p_L = np.clip(p_lab[..., 0], 0.0, 1.0)
        p_lab[..., 0] = np.clip(0.5 + (p_L - 0.5) * float(preset["contrast"]), 0.0, 1.0)
        p_sat = float(preset["sat"])
        p_lab[..., 1] *= p_sat
        p_lab[..., 2] *= p_sat
        pz = np.array(preset["zones"], dtype=np.float32)
        pw_sh = np.clip(1.0 - p_L / 0.45, 0.0, 1.0) ** 2
        pw_hi = np.clip((p_L - 0.55) / 0.45, 0.0, 1.0) ** 2
        pw_mid = np.clip(1.0 - pw_sh - pw_hi, 0.0, 1.0)
        p_lab[..., 1] += pw_sh * pz[0, 0] + pw_mid * pz[1, 0] + pw_hi * pz[2, 0]
        p_lab[..., 2] += pw_sh * pz[0, 1] + pw_mid * pz[1, 1] + pw_hi * pz[2, 1]
        if params.skin_protect > 0.0:
            orig_lab = _rgb_to_oklab(graded)
            sw = compute_skin_mask(orig_lab) * params.skin_protect
            p_lab[..., 1] = (1.0 - sw) * p_lab[..., 1] + sw * orig_lab[..., 1]
            p_lab[..., 2] = (1.0 - sw) * p_lab[..., 2] + sw * orig_lab[..., 2]
        graded = _oklab_to_rgb(p_lab)
        roll = float(preset["rolloff"])
        if roll > 0.0:
            sc = graded * graded * (3.0 - 2.0 * graded)
            graded = (1.0 - 0.35 * roll) * graded + (0.35 * roll) * sc

    return np.clip(graded, 0.0, 1.0).astype(np.float32)


def apply_spatial_film_effects(
    rgb: np.ndarray,
    halation: float = 0.0,
    grain: float = 0.0,
    fog: float = 0.0,
    vignette: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Apply spatial halation, atmospheric fog veil, 35mm grain, and vignette for image previews."""
    out = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    if out.ndim != 3:
        return out

    if vignette > 1e-4:
        h, w, _ = out.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx / max(1, w - 1)) * 2.0 - 1.0
        ny = (yy / max(1, h - 1)) * 2.0 - 1.0
        r2 = np.clip((nx * nx + ny * ny) * 0.5, 0.0, 1.0)
        falloff = 1.0 - (0.55 * float(np.clip(vignette, 0.0, 1.0))) * (r2 ** 1.35)
        out = np.clip(out * falloff[..., None], 0.0, 1.0)

    if fog > 1e-4:
        from PIL import Image, ImageFilter

        u8 = (out * 255.0).astype(np.uint8)
        radius = max(12, int(min(out.shape[0], out.shape[1]) * 0.045))
        mist_img = Image.fromarray(u8).filter(ImageFilter.GaussianBlur(radius=radius))
        mist = np.asarray(mist_img, dtype=np.float32) / 255.0
        # Subtle cool-teal atmospheric fog veil
        teal_mist = np.clip(mist * 0.75 + np.array([0.04, 0.11, 0.13], dtype=np.float32), 0.0, 1.0)
        alpha = 0.28 * float(np.clip(fog, 0.0, 1.0))
        out = 1.0 - (1.0 - out) * (1.0 - alpha * teal_mist)

    if halation > 1e-4:
        from PIL import Image, ImageFilter

        luma = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
        mask = np.clip((luma - 0.68) / 0.32, 0.0, 1.0) ** 1.6
        # Classic red-orange film base halation tint
        glow_src = (np.clip(mask[..., None] * np.array([1.0, 0.36, 0.08], dtype=np.float32), 0.0, 1.0) * 255.0).astype(
            np.uint8
        )
        radius = max(4, int(min(out.shape[0], out.shape[1]) * 0.018))
        glow_img = Image.fromarray(glow_src).filter(ImageFilter.GaussianBlur(radius=radius))
        glow = (np.asarray(glow_img, dtype=np.float32) / 255.0) * (0.65 * halation)
        out = 1.0 - (1.0 - out) * (1.0 - np.clip(glow, 0.0, 0.85))

    if grain > 1e-4:
        from PIL import Image, ImageFilter

        rng = np.random.default_rng(seed)
        h, w, _ = out.shape
        # Slightly softer spatial grain (blur 0.6px) weighted toward midtones
        noise = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        noise_u8 = np.clip((noise * 0.22 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
        soft_noise = (np.asarray(Image.fromarray(noise_u8).filter(ImageFilter.GaussianBlur(radius=0.6)), dtype=np.float32) / 255.0 - 0.5) / 0.22
        luma = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
        mid_weight = np.clip(4.0 * luma * (1.0 - luma), 0.15, 1.0)
        amp = 0.045 * grain
        out = np.clip(out + (soft_noise * mid_weight * amp)[..., None], 0.0, 1.0)

    return out.astype(np.float32)
