"""Optional BYOK (Bring Your Own Key) cloud vision vibe engine for Gemini, Claude, and Grok."""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.error
import urllib.request
from typing import Dict, Tuple

import numpy as np
from PIL import Image

from opengrade.color_engine import ColorMatchTransform, _rgb_to_oklab, log_to_rec709

CLOUD_PROVIDERS: Dict[str, str] = {
    "local": "Local AI (MobileNetV3 + OKLab)",
    "gemini": "Google Gemini (API Key)",
    "claude": "Anthropic Claude (API Key)",
    "grok": "xAI Grok (API Key)",
}

_SYSTEM_PROMPT = (
    "You are a senior film colorist. Analyze the provided normalized Rec.709 video frame and "
    "design a personalized color grade for the requested vibe. Return ONLY valid JSON with these exact numeric keys:\n"
    '{"contrast": 1.12, "luma_shift": -0.02, "saturation": 1.05, '
    '"shadow_a": -0.01, "shadow_b": -0.02, "mid_a": 0.01, "mid_b": 0.02, '
    '"high_a": 0.01, "high_b": 0.02, "rationale": "short note"}\n'
    "Bounds: contrast in [0.85, 1.35], luma_shift in [-0.12, 0.12], saturation in [0.55, 1.35], "
    "all OKLab (a,b) zone shifts in [-0.055, 0.055]."
)


def _encode_jpeg_b64(rgb: np.ndarray, max_dim: int = 512) -> str:
    arr = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    img = Image.fromarray(arr)
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("Model response did not contain valid JSON.")
    return json.loads(match.group(0))


def _post_json(url: str, payload: dict, headers: dict, timeout: int = 25) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"API error {exc.code}: {body[:200]}") from exc


def _call_gemini(b64_jpeg: str, vibe: str, api_key: str) -> dict:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": f"{_SYSTEM_PROMPT}\nTarget Vibe: {vibe}"},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_jpeg}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
    }
    data = _post_json(url, payload, headers={})
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return _extract_json(text)


def _call_claude(b64_jpeg: str, vibe: str, api_key: str) -> dict:
    url = "https://api.anthropic.com/v1/messages"
    payload = {
        "model": "claude-3-5-haiku-latest",
        "max_tokens": 300,
        "temperature": 0.2,
        "system": _SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": b64_jpeg},
                    },
                    {"type": "text", "text": f"Target Vibe: {vibe}"},
                ],
            }
        ],
    }
    data = _post_json(
        url,
        payload,
        headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
    )
    text = data["content"][0]["text"]
    return _extract_json(text)


def _call_grok(b64_jpeg: str, vibe: str, api_key: str) -> dict:
    url = "https://api.x.ai/v1/chat/completions"
    payload = {
        "model": "grok-2-vision-1212",
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_jpeg}"}},
                    {"type": "text", "text": f"Target Vibe: {vibe}"},
                ],
            },
        ],
    }
    data = _post_json(url, payload, headers={"Authorization": f"Bearer {api_key}"})
    text = data["choices"][0]["message"]["content"]
    return _extract_json(text)


def fit_cloud_vibe_grade(
    source_rgb: np.ndarray,
    vibe: str,
    provider: str,
    api_key: str,
    camera_profile: str = "rec709",
) -> Tuple[ColorMatchTransform, str]:
    """Generate a personalized ColorMatchTransform using Gemini, Claude, or Grok."""
    if not api_key or not api_key.strip():
        raise ValueError(f"An API key is required for {provider}.")

    src_norm = log_to_rec709(source_rgb, camera_profile)
    src_mean = np.mean(_rgb_to_oklab(src_norm).reshape(-1, 3), axis=0)
    b64_jpeg = _encode_jpeg_b64(src_norm)

    key = api_key.strip()
    if provider == "gemini":
        spec = _call_gemini(b64_jpeg, vibe, key)
    elif provider == "claude":
        spec = _call_claude(b64_jpeg, vibe, key)
    elif provider == "grok":
        spec = _call_grok(b64_jpeg, vibe, key)
    else:
        raise ValueError(f"Unsupported cloud provider: {provider}")

    contrast = float(np.clip(float(spec.get("contrast", 1.1)), 0.85, 1.35))
    luma_shift = float(np.clip(float(spec.get("luma_shift", 0.0)), -0.12, 0.12))
    sat = float(np.clip(float(spec.get("saturation", 1.0)), 0.55, 1.35))

    grid_L = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    luma_lut = np.clip(
        0.5 + (grid_L - 0.5) * contrast + luma_shift * (4.0 * grid_L * (1.0 - grid_L)),
        0.0,
        1.0,
    ).astype(np.float32)

    transport = np.eye(3, dtype=np.float32)
    transport[1, 1] = sat
    transport[2, 2] = sat

    zone_shifts = np.clip(
        np.array(
            [
                [float(spec.get("shadow_a", 0.0)), float(spec.get("shadow_b", 0.0))],
                [float(spec.get("mid_a", 0.0)), float(spec.get("mid_b", 0.0))],
                [float(spec.get("high_a", 0.0)), float(spec.get("high_b", 0.0))],
            ],
            dtype=np.float32,
        ),
        -0.055,
        0.055,
    )

    note = str(spec.get("rationale", f"{provider} {vibe} grade"))
    tf = ColorMatchTransform(
        src_mean=src_mean.astype(np.float32),
        ref_mean=src_mean.astype(np.float32),
        transport_matrix=transport,
        luma_lut=luma_lut,
        zone_shifts=zone_shifts,
        neural_params=None,
    )
    return tf, note
