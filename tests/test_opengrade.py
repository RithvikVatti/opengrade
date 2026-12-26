"""Tests for OpenGrade color engine, .cube LUT generator, and FastAPI endpoints."""

from __future__ import annotations

import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from opengrade.color_engine import (
    CAMERA_PROFILES,
    FILM_PRESETS,
    GradeParams,
    apply_grade,
    apply_spatial_film_effects,
    compute_skin_mask,
    fit_color_match,
    log_to_rec709,
    _rgb_to_oklab,
)
from opengrade.lut import generate_cube_lut_text, generate_dctl_text
from opengrade.neural_model import FEATURE_DIM, extract_color_features
from opengrade.server import app


def _make_png_bytes(rgb: np.ndarray) -> bytes:
    arr = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_log_profiles_produce_valid_range():
    ramp = np.linspace(0.0, 1.0, 64, dtype=np.float32)[:, None].repeat(3, axis=1)
    for profile in CAMERA_PROFILES:
        out = log_to_rec709(ramp, profile)
        assert out.shape == ramp.shape
        assert np.all(np.isfinite(out))
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0


def test_color_match_shifts_mean_toward_reference():
    rng = np.random.default_rng(42)
    src = np.clip(0.3 + 0.1 * rng.normal(size=(64, 64, 3)), 0.0, 1.0).astype(np.float32)
    # Warm golden reference
    ref = np.clip(
        np.stack(
            [
                np.full((64, 64), 0.75),
                np.full((64, 64), 0.55),
                np.full((64, 64), 0.30),
            ],
            axis=-1,
        )
        + 0.05 * rng.normal(size=(64, 64, 3)),
        0.0,
        1.0,
    ).astype(np.float32)

    tf = fit_color_match(src, ref, camera_profile="rec709")
    graded = apply_grade(src, tf, GradeParams(strength=1.0, film_rolloff=0.0))

    assert graded.shape == src.shape
    # Red channel should increase relative to blue channel to match warm reference
    assert float(graded[..., 0].mean()) > float(graded[..., 2].mean())


def test_cube_lut_format_and_line_count():
    size = 17
    text = generate_cube_lut_text(None, GradeParams(film_rolloff=0.0), size=size, title="TestLook")
    lines = text.splitlines()
    assert lines[0] == 'TITLE "TestLook"'
    assert lines[1] == f"LUT_3D_SIZE {size}"
    data_lines = [ln for ln in lines[5:] if ln.strip()]
    assert len(data_lines) == size ** 3


def test_api_health_preview_and_export():
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert "rec709" in health.json()["profiles"]

    src_bytes = _make_png_bytes(np.full((32, 32, 3), 0.4, dtype=np.float32))
    ref_bytes = _make_png_bytes(np.full((32, 32, 3), 0.7, dtype=np.float32))

    preview = client.post(
        "/api/preview",
        files={"source": ("src.png", src_bytes, "image/png"), "reference": ("ref.png", ref_bytes, "image/png")},
        data={"camera_profile": "rec709", "strength": "0.85"},
    )
    assert preview.status_code == 200
    body = preview.json()
    assert body["before"].startswith("data:image/jpeg;base64,")
    assert body["after"].startswith("data:image/jpeg;base64,")

    lut = client.post(
        "/api/export-lut",
        files={"source": ("src.png", src_bytes, "image/png"), "reference": ("ref.png", ref_bytes, "image/png")},
        data={"lut_size": "17", "title": "UnitTest"},
    )
    assert lut.status_code == 200
    assert "LUT_3D_SIZE 17" in lut.text


def test_skin_protection_preserves_skin_tone_under_cool_reference():
    skin_patch = np.tile(np.array([0.74, 0.54, 0.44], dtype=np.float32), (32, 32, 1))
    cool_ref = np.tile(np.array([0.20, 0.45, 0.75], dtype=np.float32), (32, 32, 1))

    mask = compute_skin_mask(_rgb_to_oklab(skin_patch))
    assert float(mask.mean()) > 0.4

    tf = fit_color_match(skin_patch, cool_ref, camera_profile="rec709", use_neural=False)
    unprotected = apply_grade(skin_patch, tf, GradeParams(strength=1.0, skin_protect=0.0, film_rolloff=0.0))
    protected = apply_grade(skin_patch, tf, GradeParams(strength=1.0, skin_protect=1.0, film_rolloff=0.0))

    # Protected skin keeps higher red-minus-blue warmth than unprotected
    assert float(protected[..., 0].mean() - protected[..., 2].mean()) > float(
        unprotected[..., 0].mean() - unprotected[..., 2].mean()
    )


def test_feature_extractor_shape():
    img = np.linspace(0.0, 1.0, 64 * 64 * 3, dtype=np.float32).reshape(64, 64, 3)
    feat = extract_color_features(img)
    assert feat.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(feat))


def test_dctl_export_and_spatial_film_effects():
    dctl = generate_dctl_text(None, GradeParams(film_preset="kodak_2383", grain=0.3), size=9, title="KodakTest")
    assert "DEFINE_UI_PARAMS" in dctl
    assert "LUT_TABLE[729]" in dctl
    assert "__DEVICE__ float3 transform" in dctl

    img = np.full((32, 32, 3), 0.5, dtype=np.float32)
    img[10:20, 10:20] = 0.95  # bright highlight for halation
    fx = apply_spatial_film_effects(img, halation=0.8, grain=0.4, fog=0.3, seed=1)
    assert fx.shape == img.shape
    assert float(fx[8, 15, 0]) > float(img[8, 15, 0])  # red halation bloom around highlight

    client = TestClient(app)
    res = client.post("/api/export-dctl", data={"film_preset": "kodak_2383", "title": "DCTLTest"})
    assert res.status_code == 200
    assert "DEFINE_UI_PARAMS" in res.text
    assert "kodak_2383" in FILM_PRESETS


def test_vibe_mode_preview_and_lut_export():
    client = TestClient(app)
    health = client.get("/api/health").json()
    assert "obscura" in health["vibes"]
    assert "vintage_film" in health["vibes"]
    assert "fuji_classic_chrome" in health["vibes"]

    # Dark input footage should NOT be crushed to pitch black by Obscura
    dark_bytes = _make_png_bytes(np.full((48, 48, 3), 0.18, dtype=np.float32))
    prev = client.post(
        "/api/preview",
        files={"source": ("clip.png", dark_bytes, "image/png")},
        data={"vibe": "obscura", "camera_profile": "rec709"},
    )
    assert prev.status_code == 200
    assert prev.json()["after"].startswith("data:image/jpeg;base64,")

    lut = client.post(
        "/api/export-lut",
        files={"source": ("clip.png", dark_bytes, "image/png")},
        data={"vibe": "vintage_film", "lut_size": "17", "title": "VintageLook"},
    )
    assert lut.status_code == 200
    assert "LUT_3D_SIZE 17" in lut.text


def test_cloud_vibe_providers_mocked(monkeypatch):
    import json
    from opengrade import cloud_vibe

    sample_json = json.dumps(
        {
            "contrast": 1.15,
            "luma_shift": -0.02,
            "saturation": 1.05,
            "shadow_a": -0.01,
            "shadow_b": -0.02,
            "mid_a": 0.01,
            "mid_b": 0.02,
            "high_a": 0.01,
            "high_b": 0.02,
            "rationale": "Mocked filmic note",
        }
    )

    def fake_post(url, payload, headers, timeout=25):
        if "generativelanguage" in url:
            return {"candidates": [{"content": {"parts": [{"text": sample_json}]}}]}
        if "anthropic" in url:
            return {"content": [{"text": sample_json}]}
        return {"choices": [{"message": {"content": sample_json}}]}

    monkeypatch.setattr(cloud_vibe, "_post_json", fake_post)
    img = np.full((32, 32, 3), 0.5, dtype=np.float32)

    for prov in ("gemini", "claude", "grok"):
        tf, note = cloud_vibe.fit_cloud_vibe_grade(img, "editorial", prov, "test-key")
        assert note == "Mocked filmic note"
        assert tf.zone_shifts is not None
        assert tf.luma_lut.shape == (256,)

    client = TestClient(app)
    bad = client.post(
        "/api/preview",
        files={"source": ("clip.png", _make_png_bytes(img), "image/png")},
        data={"vibe": "editorial", "ai_provider": "gemini", "api_key": ""},
    )
    assert bad.status_code == 400


def test_six_zone_one_sixth_independence():
    from opengrade.color_engine import ColorMatchTransform

    # Create a split dark (0.15) + bright (0.85) scene
    scene = np.zeros((32, 32, 3), dtype=np.float32)
    scene[:, :16] = 0.15
    scene[:, 16:] = 0.85

    # Lift only Zone 1-2 (darks), keep Zone 5-6 (lit) untouched
    zones = np.zeros((6, 3), dtype=np.float32)
    zones[0] = [0.08, 0.0, 0.0]
    zones[1] = [0.06, 0.0, 0.0]

    tf = ColorMatchTransform(
        src_mean=np.array([0.5, 0.0, 0.0], dtype=np.float32),
        ref_mean=np.array([0.5, 0.0, 0.0], dtype=np.float32),
        transport_matrix=np.eye(3, dtype=np.float32),
        luma_lut=np.linspace(0.0, 1.0, 256, dtype=np.float32),
        zone_shifts=zones,
    )
    out = apply_grade(scene, tf, GradeParams(strength=1.0, film_rolloff=0.0))
    # Dark side lifted noticeably, lit side barely moved
    assert float(out[:, :16].mean() - 0.15) > 0.03
    assert abs(float(out[:, 16:].mean() - 0.85)) < 0.01


def test_color_shifter_and_vignette():
    # Pure red patch should desaturate when red channel sat=0.0, while blue patch stays untouched
    patch = np.zeros((32, 32, 3), dtype=np.float32)
    patch[:, :16] = [0.85, 0.15, 0.15]  # Red
    patch[:, 16:] = [0.15, 0.25, 0.85]  # Blue

    out = apply_grade(patch, None, GradeParams(shifter={"red": (0.0, 0.0)}))
    assert float(out[:, :16, 0].mean() - out[:, :16, 1].mean()) < 0.25  # Red desaturated
    assert float(out[:, 16:, 2].mean() - out[:, 16:, 0].mean()) > 0.55  # Blue untouched

    # Vignette darkens corners more than center
    flat = np.full((32, 32, 3), 0.7, dtype=np.float32)
    vig = apply_spatial_film_effects(flat, vignette=0.8)
    assert float(vig[0, 0].mean()) < float(vig[16, 16].mean()) - 0.15


def test_capcut_lut_importer(tmp_path):
    import json
    from opengrade.capcut_bridge import import_lut_to_capcut
    from opengrade.lut import write_cube_lut

    cube = write_cube_lut(tmp_path / "source.cube", None, GradeParams(), size=9, title="CapCutTest")
    ok, msg = import_lut_to_capcut(
        cube,
        title="OpenGrade_Obscura",
        preview_rgb=np.full((32, 32, 3), 0.4, dtype=np.float32),
        lut_dir=tmp_path,
    )
    assert ok
    assert "Imported 'OpenGrade_Obscura.cube'" in msg
    assert (tmp_path / "OpenGrade_Obscura" / "OpenGrade_Obscura.cube").exists()
    assert (tmp_path / "OpenGrade_Obscura" / "OpenGrade_Obscura.jpeg").exists()
    cfg = json.loads((tmp_path / "LutImportCfg.json").read_text(encoding="utf-8"))
    assert len(cfg) == 1
    assert cfg[0]["title"] == "OpenGrade_Obscura.cube"


def test_windows_platform_paths_and_video_fallback(monkeypatch):
    from opengrade.capcut_bridge import get_capcut_lut_dir
    from opengrade.resolve_bridge import get_resolve_paths
    from opengrade import server

    monkeypatch.delenv("RESOLVE_SCRIPT_API", raising=False)
    monkeypatch.delenv("RESOLVE_SCRIPT_LIB", raising=False)
    api_dir, lib_path, lut_dir = get_resolve_paths("win32")
    assert "ProgramData" in str(api_dir) or "PROGRAMDATA" in str(api_dir) or "Blackmagic Design" in str(api_dir)
    assert str(lib_path).endswith("fusionscript.dll")
    assert "Blackmagic Design" in str(lut_dir)

    cc_dir = get_capcut_lut_dir("win32")
    assert "CapCut" in str(cc_dir)
    assert str(cc_dir).endswith("Lut")

    monkeypatch.setattr(server.sys, "platform", "win32")
    assert server._has_native_video_helper() is False
    client = TestClient(app)
    res = client.post("/api/video/load", files={"file": ("clip.mp4", b"fake", "video/mp4")})
    assert res.status_code == 501
