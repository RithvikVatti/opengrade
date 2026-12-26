"""FastAPI local server and REST API for OpenGrade."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image

from opengrade import __version__
from opengrade.color_engine import (
    CAMERA_PROFILES,
    FILM_PRESETS,
    GradeParams,
    apply_grade,
    apply_spatial_film_effects,
    fit_color_match,
)
from opengrade.capcut_bridge import import_lut_to_capcut, is_capcut_available
from opengrade.cloud_vibe import CLOUD_PROVIDERS, fit_cloud_vibe_grade
from opengrade.lut import generate_cube_lut_text, generate_dctl_text, write_cube_lut
from opengrade.resolve_bridge import apply_cube_to_current_clip, apply_multinode_grade, get_status
from opengrade.vibe_model import VIBE_PROFILES, fit_vibe_grade

STATIC_DIR = Path(__file__).parent / "static"
VIDEO_HELPER = Path(__file__).parent / "bin" / "video_helper"
_VIDEO_SESSIONS: Dict[str, Path] = {}


def _has_native_video_helper() -> bool:
    return sys.platform == "darwin" and VIDEO_HELPER.exists()

app = FastAPI(title="OpenGrade", version=__version__)


def _decode_image(data: bytes, max_dim: int = 1280) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def _encode_preview_b64(rgb: np.ndarray) -> str:
    arr = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_params(
    camera_profile: str,
    film_preset: str,
    strength: float,
    skin_protect: float,
    neutral_anchor: float,
    exposure: float,
    contrast: float,
    saturation: float,
    warmth: float,
    tint: float,
    film_rolloff: float,
    halation: float,
    grain: float,
    fog: float,
    vignette: float,
    shifter_json: str,
    use_vision_ai: bool,
) -> GradeParams:
    if camera_profile not in CAMERA_PROFILES:
        raise HTTPException(status_code=400, detail=f"Unknown camera profile: {camera_profile}")
    if film_preset not in FILM_PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown film preset: {film_preset}")

    shifter = None
    if shifter_json and shifter_json.strip() not in ("", "{}"):
        try:
            raw_s = json.loads(shifter_json)
            shifter = {
                str(k): (float(v[0]), float(v[1]))
                for k, v in raw_s.items()
                if isinstance(v, (list, tuple)) and len(v) == 2
            }
        except Exception:
            shifter = None

    return GradeParams(
        camera_profile=camera_profile,
        film_preset=film_preset,
        strength=float(np.clip(strength, 0.0, 1.0)),
        skin_protect=float(np.clip(skin_protect, 0.0, 1.0)),
        neutral_anchor=float(np.clip(neutral_anchor, 0.0, 1.0)),
        exposure=float(np.clip(exposure, -3.0, 3.0)),
        contrast=float(np.clip(contrast, 0.3, 2.0)),
        saturation=float(np.clip(saturation, 0.0, 2.0)),
        warmth=float(np.clip(warmth, -1.0, 1.0)),
        tint=float(np.clip(tint, -1.0, 1.0)),
        film_rolloff=float(np.clip(film_rolloff, 0.0, 1.0)),
        halation=float(np.clip(halation, 0.0, 1.0)),
        grain=float(np.clip(grain, 0.0, 1.0)),
        fog=float(np.clip(fog, 0.0, 1.0)),
        vignette=float(np.clip(vignette, 0.0, 1.0)),
        shifter=shifter,
        use_vision_ai=bool(use_vision_ai),
    )


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    from opengrade.neural_model import DEFAULT_WEIGHTS_PATH
    from opengrade.vision_model import VISION_WEIGHTS_PATH

    return {
        "version": __version__,
        "profiles": CAMERA_PROFILES,
        "film_presets": {k: str(v["label"]) for k, v in FILM_PRESETS.items()},
        "vibes": {k: {"label": str(v["label"]), "desc": str(v["desc"])} for k, v in VIBE_PROFILES.items()},
        "ai_providers": CLOUD_PROVIDERS,
        "ai_model_ready": DEFAULT_WEIGHTS_PATH.exists(),
        "vision_model_ready": VISION_WEIGHTS_PATH.exists(),
        "capcut_available": is_capcut_available(),
        "resolve": asdict(get_status()),
    }


def _resolve_transform(
    src_rgb: Optional[np.ndarray],
    ref_rgb: Optional[np.ndarray],
    vibe: str,
    params: GradeParams,
    ai_provider: str = "local",
    api_key: str = "",
):
    if vibe and vibe != "none":
        if vibe not in VIBE_PROFILES:
            raise HTTPException(status_code=400, detail=f"Unknown vibe: {vibe}")
        params.neutral_anchor = min(params.neutral_anchor, 0.25)
        base = src_rgb if src_rgb is not None else np.full((32, 32, 3), 0.48, dtype=np.float32)
        if ai_provider in ("gemini", "claude", "grok"):
            try:
                tf, note = fit_cloud_vibe_grade(
                    base, vibe, provider=ai_provider, api_key=api_key, camera_profile=params.camera_profile
                )
                return tf, note
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return fit_vibe_grade(base, vibe, camera_profile=params.camera_profile), f"Local AI • {vibe}"
    if src_rgb is not None and ref_rgb is not None:
        return fit_color_match(src_rgb, ref_rgb, camera_profile=params.camera_profile, use_neural=params.use_vision_ai), "Reference Match"
    return None, "Ready"


@app.post("/api/preview")
async def preview_grade(
    source: UploadFile = File(...),
    reference: Optional[UploadFile] = File(None),
    vibe: str = Form("none"),
    ai_provider: str = Form("local"),
    api_key: str = Form(""),
    camera_profile: str = Form("rec709"),
    film_preset: str = Form("none"),
    strength: float = Form(0.85),
    skin_protect: float = Form(0.65),
    neutral_anchor: float = Form(0.65),
    exposure: float = Form(0.0),
    contrast: float = Form(1.0),
    saturation: float = Form(1.0),
    warmth: float = Form(0.0),
    tint: float = Form(0.0),
    film_rolloff: float = Form(0.0),
    halation: float = Form(0.0),
    grain: float = Form(0.0),
    fog: float = Form(0.0),
    vignette: float = Form(0.0),
    shifter: str = Form("{}"),
    use_vision_ai: bool = Form(False),
) -> dict:
    params = _build_params(
        camera_profile,
        film_preset,
        strength,
        skin_protect,
        neutral_anchor,
        exposure,
        contrast,
        saturation,
        warmth,
        tint,
        film_rolloff,
        halation,
        grain,
        fog,
        vignette,
        shifter,
        use_vision_ai,
    )
    src_rgb = _decode_image(await source.read(), max_dim=1280)
    ref_rgb = _decode_image(await reference.read(), max_dim=960) if reference is not None else None
    transform, ai_note = _resolve_transform(src_rgb, ref_rgb, vibe, params, ai_provider=ai_provider, api_key=api_key)

    eff_fog = max(params.fog, float(VIBE_PROFILES.get(vibe, {}).get("fog", 0.0))) if vibe != "none" else params.fog
    graded_rgb = apply_grade(src_rgb, transform, params)
    graded_rgb = apply_spatial_film_effects(
        graded_rgb, halation=params.halation, grain=params.grain, fog=eff_fog, vignette=params.vignette
    )
    return {
        "before": _encode_preview_b64(src_rgb),
        "after": _encode_preview_b64(graded_rgb),
        "ai_note": ai_note,
    }


@app.post("/api/export-lut")
async def export_lut(
    source: Optional[UploadFile] = File(None),
    reference: Optional[UploadFile] = File(None),
    vibe: str = Form("none"),
    ai_provider: str = Form("local"),
    api_key: str = Form(""),
    camera_profile: str = Form("rec709"),
    film_preset: str = Form("none"),
    strength: float = Form(0.85),
    skin_protect: float = Form(0.65),
    neutral_anchor: float = Form(0.65),
    exposure: float = Form(0.0),
    contrast: float = Form(1.0),
    saturation: float = Form(1.0),
    warmth: float = Form(0.0),
    tint: float = Form(0.0),
    film_rolloff: float = Form(0.0),
    halation: float = Form(0.0),
    grain: float = Form(0.0),
    shifter: str = Form("{}"),
    use_vision_ai: bool = Form(False),
    lut_size: int = Form(33),
    title: str = Form("OpenGrade Look"),
) -> Response:
    params = _build_params(
        camera_profile,
        film_preset,
        strength,
        skin_protect,
        neutral_anchor,
        exposure,
        contrast,
        saturation,
        warmth,
        tint,
        film_rolloff,
        halation,
        grain,
        0.0,
        0.0,
        shifter,
        use_vision_ai,
    )
    src_rgb = _decode_image(await source.read(), max_dim=720) if source is not None else None
    ref_rgb = _decode_image(await reference.read(), max_dim=720) if reference is not None else None
    transform, _ = _resolve_transform(src_rgb, ref_rgb, vibe, params, ai_provider=ai_provider, api_key=api_key)

    cube_text = generate_cube_lut_text(transform, params, size=lut_size, title=title)
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in title).strip("_") or "opengrade_look"
    return Response(
        content=cube_text,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.cube"'},
    )


@app.post("/api/export-dctl")
async def export_dctl(
    source: Optional[UploadFile] = File(None),
    reference: Optional[UploadFile] = File(None),
    vibe: str = Form("none"),
    ai_provider: str = Form("local"),
    api_key: str = Form(""),
    camera_profile: str = Form("rec709"),
    film_preset: str = Form("none"),
    strength: float = Form(0.85),
    skin_protect: float = Form(0.65),
    neutral_anchor: float = Form(0.65),
    exposure: float = Form(0.0),
    contrast: float = Form(1.0),
    saturation: float = Form(1.0),
    warmth: float = Form(0.0),
    tint: float = Form(0.0),
    film_rolloff: float = Form(0.0),
    halation: float = Form(0.0),
    grain: float = Form(0.0),
    shifter: str = Form("{}"),
    use_vision_ai: bool = Form(False),
    title: str = Form("OpenGrade Look"),
) -> Response:
    params = _build_params(
        camera_profile,
        film_preset,
        strength,
        skin_protect,
        neutral_anchor,
        exposure,
        contrast,
        saturation,
        warmth,
        tint,
        film_rolloff,
        halation,
        grain,
        0.0,
        0.0,
        shifter,
        use_vision_ai,
    )
    src_rgb = _decode_image(await source.read(), max_dim=720) if source is not None else None
    ref_rgb = _decode_image(await reference.read(), max_dim=720) if reference is not None else None
    transform, _ = _resolve_transform(src_rgb, ref_rgb, vibe, params, ai_provider=ai_provider, api_key=api_key)

    dctl_text = generate_dctl_text(transform, params, size=17, title=title)
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in title).strip("_") or "opengrade_look"
    return Response(
        content=dctl_text,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.dctl"'},
    )


@app.post("/api/resolve/apply")
async def resolve_apply(
    source: Optional[UploadFile] = File(None),
    reference: Optional[UploadFile] = File(None),
    vibe: str = Form("none"),
    ai_provider: str = Form("local"),
    api_key: str = Form(""),
    camera_profile: str = Form("rec709"),
    film_preset: str = Form("none"),
    strength: float = Form(0.85),
    skin_protect: float = Form(0.65),
    neutral_anchor: float = Form(0.65),
    exposure: float = Form(0.0),
    contrast: float = Form(1.0),
    saturation: float = Form(1.0),
    warmth: float = Form(0.0),
    tint: float = Form(0.0),
    film_rolloff: float = Form(0.0),
    halation: float = Form(0.0),
    grain: float = Form(0.0),
    shifter: str = Form("{}"),
    use_vision_ai: bool = Form(False),
    node_index: int = Form(1),
    title: str = Form("OpenGrade Look"),
) -> dict:
    params = _build_params(
        camera_profile,
        film_preset,
        strength,
        skin_protect,
        neutral_anchor,
        exposure,
        contrast,
        saturation,
        warmth,
        tint,
        film_rolloff,
        halation,
        grain,
        0.0,
        0.0,
        shifter,
        use_vision_ai,
    )
    src_rgb = _decode_image(await source.read(), max_dim=720) if source is not None else None
    ref_rgb = _decode_image(await reference.read(), max_dim=720) if reference is not None else None
    transform, _ = _resolve_transform(src_rgb, ref_rgb, vibe, params, ai_provider=ai_provider, api_key=api_key)

    with tempfile.TemporaryDirectory() as tmpdir:
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in title).strip("_") or "opengrade_look"
        cst_path = write_cube_lut(
            Path(tmpdir) / f"{safe_name}_CST.cube",
            None,
            GradeParams(camera_profile=params.camera_profile, strength=0.0),
            size=33,
            title=f"{title}_CST",
        )
        look_path = write_cube_lut(
            Path(tmpdir) / f"{safe_name}.cube",
            transform,
            GradeParams(
                camera_profile="rec709",
                strength=params.strength,
                skin_protect=params.skin_protect,
                neutral_anchor=params.neutral_anchor,
            ),
            size=33,
            title=title,
        )
        ok, message = apply_multinode_grade(
            cst_path,
            look_path,
            exposure=params.exposure,
            contrast=params.contrast,
            saturation=params.saturation,
            warmth=params.warmth,
            tint=params.tint,
            look_label=f"03 {vibe if vibe != 'none' else 'CopyCat'}",
            zone_shifts=transform.zone_shifts if transform is not None else None,
        )

    return {"ok": ok, "message": message}


@app.post("/api/capcut/apply")
async def capcut_apply(
    source: Optional[UploadFile] = File(None),
    reference: Optional[UploadFile] = File(None),
    vibe: str = Form("none"),
    ai_provider: str = Form("local"),
    api_key: str = Form(""),
    camera_profile: str = Form("rec709"),
    film_preset: str = Form("none"),
    strength: float = Form(0.85),
    skin_protect: float = Form(0.65),
    neutral_anchor: float = Form(0.65),
    exposure: float = Form(0.0),
    contrast: float = Form(1.0),
    saturation: float = Form(1.0),
    warmth: float = Form(0.0),
    tint: float = Form(0.0),
    film_rolloff: float = Form(0.0),
    halation: float = Form(0.0),
    grain: float = Form(0.0),
    shifter: str = Form("{}"),
    use_vision_ai: bool = Form(False),
    title: str = Form("OpenGrade_Look"),
) -> dict:
    params = _build_params(
        camera_profile,
        film_preset,
        strength,
        skin_protect,
        neutral_anchor,
        exposure,
        contrast,
        saturation,
        warmth,
        tint,
        film_rolloff,
        halation,
        grain,
        0.0,
        0.0,
        shifter,
        use_vision_ai,
    )
    src_rgb = _decode_image(await source.read(), max_dim=720) if source is not None else None
    ref_rgb = _decode_image(await reference.read(), max_dim=720) if reference is not None else None
    transform, _ = _resolve_transform(src_rgb, ref_rgb, vibe, params, ai_provider=ai_provider, api_key=api_key)

    preview_rgb = apply_grade(src_rgb, transform, params) if src_rgb is not None else None
    with tempfile.TemporaryDirectory() as tmpdir:
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in title).strip("_") or "opengrade_look"
        cube_path = write_cube_lut(Path(tmpdir) / f"{safe_name}.cube", transform, params, size=33, title=title)
        ok, message = import_lut_to_capcut(cube_path, title=title, preview_rgb=preview_rgb)

    return {"ok": ok, "message": message}


@app.post("/api/video/load")
async def video_load(file: UploadFile = File(...)) -> dict:
    """Store uploaded video in a temp session and extract native AVFoundation filmstrip."""
    if not _has_native_video_helper():
        raise HTTPException(status_code=501, detail="Native AVFoundation video_helper is macOS-only.")

    vid_id = uuid.uuid4().hex[:12]
    sess_dir = Path(tempfile.mkdtemp(prefix=f"opengrade_vid_{vid_id}_"))
    ext = Path(file.filename or "clip.mov").suffix or ".mov"
    vid_path = sess_dir / f"source{ext}"
    vid_path.write_bytes(await file.read())
    _VIDEO_SESSIONS[vid_id] = vid_path

    strip_dir = sess_dir / "strip"
    strip_dir.mkdir(exist_ok=True)
    proc = subprocess.run(
        [str(VIDEO_HELPER), "strip", str(vid_path), str(strip_dir), "8", "200"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise HTTPException(status_code=400, detail=f"Could not decode video: {proc.stderr.strip()}")

    meta = json.loads(proc.stdout.strip())
    thumbs = []
    for i in range(int(meta["count"])):
        tp = strip_dir / f"thumb_{i}.jpg"
        if tp.exists():
            thumbs.append("data:image/jpeg;base64," + base64.b64encode(tp.read_bytes()).decode("ascii"))

    return {"video_id": vid_id, "duration": float(meta["duration"]), "thumbs": thumbs}


@app.get("/api/video/{video_id}/frame")
def video_frame(video_id: str, t: float = 0.05) -> Response:
    """Extract a 1080p PNG frame at timestamp t from a loaded video session."""
    vid_path = _VIDEO_SESSIONS.get(video_id)
    if not vid_path or not vid_path.exists():
        raise HTTPException(status_code=404, detail="Video session not found.")

    out_png = vid_path.parent / "current_frame.png"
    proc = subprocess.run(
        [str(VIDEO_HELPER), "frame", str(vid_path), f"{max(0.0, t):.3f}", str(out_png), "1920"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not out_png.exists():
        raise HTTPException(status_code=400, detail=f"Frame extraction failed: {proc.stderr.strip()}")

    return Response(content=out_png.read_bytes(), media_type="image/png")


@app.post("/api/video/{video_id}/export")
async def video_export(
    video_id: str,
    reference: Optional[UploadFile] = File(None),
    vibe: str = Form("none"),
    ai_provider: str = Form("local"),
    api_key: str = Form(""),
    camera_profile: str = Form("rec709"),
    film_preset: str = Form("none"),
    strength: float = Form(0.85),
    skin_protect: float = Form(0.65),
    neutral_anchor: float = Form(0.65),
    exposure: float = Form(0.0),
    contrast: float = Form(1.0),
    saturation: float = Form(1.0),
    warmth: float = Form(0.0),
    tint: float = Form(0.0),
    film_rolloff: float = Form(0.0),
    halation: float = Form(0.0),
    grain: float = Form(0.0),
    fog: float = Form(0.0),
    shifter: str = Form("{}"),
    use_vision_ai: bool = Form(False),
    title: str = Form("OpenGrade_Video"),
) -> FileResponse:
    """Render the full graded video with GPU CIColorCube + optional fog via AVFoundation."""
    vid_path = _VIDEO_SESSIONS.get(video_id)
    if not vid_path or not vid_path.exists():
        raise HTTPException(status_code=404, detail="Video session not found. Please load a video first.")
    if not _has_native_video_helper():
        raise HTTPException(status_code=501, detail="Native GPU .mp4 render is macOS-only (use .cube LUT export on Windows).")

    params = _build_params(
        camera_profile,
        film_preset,
        strength,
        skin_protect,
        neutral_anchor,
        exposure,
        contrast,
        saturation,
        warmth,
        tint,
        film_rolloff,
        halation,
        grain,
        fog,
        0.0,
        shifter,
        use_vision_ai,
    )

    # Extract representative frame 0.05s to personalize the LUT
    sample_png = vid_path.parent / "export_sample.png"
    subprocess.run(
        [str(VIDEO_HELPER), "frame", str(vid_path), "0.05", str(sample_png), "720"],
        capture_output=True,
        check=False,
    )
    src_rgb = _decode_image(sample_png.read_bytes(), max_dim=720) if sample_png.exists() else None
    ref_rgb = _decode_image(await reference.read(), max_dim=720) if reference is not None else None
    transform, _ = _resolve_transform(src_rgb, ref_rgb, vibe, params, ai_provider=ai_provider, api_key=api_key)

    cube_path = write_cube_lut(vid_path.parent / "export_look.cube", transform, params, size=33, title=title)
    eff_fog = max(params.fog, float(VIBE_PROFILES.get(vibe, {}).get("fog", 0.0))) if vibe != "none" else params.fog

    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in title).strip("_") or "opengrade_video"
    out_mp4 = vid_path.parent / f"{safe_name}.mp4"
    proc = subprocess.run(
        [
            str(VIDEO_HELPER),
            "render",
            str(vid_path),
            str(cube_path),
            str(out_mp4),
            f"{eff_fog:.3f}",
            f"{params.grain:.3f}",
            f"{params.halation:.3f}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not out_mp4.exists():
        raise HTTPException(status_code=500, detail=f"Video render failed: {proc.stderr.strip()}")

    return FileResponse(path=out_mp4, media_type="video/mp4", filename=f"{safe_name}.mp4")
