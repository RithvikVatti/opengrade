"""Command-line interface for OpenGrade."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import uvicorn
from PIL import Image

from opengrade.color_engine import CAMERA_PROFILES, GradeParams, fit_color_match
from opengrade.lut import write_cube_lut
from opengrade.resolve_bridge import apply_cube_to_current_clip, get_status


def _load_rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.float32) / 255.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opengrade", description="Local reference color matcher & .cube LUT tool.")
    sub = parser.add_subparsers(dest="command", required=True)

    ui_cmd = sub.add_parser("ui", help="Launch the local OpenGrade web UI.")
    ui_cmd.add_argument("--host", default="127.0.0.1")
    ui_cmd.add_argument("--port", type=int, default=8765)

    match_cmd = sub.add_parser("match", help="Match a source frame to a reference still and export a .cube LUT.")
    match_cmd.add_argument("--source", required=True, type=Path, help="Path to source frame image.")
    match_cmd.add_argument("--ref", type=Path, help="Path to reference still image.")
    match_cmd.add_argument("--profile", default="rec709", choices=list(CAMERA_PROFILES.keys()))
    match_cmd.add_argument("--strength", type=float, default=0.85)
    match_cmd.add_argument("--skin-protect", type=float, default=0.65)
    match_cmd.add_argument("--exposure", type=float, default=0.0)
    match_cmd.add_argument("--contrast", type=float, default=1.0)
    match_cmd.add_argument("--saturation", type=float, default=1.0)
    match_cmd.add_argument("--size", type=int, default=33, help="3D LUT grid size (default: 33).")
    match_cmd.add_argument("--out", required=True, type=Path, help="Output .cube file path.")
    match_cmd.add_argument("--apply-resolve", action="store_true", help="Also apply LUT to active Resolve Studio clip.")

    train_cmd = sub.add_parser("train", help="Train the local ColorMatchNet AI model.")
    train_cmd.add_argument("--pairs", type=int, default=8000)
    train_cmd.add_argument("--epochs", type=int, default=25)

    sub.add_parser("resolve-status", help="Check DaVinci Resolve Studio scripting connection.")

    args = parser.parse_args(argv)

    if args.command == "ui":
        uvicorn.run("opengrade.server:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "resolve-status":
        status = get_status()
        print(f"Connected: {status.connected} | {status.message}")
        if status.connected:
            print(f"Project: {status.project} | Timeline: {status.timeline} | Clip: {status.clip}")
        return 0 if status.connected else 1

    if args.command == "train":
        from opengrade.train import train_model

        train_model(num_pairs=args.pairs, epochs=args.epochs)
        return 0

    if args.command == "match":
        src_rgb = _load_rgb(args.source)
        transform = None
        if args.ref is not None:
            ref_rgb = _load_rgb(args.ref)
            transform = fit_color_match(src_rgb, ref_rgb, camera_profile=args.profile)

        params = GradeParams(
            camera_profile=args.profile,
            strength=args.strength,
            skin_protect=args.skin_protect,
            exposure=args.exposure,
            contrast=args.contrast,
            saturation=args.saturation,
        )
        out_path = write_cube_lut(args.out, transform, params, size=args.size, title=args.out.stem)
        print(f"Wrote {out_path}")

        if args.apply_resolve:
            ok, msg = apply_cube_to_current_clip(out_path)
            print(msg)
            return 0 if ok else 1
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
