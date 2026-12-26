"""Native DaVinci Resolve UIManager Extension for OpenGrade (no browser/webapp)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Point to the OpenGrade project root (auto-detected or via OPENGRADE_ROOT)
OPENGRADE_ROOT = Path(os.environ.get("OPENGRADE_ROOT", str(Path(__file__).resolve().parents[2])))
if str(OPENGRADE_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENGRADE_ROOT))

import numpy as np
from PIL import Image

from opengrade.color_engine import CAMERA_PROFILES, GradeParams, fit_color_match
from opengrade.lut import write_cube_lut
from opengrade.resolve_bridge import apply_multinode_grade
from opengrade.vibe_model import VIBE_PROFILES, fit_vibe_grade


def launch_resolve_panel() -> None:
    """Launch OpenGrade natively inside DaVinci Resolve via Fusion UIManager."""
    if "bmd" in globals():
        fusion = bmd.scriptapp("Fusion")  # type: ignore[name-defined]
        resolve = bmd.scriptapp("Resolve")  # type: ignore[name-defined]
    else:
        import DaVinciResolveScript as dvr  # type: ignore

        resolve = dvr.scriptapp("Resolve")
        fusion = resolve.Fusion() if resolve else None

    if fusion is None:
        raise RuntimeError("Could not connect to DaVinci Resolve / Fusion UIManager.")

    ui = fusion.UIManager
    disp = bmd.UIDispatcher(ui)  # type: ignore[name-defined]

    win = disp.AddWindow(
        {
            "ID": "OpenGradeWin",
            "WindowTitle": "OpenGrade — Native Resolve Colorist",
            "Geometry": [120, 120, 400, 520],
        },
        [
            ui.VGroup(
                {"Spacing": 8},
                [
                    ui.Label({"Text": "OPENGRADE — POWERGRADE & FILM SIM", "Weight": 0}),
                    ui.HGroup(
                        {"Weight": 0},
                        [
                            ui.Label({"Text": "Camera Profile:", "Weight": 0.4}),
                            ui.ComboBox({"ID": "ProfileCombo", "Weight": 0.6}),
                        ],
                    ),
                    ui.HGroup(
                        {"Weight": 0},
                        [
                            ui.Label({"Text": "Film Simulation:", "Weight": 0.4}),
                            ui.ComboBox({"ID": "VibeCombo", "Weight": 0.6}),
                        ],
                    ),
                    ui.HGroup(
                        {"Weight": 0},
                        [
                            ui.Label({"Text": "Reference Still:", "Weight": 0.35}),
                            ui.LineEdit({"ID": "RefPath", "PlaceholderText": "Optional still path...", "Weight": 0.45}),
                            ui.Button({"ID": "BrowseRef", "Text": "Browse", "Weight": 0.2}),
                        ],
                    ),
                    ui.HGroup(
                        {"Weight": 0},
                        [
                            ui.Label({"Text": "Intensity (%):", "Weight": 0.4}),
                            ui.SpinBox({"ID": "StrengthSpin", "Minimum": 0, "Maximum": 100, "Value": 85, "Weight": 0.6}),
                        ],
                    ),
                    ui.HGroup(
                        {"Weight": 0},
                        [
                            ui.Label({"Text": "Skin Protect (%):", "Weight": 0.4}),
                            ui.SpinBox({"ID": "SkinSpin", "Minimum": 0, "Maximum": 100, "Value": 65, "Weight": 0.6}),
                        ],
                    ),
                    ui.HGroup(
                        {"Weight": 0},
                        [
                            ui.Label({"Text": "Exposure (EV x10):", "Weight": 0.4}),
                            ui.SpinBox({"ID": "ExpSpin", "Minimum": -20, "Maximum": 20, "Value": 0, "Weight": 0.6}),
                        ],
                    ),
                    ui.HGroup(
                        {"Weight": 0},
                        [
                            ui.Label({"Text": "Contrast (%):", "Weight": 0.4}),
                            ui.SpinBox({"ID": "ContrastSpin", "Minimum": 50, "Maximum": 150, "Value": 100, "Weight": 0.6}),
                        ],
                    ),
                    ui.HGroup(
                        {"Weight": 0},
                        [
                            ui.Label({"Text": "Saturation (%):", "Weight": 0.4}),
                            ui.SpinBox({"ID": "SatSpin", "Minimum": 0, "Maximum": 200, "Value": 100, "Weight": 0.6}),
                        ],
                    ),
                    ui.Button({"ID": "ApplyBtn", "Text": "Build Multi-Node PowerGrade on Clip", "Weight": 0}),
                    ui.Label({"ID": "StatusLbl", "Text": "Ready — Tip: Add 3 serial nodes (⌥S) for CST → CDL → Look.", "Weight": 0}),
                ],
            )
        ],
    )

    itm = win.GetItems()
    profile_keys = list(CAMERA_PROFILES.keys())
    vibe_keys = list(VIBE_PROFILES.keys())

    for k in profile_keys:
        itm["ProfileCombo"].AddItem(CAMERA_PROFILES[k])
    for k in vibe_keys:
        itm["VibeCombo"].AddItem(str(VIBE_PROFILES[k]["label"]))

    def on_close(ev):
        disp.ExitLoop()

    def on_browse_ref(ev):
        path = fusion.RequestFile("", "", {"FReqS_Title": "Select Reference Still"})
        if path:
            itm["RefPath"].Text = str(path)

    def on_apply(ev):
        itm["StatusLbl"].Text = "Analyzing clip & building PowerGrade..."
        prof_key = profile_keys[itm["ProfileCombo"].CurrentIndex]
        vibe_key = vibe_keys[itm["VibeCombo"].CurrentIndex]
        strength = itm["StrengthSpin"].Value / 100.0
        skin = itm["SkinSpin"].Value / 100.0
        exp = itm["ExpSpin"].Value / 10.0
        cont = itm["ContrastSpin"].Value / 100.0
        sat = itm["SatSpin"].Value / 100.0

        # Grab current frame from Resolve gallery/still if possible, else neutral patch
        src_rgb = np.full((32, 32, 3), 0.48, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            try:
                proj = resolve.GetProjectManager().GetCurrentProject()
                tl = proj.GetCurrentTimeline() if proj else None
                if tl:
                    still = tl.GrabStill()
                    gallery = proj.GetGallery()
                    album = gallery.GetCurrentStillAlbum() if gallery else None
                    if still and album:
                        album.ExportStills([still], str(tmp), "resolve_frame", "png")
                        pngs = list(tmp.glob("*.png"))
                        if pngs:
                            src_rgb = np.asarray(Image.open(pngs[0]).convert("RGB"), dtype=np.float32) / 255.0
            except Exception:
                pass

            ref_path = itm["RefPath"].Text.strip()
            if ref_path and Path(ref_path).exists():
                ref_rgb = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.float32) / 255.0
                tf = fit_color_match(src_rgb, ref_rgb, camera_profile=prof_key)
                look_label = "03 CopyCat Look"
            else:
                tf = fit_vibe_grade(src_rgb, vibe_key, camera_profile=prof_key)
                look_label = f"03 {VIBE_PROFILES[vibe_key]['label']}"

            cst_cube = write_cube_lut(
                tmp / f"OpenGrade_CST_{prof_key}.cube",
                None,
                GradeParams(camera_profile=prof_key, strength=0.0),
                size=33,
                title=f"CST_{prof_key}",
            )
            look_cube = write_cube_lut(
                tmp / f"OpenGrade_{vibe_key}.cube",
                tf,
                GradeParams(camera_profile="rec709", strength=strength, skin_protect=skin),
                size=33,
                title=f"OpenGrade_{vibe_key}",
            )
            ok, msg = apply_multinode_grade(
                cst_cube,
                look_cube,
                exposure=exp,
                contrast=cont,
                saturation=sat,
                look_label=look_label,
                zone_shifts=tf.zone_shifts,
            )
            itm["StatusLbl"].Text = msg

    win.On.OpenGradeWin.Close = on_close
    win.On.BrowseRef.Clicked = on_browse_ref
    win.On.ApplyBtn.Clicked = on_apply

    win.Show()
    disp.RunLoop()
    win.Hide()


if __name__ == "__main__":
    launch_resolve_panel()
