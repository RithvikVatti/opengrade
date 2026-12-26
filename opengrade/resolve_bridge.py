"""Optional DaVinci Resolve Studio scripting bridge (graceful fallback when unavailable)."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


MAC_SCRIPT_API = Path(
    "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
)
MAC_SCRIPT_LIB = Path(
    "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so"
)
MAC_LUT_DIR = Path(
    "/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT/OpenGrade"
)


@dataclass
class ResolveStatus:
    connected: bool
    message: str
    project: Optional[str] = None
    timeline: Optional[str] = None
    clip: Optional[str] = None


def get_resolve_paths(platform: Optional[str] = None) -> tuple[Path, Path, Path]:
    """Return (script_api_dir, script_lib_path, lut_dir) for macOS, Windows, or Linux."""
    plat = platform or sys.platform
    if plat == "win32":
        prog_data = Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))
        prog_files = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        return (
            Path(os.environ.get("RESOLVE_SCRIPT_API", str(prog_data / "Blackmagic Design/DaVinci Resolve/Support/Developer/Scripting"))),
            Path(os.environ.get("RESOLVE_SCRIPT_LIB", str(prog_files / "Blackmagic Design/DaVinci Resolve/fusionscript.dll"))),
            prog_data / "Blackmagic Design/DaVinci Resolve/Support/LUT/OpenGrade",
        )
    if plat == "darwin":
        return (
            Path(os.environ.get("RESOLVE_SCRIPT_API", str(MAC_SCRIPT_API))),
            Path(os.environ.get("RESOLVE_SCRIPT_LIB", str(MAC_SCRIPT_LIB))),
            MAC_LUT_DIR,
        )
    return (
        Path(os.environ.get("RESOLVE_SCRIPT_API", "/opt/resolve/Developer/Scripting")),
        Path(os.environ.get("RESOLVE_SCRIPT_LIB", "/opt/resolve/libs/Fusion/fusionscript.so")),
        Path.home() / ".local/share/DaVinciResolve/LUT/OpenGrade",
    )


def _ensure_resolve_env() -> bool:
    """Populate Resolve scripting environment variables if standard paths exist."""
    api_dir, lib_path, _ = get_resolve_paths()
    modules_dir = api_dir / "Modules"

    if not modules_dir.exists() or not lib_path.exists():
        return False

    os.environ.setdefault("RESOLVE_SCRIPT_API", str(api_dir))
    os.environ.setdefault("RESOLVE_SCRIPT_LIB", str(lib_path))
    if str(modules_dir) not in sys.path:
        sys.path.append(str(modules_dir))
    return True


def _get_resolve_app():
    if not _ensure_resolve_env():
        return None, "DaVinci Resolve Studio scripting modules not found on this machine."
    try:
        import DaVinciResolveScript as dvr  # type: ignore

        resolve = dvr.scriptapp("Resolve")
        if resolve is None:
            return (
                None,
                "DaVinci Resolve is not running or External Scripting (Local) is disabled "
                "(requires Resolve Studio).",
            )
        return resolve, "Connected to DaVinci Resolve Studio."
    except Exception as exc:
        return None, f"Could not connect to DaVinci Resolve: {exc}"


def get_status() -> ResolveStatus:
    """Inspect connection status to a running DaVinci Resolve Studio instance."""
    resolve, msg = _get_resolve_app()
    if resolve is None:
        return ResolveStatus(connected=False, message=msg)

    try:
        pm = resolve.GetProjectManager()
        project = pm.GetCurrentProject() if pm else None
        timeline = project.GetCurrentTimeline() if project else None
        clip = timeline.GetCurrentVideoItem() if timeline else None
        return ResolveStatus(
            connected=True,
            message="Connected to DaVinci Resolve Studio.",
            project=project.GetName() if project else None,
            timeline=timeline.GetName() if timeline else None,
            clip=clip.GetName() if clip else None,
        )
    except Exception as exc:
        return ResolveStatus(connected=False, message=f"Resolve API error: {exc}")


def apply_cube_to_current_clip(cube_path: str | Path, node_index: int = 1) -> tuple[bool, str]:
    """Copy a .cube LUT into Resolve's LUT folder and apply it to the active timeline clip."""
    src = Path(cube_path)
    if not src.exists():
        return False, f"LUT file not found: {src}"

    resolve, msg = _get_resolve_app()
    if resolve is None:
        return False, msg

    try:
        pm = resolve.GetProjectManager()
        project = pm.GetCurrentProject()
        if not project:
            return False, "No active project open in DaVinci Resolve."

        timeline = project.GetCurrentTimeline()
        if not timeline:
            return False, "No active timeline open in DaVinci Resolve."

        clip = timeline.GetCurrentVideoItem()
        if not clip:
            return False, "No clip selected under the playhead."

        _, _, lut_dir = get_resolve_paths()
        lut_dir.mkdir(parents=True, exist_ok=True)
        dest = lut_dir / src.name
        shutil.copy2(src, dest)
        project.RefreshLUTList()

        ok = clip.SetLUT(node_index, str(dest))
        if not ok:
            return False, f"Resolve rejected SetLUT on node {node_index} for {dest.name}."
        return True, f"Applied {dest.name} to '{clip.GetName()}' (node {node_index})."
    except Exception as exc:
        return False, f"Failed to apply LUT in Resolve: {exc}"


def apply_multinode_grade(
    cst_cube_path: str | Path,
    look_cube_path: str | Path,
    exposure: float = 0.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
    warmth: float = 0.0,
    tint: float = 0.0,
    look_label: str = "03 Film Look",
    zone_shifts=None,
) -> tuple[bool, str]:
    """Build a 6-zone (1/6th-per-node) PowerGrade on the active Resolve Studio clip."""
    resolve, msg = _get_resolve_app()
    if resolve is None:
        return False, msg

    try:
        pm = resolve.GetProjectManager()
        project = pm.GetCurrentProject()
        if not project:
            return False, "No active project open in DaVinci Resolve."
        timeline = project.GetCurrentTimeline()
        if not timeline:
            return False, "No active timeline open in DaVinci Resolve."
        clip = timeline.GetCurrentVideoItem()
        if not clip:
            return False, "No clip selected under the playhead."

        _, _, lut_dir = get_resolve_paths()
        lut_dir.mkdir(parents=True, exist_ok=True)
        cst_dest = lut_dir / Path(cst_cube_path).name
        look_dest = lut_dir / Path(look_cube_path).name
        shutil.copy2(cst_cube_path, cst_dest)
        shutil.copy2(look_cube_path, look_dest)
        project.RefreshLUTList()

        graph = clip.GetNodeGraph()
        num_nodes = graph.GetNumNodes() if graph else 1

        # Compute CDL Slope / Offset / Power from primary balance sliders
        exp_mult = 2.0 ** exposure
        r_slope = exp_mult * (1.0 + 0.08 * warmth + 0.06 * tint)
        g_slope = exp_mult * (1.0 - 0.05 * tint)
        b_slope = exp_mult * (1.0 - 0.08 * warmth + 0.06 * tint)
        power = 1.0 / max(0.4, contrast)
        offset = 0.5 * (1.0 - contrast) * 0.15

        cdl = {
            "Slope": f"{r_slope:.4f} {g_slope:.4f} {b_slope:.4f}",
            "Offset": f"{offset:.4f} {offset:.4f} {offset:.4f}",
            "Power": f"{power:.4f} {power:.4f} {power:.4f}",
            "Saturation": f"{saturation:.4f}",
        }

        if graph and num_nodes >= 8 and zone_shifts is not None and len(zone_shifts) == 6:
            zone_names = [
                "02 Z1 Blacks (1/6)",
                "03 Z2 Shadows (2/6)",
                "04 Z3 Low-Mids (3/6)",
                "05 Z4 High-Mids (4/6)",
                "06 Z5 Highlights (5/6)",
                "07 Z6 Speculars (6/6)",
            ]
            graph.SetLUT(1, str(cst_dest))
            graph.SetNodeLabel(1, "01 CST / Log")
            for zi, (z_name, z_vec) in enumerate(zip(zone_names, zone_shifts), start=2):
                dL, da, db = float(z_vec[0]), float(z_vec[1]), float(z_vec[2])
                z_r = 1.0 + 0.6 * da + 0.4 * db
                z_g = 1.0 - 0.5 * da
                z_b = 1.0 - 0.8 * db
                z_off = dL * 0.25
                graph.SetCDL(
                    {
                        "NodeIndex": str(zi),
                        "Slope": f"{z_r:.4f} {z_g:.4f} {z_b:.4f}",
                        "Offset": f"{z_off:.4f} {z_off:.4f} {z_off:.4f}",
                        "Power": "1.0000 1.0000 1.0000",
                        "Saturation": "1.0000",
                    }
                )
                graph.SetNodeLabel(zi, z_name)
            graph.SetLUT(8, str(look_dest))
            graph.SetNodeLabel(8, look_label)
            return True, f"Built 8-node 6-zone PowerGrade on '{clip.GetName()}' (CST → 6× 1/6th Zones → {look_label})."

        if graph and num_nodes >= 3:
            graph.SetLUT(1, str(cst_dest))
            graph.SetNodeLabel(1, "01 CST / Log")
            graph.SetCDL({"NodeIndex": "2", **cdl})
            graph.SetNodeLabel(2, "02 Balance (CDL)")
            graph.SetLUT(3, str(look_dest))
            graph.SetNodeLabel(3, look_label)
            return True, f"Built 3-node PowerGrade on '{clip.GetName()}' (add 8 nodes for full 6-zone separation)."

        # Single-node fallback if user hasn't added serial nodes yet
        clip.SetLUT(1, str(look_dest))
        if graph:
            graph.SetCDL({"NodeIndex": "1", **cdl})
            graph.SetNodeLabel(1, look_label)
        return True, f"Applied {look_label} + CDL to '{clip.GetName()}' (add 3 serial nodes ⌥S for separated CST/CDL/Look)."
    except Exception as exc:
        return False, f"Failed to build multi-node grade: {exc}"
