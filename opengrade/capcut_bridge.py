"""Direct CapCut Desktop LUT importer for macOS."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image


def get_capcut_lut_dir(platform: Optional[str] = None) -> Path:
    """Return CapCut Desktop's LUT folder for macOS or Windows."""
    plat = platform or sys.platform
    if plat == "win32":
        local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local")))
        return local_app / "CapCut" / "User Data" / "Resources" / "Lut"
    return Path.home() / "Movies" / "CapCut" / "User Data" / "Resources" / "Lut"


CAPCUT_LUT_DIR = get_capcut_lut_dir()
CAPCUT_CONTAINER_LUT_PREFIX = (
    Path.home()
    / "Library"
    / "Containers"
    / "com.lemon.lvoverseas"
    / "Data"
    / "Movies"
    / "CapCut"
    / "User Data"
    / "Resources"
    / "Lut"
)


def is_capcut_available() -> bool:
    lut_dir = get_capcut_lut_dir()
    if lut_dir.exists():
        return True
    if sys.platform == "darwin":
        return Path("/Applications/CapCut.app").exists()
    if sys.platform == "win32":
        local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local")))
        return (local_app / "CapCut").exists()
    return False


def _find_template_configs(lut_root: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """Locate existing config.json and algorithmConfig.json inside CapCut's Lut folder."""
    if not lut_root.exists():
        return None, None
    for sub in lut_root.iterdir():
        if sub.is_dir():
            cfg = sub / "config.json"
            alg = sub / "algorithmConfig.json"
            if cfg.exists() and alg.exists():
                return cfg, alg
    return None, None


def import_lut_to_capcut(
    cube_path: str | Path,
    title: str,
    preview_rgb: Optional[np.ndarray] = None,
    lut_dir: Optional[Path] = None,
) -> Tuple[bool, str]:
    """Install a .cube LUT and thumbnail directly into CapCut Desktop's LUT library."""
    target_root = lut_dir or get_capcut_lut_dir()
    if not target_root.exists():
        return False, f"CapCut LUT folder not found ({target_root})."

    src_cube = Path(cube_path)
    if not src_cube.exists():
        return False, f"LUT file not found: {src_cube}"

    safe_name = "".join(c if c.isalnum() or c in " -_" else "_" for c in title).strip() or "OpenGrade_Look"
    dest_dir = target_root / safe_name
    dest_dir.mkdir(parents=True, exist_ok=True)

    dest_cube = dest_dir / f"{safe_name}.cube"
    dest_jpeg = dest_dir / f"{safe_name}.jpeg"
    shutil.copy2(src_cube, dest_cube)

    # Generate thumbnail JPEG for CapCut's LUT browser
    if preview_rgb is not None:
        arr = (np.clip(preview_rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        img = Image.fromarray(arr)
        img.thumbnail((360, 360), Image.Resampling.LANCZOS)
    else:
        img = Image.new("RGB", (240, 240), (24, 34, 42))
    img.save(dest_jpeg, format="JPEG", quality=88)

    # Copy template config.json & algorithmConfig.json if present
    cfg_src, alg_src = _find_template_configs(target_root)
    if cfg_src and not (dest_dir / "config.json").exists():
        shutil.copy2(cfg_src, dest_dir / "config.json")
    if alg_src and not (dest_dir / "algorithmConfig.json").exists():
        shutil.copy2(alg_src, dest_dir / "algorithmConfig.json")

    # Update LutImportCfg.json
    cfg_file = target_root / "LutImportCfg.json"
    entries = []
    if cfg_file.exists():
        try:
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                entries = loaded
        except Exception:
            entries = []

    prefix = CAPCUT_CONTAINER_LUT_PREFIX if (lut_dir is None and sys.platform == "darwin") else target_root
    entry_cube = str(prefix / safe_name / f"{safe_name}.cube")
    entry_jpeg = str(prefix / safe_name / f"{safe_name}.jpeg")

    entries = [e for e in entries if e.get("title") != f"{safe_name}.cube"]
    entries.append(
        {
            "imagePath": entry_jpeg,
            "originPath": str(src_cube),
            "path": entry_cube,
            "title": f"{safe_name}.cube",
        }
    )
    cfg_file.write_text(json.dumps(entries, indent=4), encoding="utf-8")

    return True, f"Imported '{safe_name}.cube' directly into CapCut (Adjustment → LUT)."
