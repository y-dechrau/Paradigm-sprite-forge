"""Where things are kept on the user's PC."""
from __future__ import annotations

import os
from pathlib import Path


def app_data() -> Path:
    """Program data (AI models, settings). Override with PSF_DATA."""
    if os.environ.get("PSF_DATA"):
        p = Path(os.environ["PSF_DATA"])
    elif os.name == "nt":
        p = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "ParadigmSpriteForge"
    else:
        p = Path.home() / ".local" / "share" / "paradigm-sprite-forge"
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    p = app_data() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def library_dir() -> Path:
    """The user's sprites, somewhere easy to find (Documents)."""
    if os.environ.get("PSF_LIBRARY"):
        p = Path(os.environ["PSF_LIBRARY"])
    else:
        p = user_home() / "Documents" / "Paradigm Sprite Forge" / "Library"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Running inside WSL (Windows' built-in Linux), e.g. when Windows Smart App
# Control blocks unsigned programs. The app then lives in Linux but keeps the
# user's sprites and Unity project on the normal Windows side.
# ---------------------------------------------------------------------------

def is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def user_home() -> Path:
    """The user's normal home folder (the Windows one when running in WSL)."""
    if os.environ.get("PSF_WIN_HOME"):
        return Path(os.environ["PSF_WIN_HOME"])
    return Path.home()


def to_local_path(p: str) -> str:
    """Accept a Windows path like C:\\Users\\me\\Game when running in WSL."""
    p = (p or "").strip().strip('"')
    if is_wsl() and len(p) >= 2 and p[1] == ":":
        rest = p[2:].replace("\\", "/").lstrip("/")
        return f"/mnt/{p[0].lower()}/{rest}"
    return p


def to_display_path(p) -> str:
    """Show a path the way Windows users expect (C:\\...) when running in WSL."""
    s = str(p)
    if is_wsl() and s.startswith("/mnt/") and len(s) > 6 and (len(s) == 6 or s[6] == "/"):
        return f"{s[5].upper()}:" + s[6:].replace("/", "\\")
    return s
