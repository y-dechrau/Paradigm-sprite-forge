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
        p = Path.home() / "Documents" / "Paradigm Sprite Forge" / "Library"
    p.mkdir(parents=True, exist_ok=True)
    return p
