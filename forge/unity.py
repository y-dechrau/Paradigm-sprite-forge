"""Get sprites into Unity: either straight into a project folder, or as a
.unitypackage file that can be double-clicked / imported.

Each export holds:
  <Name>.png                 the sprite sheet, pre-sliced (point filter, no blur)
  <Name>.spriteforge.json    what animations/tiles it contains
  Editor/SpriteForgeBuilder.cs  (shared) turns the above into clips, an
                             Animator Controller, a prefab, tiles and a Rule Tile
"""
from __future__ import annotations

import io
import json
import re
import tarfile
import time
import uuid
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
CS_SOURCE = HERE.parent / "unity" / "Editor" / "SpriteForgeBuilder.cs"
ROOT = "Assets/SpriteForge"
# Fixed id so the helper script is recognised as the same file every time.
CS_GUID = "5f0a7e1c2b9d4c3e8a6f1b2d3c4e5f60"


def safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_")
    if not s:
        s = "Sprite"
    if s[0].isdigit():
        s = "S_" + s
    return s[:48]


def _guid() -> str:
    return uuid.uuid4().hex


def _internal_id(name: str) -> int:
    # stable 63-bit id derived from the sprite name
    return int(uuid.uuid5(uuid.NAMESPACE_URL, name).hex[:15], 16) + 21300000


def texture_meta(guid: str, sheet_h: int, rects: list[dict], ppu: int,
                 pivot=(0.5, 0.0)) -> str:
    """A TextureImporter .meta that slices the sheet into named sprites.

    `rects` use top-left origin (x, y, w, h, name); Unity counts y from the
    bottom, so we flip here.
    """
    alignment = 7 if pivot == (0.5, 0.0) else 0  # 7 = bottom centre, 0 = centre
    sprites = []
    table = []
    for r in rects:
        iid = _internal_id(r["name"])
        uy = sheet_h - r["y"] - r["h"]
        sprites.append(f"""    - serializedVersion: 2
      name: {r['name']}
      rect:
        serializedVersion: 2
        x: {r['x']}
        y: {uy}
        width: {r['w']}
        height: {r['h']}
      alignment: {alignment}
      pivot: {{x: {pivot[0]}, y: {pivot[1]}}}
      border: {{x: 0, y: 0, z: 0, w: 0}}
      outline: []
      physicsShape: []
      tessellationDetail: 0
      bones: []
      spriteID: {uuid.uuid5(uuid.NAMESPACE_URL, r['name'] + guid).hex}
      internalID: {iid}
      vertices: []
      indices:
      edges: []
      weights: []""")
        table.append(f"      {r['name']}: {iid}")
    sprite_block = "\n".join(sprites) if sprites else ""
    name_table = "\n".join(table)
    return f"""fileFormatVersion: 2
guid: {guid}
TextureImporter:
  internalIDToNameTable: []
  externalObjects: {{}}
  serializedVersion: 12
  mipmaps:
    mipMapMode: 0
    enableMipMap: 0
    sRGBTexture: 1
    linearTexture: 0
    fadeOut: 0
    borderMipMap: 0
    mipMapsPreserveCoverage: 0
    alphaTestReferenceValue: 0.5
    mipMapFadeDistanceStart: 1
    mipMapFadeDistanceEnd: 3
  bumpmap:
    convertToNormalMap: 0
    externalNormalMap: 0
    heightScale: 0.25
    normalMapFilter: 0
  isReadable: 0
  streamingMipmaps: 0
  streamingMipmapsPriority: 0
  vTOnly: 0
  ignoreMasterTextureLimit: 0
  grayScaleToAlpha: 0
  generateCubemap: 6
  cubemapConvolution: 0
  seamlessCubemap: 0
  textureFormat: 1
  maxTextureSize: 4096
  textureSettings:
    serializedVersion: 2
    filterMode: 0
    aniso: 1
    mipBias: 0
    wrapU: 1
    wrapV: 1
    wrapW: 1
  nPOTScale: 0
  lightmap: 0
  compressionQuality: 50
  spriteMode: 2
  spriteExtrude: 1
  spriteMeshType: 0
  alignment: 0
  spritePivot: {{x: 0.5, y: 0.5}}
  spritePixelsToUnits: {ppu}
  spriteBorder: {{x: 0, y: 0, z: 0, w: 0}}
  spriteGenerateFallbackPhysicsShape: 1
  alphaUsage: 1
  alphaIsTransparency: 1
  spriteTessellationDetail: -1
  textureType: 8
  textureShape: 1
  singleChannelComponent: 0
  flipbookRows: 1
  flipbookColumns: 1
  maxTextureSizeSet: 0
  compressionQualitySet: 0
  textureFormatSet: 0
  ignorePngGamma: 0
  applyGammaDecoding: 0
  platformSettings:
  - serializedVersion: 3
    buildTarget: DefaultTexturePlatform
    maxTextureSize: 4096
    resizeAlgorithm: 0
    textureFormat: -1
    textureCompression: 0
    compressionQuality: 50
    crunchedCompression: 0
    allowsAlphaSplitting: 0
    overridden: 0
    androidETC2FallbackOverride: 0
    forceMaximumCompressionQuality_BC6H_BC7: 0
  spriteSheet:
    serializedVersion: 2
    sprites:
{sprite_block}
    outline: []
    physicsShape: []
    bones: []
    spriteID:
    internalID: 0
    vertices: []
    indices:
    edges: []
    weights: []
    secondaryTextures: []
    nameFileIdTable:
{name_table}
  spritePackingTag:
  pSDRemoveMatte: 0
  pSDShowRemoveMatteOption: 0
  userData:
  assetBundleName:
  assetBundleVariant:
"""


def text_meta(guid: str) -> str:
    return f"""fileFormatVersion: 2
guid: {guid}
TextScriptImporter:
  externalObjects: {{}}
  userData:
  assetBundleName:
  assetBundleVariant:
"""


def script_meta(guid: str) -> str:
    return f"""fileFormatVersion: 2
guid: {guid}
MonoImporter:
  externalObjects: {{}}
  serializedVersion: 2
  defaultReferences: []
  executionOrder: 0
  icon: {{instanceID: 0}}
  userData:
  assetBundleName:
  assetBundleVariant:
"""


def folder_meta(guid: str) -> str:
    return f"""fileFormatVersion: 2
guid: {guid}
folderAsset: yes
DefaultImporter:
  externalObjects: {{}}
  userData:
  assetBundleName:
  assetBundleVariant:
"""


def build_files(name: str, kind: str, sheet: Image.Image, rects: list[dict], ppu: int,
                animations: list[dict] | None = None, default_animation: str | None = None,
                tile_masks: list[int] | None = None, existing_guids: dict | None = None):
    """Everything to write, as {unity path: (bytes, meta text)}.

    `existing_guids` lets a re-export keep the same ids so Unity updates the
    sprite in place instead of making a duplicate.
    """
    name = safe_name(name)
    folder = f"{ROOT}/{name}"
    g = dict(existing_guids or {})
    png_path = f"{folder}/{name}.png"
    json_path = f"{folder}/{name}.spriteforge.json"
    for p in (png_path, json_path, folder, ROOT, f"{ROOT}/Editor"):
        g.setdefault(p, _guid())
    pivot = (0.5, 0.0) if kind == "character" else (0.5, 0.5)
    buf = io.BytesIO()
    sheet.save(buf, "PNG")
    manifest = {
        "version": 1,
        "kind": kind,
        "name": name,
        "texture": f"{name}.png",
        "defaultAnimation": default_animation or "",
        "animations": animations or [],
        "tileNames": [r["name"] for r in rects] if kind == "tileset" else [],
        "tileMasks": tile_masks or [],
        "exportedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    files = {
        ROOT: (None, folder_meta(g[ROOT])),
        f"{ROOT}/Editor": (None, folder_meta(g[f"{ROOT}/Editor"])),
        f"{ROOT}/Editor/SpriteForgeBuilder.cs": (CS_SOURCE.read_bytes(), script_meta(CS_GUID)),
        folder: (None, folder_meta(g[folder])),
        png_path: (buf.getvalue(), texture_meta(g[png_path], sheet.height, rects, ppu, pivot)),
        json_path: (json.dumps(manifest, indent=2).encode(), text_meta(g[json_path])),
    }
    return files, g


def write_unitypackage(files: dict) -> bytes:
    """Pack files into the .unitypackage format (a gzipped tar of guid folders)."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        def add(path, data: bytes):
            info = tarfile.TarInfo(path)
            info.size = len(data)
            info.mtime = int(time.time())
            tar.addfile(info, io.BytesIO(data))
        for upath, (data, meta) in files.items():
            guid = re.search(r"guid: ([0-9a-f]{32})", meta).group(1)
            if data is not None:
                add(f"{guid}/asset", data)
            add(f"{guid}/asset.meta", meta.encode())
            add(f"{guid}/pathname", upath.encode())
    return out.getvalue()


def write_into_project(files: dict, project_dir: str | Path) -> list[str]:
    """Copy files straight into a Unity project (Unity imports them when you
    switch back to it). Returns the paths written."""
    project = Path(project_dir)
    if not (project / "Assets").is_dir():
        raise FileNotFoundError(f"{project} does not look like a Unity project (no Assets folder)")
    written = []
    for upath, (data, meta) in files.items():
        target = project / upath
        if data is None:
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            written.append(str(target))
        meta_path = Path(str(target) + ".meta")
        # folders keep the meta Unity already has; files get fresh import settings
        if data is not None or not meta_path.exists():
            meta_path.write_text(meta, encoding="utf-8")
    return written


def read_existing_guids(project_dir: str | Path, name: str) -> dict:
    """Find the ids Unity already uses for this sprite, so updates replace it."""
    name = safe_name(name)
    folder = f"{ROOT}/{name}"
    out = {}
    for p in (f"{folder}/{name}.png", f"{folder}/{name}.spriteforge.json", folder, ROOT, f"{ROOT}/Editor"):
        meta = Path(project_dir) / (p + ".meta")
        if meta.exists():
            m = re.search(r"guid: ([0-9a-f]{32})", meta.read_text(encoding="utf-8", errors="ignore"))
            if m:
                out[p] = m.group(1)
    return out


def find_unity_projects(start_dirs) -> list[str]:
    """Look for Unity projects (folders with Assets + ProjectSettings) nearby."""
    found = []
    for d in start_dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        cands = [d] + [c for c in d.iterdir() if c.is_dir()] if d.exists() else []
        for c in cands:
            try:
                if (c / "Assets").is_dir() and (c / "ProjectSettings").is_dir():
                    found.append(str(c))
            except OSError:
                pass
    return sorted(set(found))
