"""Bring existing pictures (made elsewhere, e.g. downloaded from another
sprite tool) into the Sprite Forge library.

Handles, from a file, a folder (searched inside) or a .zip:
  * single sprite PNGs                   -> one sprite each
  * animated GIFs / WebPs                -> a sprite with an "imported" animation
  * sprite sheets with a TexturePacker / Aseprite style .json beside them
                                         -> one animation per tag/row
  * plain strip sheets (one row of equal square frames)
                                         -> a sprite with its frames as an animation
  * numbered frame files (walk_0.png, walk_1.png… or walk/0.png…)
                                         -> one sprite with those animations
Nothing outside the library is changed: originals are only read.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence

from . import pixel

IMAGE_EXT = {".png", ".gif", ".webp", ".jpg", ".jpeg", ".bmp"}
ANIM_WORDS = ("idle", "walk", "run", "attack", "jump", "hurt", "death", "die", "fall", "cast",
              "shoot", "block", "climb", "swim", "roll", "dash", "crouch", "hit", "spin")
_FRAME_RE = re.compile(r"^(?P<base>.*?)[ _\-.]*(?P<num>\d{1,3})$")


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:32] or "sprite"


def _new_id(name: str) -> str:
    import uuid
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{_slug(name)}-{uuid.uuid4().hex[:4]}"


def _nice(name: str) -> str:
    return re.sub(r"[_\-]+", " ", name).strip().title()[:60] or "Imported sprite"


def _guess_kind(img: Image.Image) -> str:
    a = np.asarray(img.convert("RGBA"))[..., 3]
    opaque = (a > 0).mean()
    w, h = img.size
    if opaque > 0.98:
        if w >= 2 * h or w >= 256:
            return "background"
        return "texture"
    if max(w, h) <= 32:
        return "item"
    return "character" if h > w * 1.1 else "prop"


def _anim_name(s: str) -> str:
    s = s.lower()
    for word in ANIM_WORDS:
        if word in s:
            return {"die": "death", "fall": "death"}.get(word, word)
    return _slug(s) or "imported"


def _frames_from_animated(path: Path) -> tuple[list[Image.Image], int]:
    im = Image.open(path)
    frames, durations = [], []
    for fr in ImageSequence.Iterator(im):
        frames.append(fr.convert("RGBA"))
        durations.append(fr.info.get("duration", 100) or 100)
    fps = max(1, min(30, round(1000 / (sum(durations) / len(durations)))))
    return frames, fps


def _sheet_json(path: Path) -> dict | None:
    for cand in (path.with_suffix(".json"), path.with_name(path.stem + "_data.json")):
        if cand.exists():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def _slice_from_json(sheet: Image.Image, meta: dict) -> dict[str, list[Image.Image]]:
    """TexturePacker / Aseprite JSON (hash or array) -> {animation: frames}."""
    raw = meta.get("frames", {})
    items = list(raw.items()) if isinstance(raw, dict) else [(f.get("filename", str(i)), f)
                                                             for i, f in enumerate(raw)]
    cut = []
    for name, f in items:
        r = f.get("frame", f)
        if not all(k in r for k in ("x", "y", "w", "h")):
            continue
        cut.append((str(name), sheet.crop((r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))))
    out: dict[str, list[Image.Image]] = defaultdict(list)
    tags = (meta.get("meta") or {}).get("frameTags") or []
    if tags:
        for t in tags:
            for i in range(int(t["from"]), int(t["to"]) + 1):
                if i < len(cut):
                    out[_anim_name(t["name"])].append(cut[i][1])
    else:
        for name, img in cut:
            stem = Path(name).stem
            m = _FRAME_RE.match(stem)
            out[_anim_name(m.group("base") if m else stem)].append(img)
    return dict(out)


def _slice_strip(sheet: Image.Image) -> list[Image.Image] | None:
    """A single row of square frames (e.g. 512x64 = 8 frames of 64x64)."""
    w, h = sheet.size
    alpha = np.asarray(sheet.convert("RGBA"))[..., 3]
    # real strips are small frames on a see-through background; big opaque
    # pictures (maps, concept sheets) are never split
    if h > 256 or (alpha > 0).mean() > 0.9:
        return None
    if h >= 8 and w > h and w % h == 0 and 2 <= w // h <= 32:
        frames = [sheet.crop((i * h, 0, (i + 1) * h, h)) for i in range(w // h)]
        if all(pixel.bbox(f) for f in frames):
            return frames
    return None


def _same_size(frames: list[Image.Image]) -> list[Image.Image]:
    w = max(f.width for f in frames)
    h = max(f.height for f in frames)
    out = []
    for f in frames:
        c = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        c.alpha_composite(f.convert("RGBA"), ((w - f.width) // 2, h - f.height))
        out.append(c)
    return out


def _pixel_hash(img: Image.Image) -> str:
    import hashlib
    im = img.convert("RGBA")
    return hashlib.sha1(f"{im.size}".encode() + im.tobytes()).hexdigest()


def _sidecar(f: Path) -> dict:
    """<name>.json written next to a downloaded picture (name, width, height…)."""
    j = f.with_suffix(".json")
    if j.exists():
        try:
            d = json.loads(j.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}
    return {}


class Importer:
    def __init__(self, library):
        self.lib = library
        self.known = set()
        for a in library.list():
            if a.get("source_hash"):
                self.known.add(a["source_hash"])

    # -- saving ------------------------------------------------------------
    def _save(self, name: str, sprite: Image.Image, animations: dict[str, tuple[list[Image.Image], int]],
              source: str, kind: str | None = None) -> str | None:
        frames_all = [f for fr, _ in animations.values() for f in fr]
        if frames_all:
            sized = _same_size([sprite] + frames_all)
            sprite, rest = sized[0], sized[1:]
            k = 0
            for key, (fr, fps) in list(animations.items()):
                animations[key] = (rest[k:k + len(fr)], fps)
                k += len(fr)
        h = _pixel_hash(sprite)
        if h in self.known:
            return None  # already in the library
        self.known.add(h)
        kind = kind or _guess_kind(sprite)
        aid = _new_id(name)
        self.lib.folder(aid).mkdir(parents=True, exist_ok=True)
        self.lib.put_image(aid, "sprite.png", sprite.convert("RGBA"))
        anims = {}
        for key, (fr, fps) in animations.items():
            rels = []
            for i, f in enumerate(fr):
                rel = f"anim/{key}_{i}.png"
                self.lib.put_image(aid, rel, f)
                rels.append(rel)
            anims[key] = {"fps": fps, "loop": key not in ("attack", "jump", "hurt", "death"),
                          "frames": rels, "ai": False}
        colors = min(32, max(2, len(pixel.palette_from_image(sprite, 32))))
        self.lib.save({
            "id": aid, "name": _nice(name), "kind": kind, "desc": _nice(name).lower(), "style": "pixel",
            "prompt": "", "negative": "", "seed": 0, "width": sprite.width, "height": sprite.height,
            "colors": colors, "outline": False, "engine": "imported", "source": source, "source_hash": h,
            "palette": [] if kind in ("background", "texture") else pixel.palette_from_image(sprite, colors),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "animations": anims,
        })
        return aid

    # -- public ------------------------------------------------------------
    def import_path(self, path: str | Path, progress=lambda f, m: None) -> dict:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Can't find {path}")
        tmp = None
        try:
            if path.is_file() and path.suffix.lower() == ".zip":
                tmp = Path(tempfile.mkdtemp(prefix="psf-import-"))
                with zipfile.ZipFile(path) as z:
                    for m in z.infolist():
                        target = (tmp / m.filename).resolve()
                        if tmp.resolve() in target.parents and not m.is_dir():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            with z.open(m) as src, open(target, "wb") as dst:
                                shutil.copyfileobj(src, dst)
                root, files = tmp, [p for p in tmp.rglob("*") if p.suffix.lower() in IMAGE_EXT]
            elif path.is_dir():
                root = path
                files = [p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXT]
                zips = [p for p in path.rglob("*.zip")]
            else:
                root, files = path.parent, [path]
            files = [f for f in sorted(files) if not f.name.startswith((".", "_"))]
            ids, skipped = [], []
            groups = self._group(files, root)
            total = max(1, len(groups))
            for i, (name, spec) in enumerate(groups.items()):
                progress(i / total, f"Importing {name} ({i + 1} of {total})…")
                try:
                    aid = self._import_group(name, spec, root)
                    if aid:
                        ids.append(aid)
                    else:
                        skipped.append(f"{name}: already in your library")
                except Exception as e:  # one bad file shouldn't stop the rest
                    skipped.append(f"{name}: {e}")
            if path.is_dir():
                for z in zips:
                    r = self.import_path(z)
                    ids += r["ids"]
                    skipped += r["skipped"]
            progress(1, "Done")
            return {"ids": ids, "skipped": skipped}
        finally:
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    def _group(self, files: list[Path], root: Path) -> dict:
        """Work out which files belong together.

        Numbered files (walk_0.png, walk_1.png / walk/0.png) in one folder are
        frames of one animation; animations in the same folder that share a
        name prefix (knight_walk_0, knight_idle_0) belong to one character."""
        singles, frame_sets = [], defaultdict(list)
        for f in files:
            m = _FRAME_RE.match(f.stem)
            hint = f"{m.group('base') if m else ''} {f.parent.name}".lower()
            if m and f.suffix.lower() == ".png" and any(w in hint for w in ANIM_WORDS + ("frame", "anim")):
                base = m.group("base") or f.parent.name
                frame_sets[(f.parent, base)].append((int(m.group("num")), f))
            else:
                singles.append(f)
        # a "set" with a single frame is just a single file
        for key, lst in list(frame_sets.items()):
            if len(lst) < 2:
                singles += [f for _, f in lst]
                del frame_sets[key]
        groups: dict[str, dict] = {}

        def unique(n):
            k, j = n, 2
            while k in groups:
                k, j = f"{n} {j}", j + 1
            return k

        # characters: folder or name prefix holding one or more animations
        chars: dict[tuple, dict] = defaultdict(dict)
        for (folder, base), lst in frame_sets.items():
            anim = _anim_name(base)
            owner = base.lower()
            for w in ANIM_WORDS:
                owner = owner.replace(w, "")
            owner = owner.strip(" _-.") or (folder.name if folder != root else "")
            if not owner and folder.parent != folder and anim == _slug(folder.name):
                owner = folder.parent.name
            chars[(folder if owner == folder.name else folder, owner or base)][anim] = \
                [f for _, f in sorted(lst)]
        for (folder, owner), anims in chars.items():
            groups[unique(owner)] = {"anims": anims, "folder": folder}
        stems = {(f.parent, f.stem.lower()): f for f in singles}
        sheets = set()
        for f in singles:
            m = re.match(r"^(.*?)[ _\-]*sheet$", f.stem, re.I)
            if m and (f.parent, m.group(1).lower()) in stems:
                sheets.add(f)
        for f in singles:
            if f in sheets:
                continue
            spec = {"file": f}
            sheet = next((x for x in sheets if x.parent == f.parent
                          and re.match(r"^(.*?)[ _\-]*sheet$", x.stem, re.I).group(1).lower() == f.stem.lower()), None)
            if sheet:
                spec["sheet"] = sheet
            nm = str(_sidecar(f).get("name") or "").strip() or f.stem
            groups[unique(nm)] = spec
        # "wheatanim.png" next to "wheat.png": one sprite with its animation
        for name in list(groups):
            g = groups.get(name)
            m = re.match(r"^(.*?)[ _\-]*anim(ation)?$", name, re.I)
            if g and "file" in g and m and m.group(1) in groups and "file" in groups[m.group(1)]:
                groups[m.group(1)]["strip"] = g["file"]
                del groups[name]
        # a plain sprite with the same name as a character becomes its main picture
        for name in list(groups):
            g = groups[name]
            if "file" in g:
                for other, o in groups.items():
                    if "anims" in o and other.lower() == name.lower() and o is not g:
                        o["sprite"] = g["file"]
                        del groups[name]
                        break
        return groups

    def _import_group(self, name: str, spec: dict, root: Path) -> str | None:
        src = str(spec.get("file") or spec.get("folder"))
        if "anims" in spec:
            anims = {}
            for anim, files in spec["anims"].items():
                anims[anim] = ([Image.open(f).convert("RGBA") for f in files], 10)
            sprite = (Image.open(spec["sprite"]).convert("RGBA") if spec.get("sprite")
                      else (anims.get("idle") or next(iter(anims.values())))[0][0])
            return self._save(name, sprite, anims, src, kind="character")
        f: Path = spec["file"]
        img = Image.open(f)
        if spec.get("sheet"):
            sheet = Image.open(spec["sheet"]).convert("RGBA")
            fw = int(_sidecar(f).get("width") or 0)
            frames = None
            if fw and sheet.width % fw == 0 and sheet.width // fw >= 2:
                frames = [sheet.crop((i * fw, 0, (i + 1) * fw, sheet.height)) for i in range(sheet.width // fw)]
            frames = frames or _slice_strip(sheet)
            fps = 10
            if getattr(img, "is_animated", False):
                anim_frames, fps = _frames_from_animated(f)
                frames = frames or anim_frames
            if frames:
                a = _anim_name(name)
                return self._save(name, frames[0], {a if a in ANIM_WORDS else "imported": (frames, fps)},
                                  src, kind="character")
        if spec.get("strip"):
            sheet = Image.open(spec["strip"])
            if getattr(sheet, "is_animated", False):
                frames, fps = _frames_from_animated(spec["strip"])
            else:
                frames, fps = _slice_strip(sheet.convert("RGBA")) or [sheet.convert("RGBA")], 10
            return self._save(name, img.convert("RGBA"), {"idle": (frames, fps)}, src,
                              kind=_guess_kind(img.convert("RGBA")))
        if getattr(img, "is_animated", False) and img.n_frames > 1:
            frames, fps = _frames_from_animated(f)
            return self._save(name, frames[0], {_anim_name(f.stem) if _anim_name(f.stem) in ANIM_WORDS
                                                else "imported": (frames, fps)}, src, kind="character")
        img = img.convert("RGBA")
        meta = _sheet_json(f)
        if meta:
            anims = _slice_from_json(img, meta)
            if anims:
                first = next(iter(anims.values()))[0]
                return self._save(name, first, {k: (v, 10) for k, v in anims.items()}, src, kind="character")
        if _guess_kind(img) in ("character", "prop"):
            strip = _slice_strip(img)
            if strip:
                return self._save(name, strip[0], {_anim_name(f.stem) if _anim_name(f.stem) in ANIM_WORDS
                                                   else "imported": (strip, 10)}, src, kind="character")
        return self._save(name, img, {}, src)


def main(argv=None):
    """Command line: python -m forge.importer <file-or-folder> [...]"""
    import sys
    from .studio import Library
    from . import paths
    lib = Library()
    imp = Importer(lib)
    for arg in (argv or sys.argv[1:]):
        r = imp.import_path(paths.to_local_path(arg),
                            progress=lambda f, m: print(m, flush=True))
        print(f"{arg}: imported {len(r['ids'])} sprite(s)")
        for s in r["skipped"]:
            print("  skipped", s)


if __name__ == "__main__":
    main()
