"""The things you can make, tied together: characters, animations, tilesets,
items, props, UI pieces and backgrounds. Also the library on disk and the
background job queue the app window talks to."""
from __future__ import annotations

import json
import queue
import random
import re
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from . import anim, paths, pixel, sheet, tiles, unity
from .engine import make_engine

# ---------------------------------------------------------------------------
# Prompt recipes
# ---------------------------------------------------------------------------

STYLES = {
    "pixel": ("Classic pixel art", "pixel art, 16-bit game sprite, clean pixels, crisp"),
    "detailed": ("Detailed pixel art", "detailed pixel art, 32-bit, rich shading, high quality sprite"),
    "retro": ("Retro 8-bit", "8-bit pixel art, retro console style, very simple shapes, limited colours"),
    "cute": ("Cute / chibi", "cute chibi pixel art, big head, small body, bright friendly colours"),
    "dark": ("Dark fantasy", "dark fantasy pixel art, moody, muted colours, dramatic shading"),
    "cartoon": ("Cartoon", "cartoon game art, bold dark outlines, flat bright colours"),
    # Painted styles (owner request, 28 Nov 2026): full-colour painted art like
    # Paradigm Realm's units, drawn without the pixel-art and speed add-ons.
    "painted": ("Painted (like Paradigm Realm)",
                "detailed digital painting, painterly fantasy game art, rich lighting and shading, "
                "crisp clean silhouette, fine detail"),
    "painted-storybook": ("Painted storybook",
                          "hand-painted storybook illustration, soft painterly brushwork, warm colours, "
                          "fantasy game art, clean silhouette"),
    "painted-dark": ("Painted dark fantasy",
                     "dark fantasy oil painting, dramatic lighting, muted rich colours, painted game unit art, "
                     "detailed, clean silhouette"),
}
PAINTED_STYLES = {"painted", "painted-storybook", "painted-dark"}


SIDE_ON_ENOUGH = 0.25  # side_on_score above this reads as a profile


def is_painted(style: str) -> bool:
    return style in PAINTED_STYLES

KINDS = {
    "character": {
        # The text model only reads about the first 75 words' worth of the
        # prompt, so the layout (plain background, whole body, angle) comes
        # first and the art style last.
        "label": "Character", "size": 64, "colors": 16, "outline": True, "anchor": "bottom",
        "prompt": "{desc}, one character alone on a plain flat white background, full body from head to feet, "
                  "feet visible, three-quarter view facing right, {style}",
        "negative": "frame, border, card, backdrop, grey backdrop, vignette, scenery, cropped, feet cut off, multiple characters, "
                    "front view, facing left, back view, text, watermark, signature, ground shadow, blurry, photo, 3d",
    },
    "item": {
        "label": "Item / icon", "size": 32, "colors": 12, "outline": True, "anchor": "center",
        "prompt": "{style}, {desc}, single game item icon, centered, plain white background",
        "negative": "multiple objects, hands, person, text, watermark, frame, border, scenery, blurry, photo, 3d",
    },
    "prop": {
        "label": "Prop / object", "size": 64, "colors": 16, "outline": True, "anchor": "bottom",
        "prompt": "{style}, {desc}, single game prop object, side view, centered, plain white background",
        "negative": "multiple objects, person, text, watermark, frame, border, scenery, blurry, photo, 3d",
    },
    "ui": {
        "label": "UI piece", "size": 64, "colors": 12, "outline": False, "anchor": "center",
        "prompt": "{style}, {desc}, game user interface element, flat, front view, centered, plain white background",
        "negative": "text, letters, words, watermark, scenery, person, blurry, photo, 3d",
    },
    "background": {
        "label": "Background", "size": 320, "colors": 24, "outline": False, "anchor": "center",
        "prompt": "{style}, {desc}, side-scrolling game background, wide landscape, no characters",
        "negative": "characters, people, text, watermark, frame, border, user interface, blurry, photo",
    },
    "texture": {
        "label": "Ground texture", "size": 32, "colors": 8, "outline": False, "anchor": "center",
        "prompt": "{style}, top-down view of {desc}, seamless ground texture, flat even surface, game tile",
        "negative": "objects, characters, perspective, horizon, shadows, text, watermark, border, frame, blurry",
    },
}


def build_prompt(kind: str, desc: str, style: str) -> tuple[str, str]:
    k = KINDS[kind]
    style_text = STYLES.get(style, STYLES["pixel"])[1]
    prompt, negative = k["prompt"].format(style=style_text, desc=desc.strip()), k["negative"]
    if is_painted(style):
        # Painted pictures come out close-up and on shaded grounds unless told:
        # the whole figure, small in the frame, on flat white; one figure only.
        prompt = prompt.replace("side view, facing right", "three-quarter view, facing right")
        if kind == "character":
            prompt = prompt.replace("feet visible,", "feet visible, small in the picture,")
        elif kind == "prop":
            prompt += (", full body shot, the whole figure from head to feet in frame, small in the picture "
                       "with empty space all around, isolated on a flat pure white background")
        elif kind in ("item", "ui"):
            prompt += ", the object on its own, nothing else, isolated on a flat pure white background"
        negative = (negative.replace("realistic, 3d", "3d render").replace("photo, 3d", "photo, 3d render")
                    + ", pixel art, pixelated, low resolution, jpeg artifacts, cropped, close-up, portrait, bust, "
                      "out of frame, character sheet, multiple views, turnaround, reference sheet, several figures, "
                      "gradient background, vignette, floor, cast shadow")
        if kind in ("item", "ui"):
            negative += ", person, body, face, armour wearer, character"
    return prompt, negative


# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------

def _new_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:32] or "sprite"
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}-{uuid.uuid4().hex[:4]}"


class Library:
    def __init__(self, root: Path | None = None):
        self.root = Path(root or paths.library_dir())
        self.root.mkdir(parents=True, exist_ok=True)

    def folder(self, aid: str) -> Path:
        p = (self.root / aid).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError("bad id")
        return p

    def load(self, aid: str) -> dict:
        return json.loads((self.folder(aid) / "asset.json").read_text(encoding="utf-8"))

    def save(self, asset: dict):
        f = self.folder(asset["id"])
        f.mkdir(parents=True, exist_ok=True)
        tmp = f / "asset.json.tmp"
        tmp.write_text(json.dumps(asset, indent=2), encoding="utf-8")
        tmp.replace(f / "asset.json")

    def image(self, aid: str, rel: str) -> Image.Image:
        return Image.open(self.folder(aid) / rel).convert("RGBA")

    def put_image(self, aid: str, rel: str, img: Image.Image):
        p = self.folder(aid) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        img.save(p)

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir(), reverse=True):
            j = d / "asset.json"
            if j.exists():
                try:
                    out.append(json.loads(j.read_text(encoding="utf-8")))
                except Exception:
                    pass
        return out

    def delete(self, aid: str):
        shutil.rmtree(self.folder(aid), ignore_errors=True)


# ---------------------------------------------------------------------------
# Studio: the actual making
# ---------------------------------------------------------------------------

class Studio:
    def __init__(self, library: Library | None = None, engine=None):
        self.lib = library or Library()
        self.engine = engine or make_engine()
        self.settings_path = paths.app_data() / "settings.json"
        self.settings = self._load_settings()

    # -- settings ----------------------------------------------------------
    def _load_settings(self) -> dict:
        s = {}
        if self.settings_path.exists():
            try:
                s = json.loads(self.settings_path.read_text(encoding="utf-8"))
            except Exception:
                s = {}
        if not s.get("unity_project"):
            home = paths.user_home()
            found = unity.find_unity_projects([home / "Paradigm Realm", home, home / "Documents",
                                               home / "Unity Projects", home / "Documents" / "Unity Projects"])
            realm = [f for f in found if "paradigm" in f.lower()]
            s["unity_project"] = paths.to_display_path((realm or found or [""])[0]) if (realm or found) else ""
        s.setdefault("pixels_per_unit", 32)
        return s

    def save_settings(self, new: dict):
        self.settings.update({k: v for k, v in new.items() if k in ("unity_project", "pixels_per_unit")})
        self.settings_path.write_text(json.dumps(self.settings, indent=2), encoding="utf-8")

    # -- making single sprites --------------------------------------------
    def create(self, kind: str, desc: str, style: str = "pixel", size: int | None = None,
               colors: int | None = None, count: int = 1, seed: int | None = None,
               reference: Image.Image | None = None, outline: bool | None = None,
               name: str | None = None, progress=lambda f, m: None) -> list[str]:
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind}")
        if not desc.strip():
            raise ValueError("Please describe what you'd like to make.")
        k = KINDS[kind]
        painted = is_painted(style)
        size = int(size or (max(k["size"], 128) if painted and kind in ("character", "prop") else k["size"]))
        colors = 0 if painted else int(colors or k["colors"])
        outline = (False if painted else k["outline"]) if outline is None else outline
        prompt, negative = build_prompt(kind, desc, style)
        ids = []
        base_seed = random.randrange(2 ** 31) if seed is None else int(seed)
        for i in range(max(1, min(8, count))):
            s = base_seed + i * 7919
            progress(i / count, f"Drawing {i + 1} of {count}…")
            if kind == "background":
                w_out, h_out = size, int(size * 9 / 16)
                raw = self.engine.generate(prompt, negative, width=1344, height=768, seed=s, tileable="x",
                                           reference=reference, painted=painted)
                spr = (raw.convert("RGBA").resize((w_out, h_out), Image.Resampling.LANCZOS) if painted
                       else pixel.block_downscale(raw, w_out, h_out, colors=colors))
            elif kind == "texture":
                raw = self.engine.generate(prompt, negative, width=1024, height=1024, seed=s, tileable="xy",
                                           painted=painted)
                spr = (raw.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS) if painted
                       else pixel.block_downscale(raw, size, size, colors=colors))
            else:
                ref = None
                if reference is not None:
                    ref = Image.new("RGB", reference.size, (255, 255, 255))
                    ref.paste(reference.convert("RGBA"), mask=reference.convert("RGBA").getchannel("A"))
                tall = painted and kind in ("character", "prop")
                # Characters must be side-on to walk left and right. The AI
                # often draws them facing us anyway, so draw up to 3 and keep
                # the most side-on one (stopping early when one is clearly side-on).
                # redraw (up to 3 times) when the feet are cut off or the background stuck
                tries = 3 if (kind == "character" and self.engine.name == "ai") else 1
                best = None
                for t in range(tries):
                    st = s + t * 104729
                    if t:
                        progress(i / count, f"Drawing {i + 1} of {count}… (the last one was cut off, try {t + 1})")
                    raw = self.engine.generate(prompt, negative, seed=st, reference=ref, strength=0.65,
                                               width=832 if tall else 1024, height=1216 if tall else 1024,
                                               painted=painted)
                    if painted:
                        spr = pixel.make_painted(raw, size, size, anchor=k["anchor"], outline=outline)
                    else:
                        spr = pixel.make_sprite(raw, size, size, colors=colors, outline=outline, anchor=k["anchor"])
                    score = 0.0 if (tries > 1 and pixel.draft_problem(raw, spr)) else 1.0
                    if best is None or score > best[0]:
                        best = (score, raw, spr, st)
                    if score >= 1.0:
                        break
                _, raw, spr, s = best
            aid = _new_id(name or desc)
            asset = {
                "id": aid, "name": (name or desc.strip())[:60], "kind": kind, "desc": desc, "style": style,
                "prompt": prompt, "negative": negative, "seed": s, "width": spr.width, "height": spr.height,
                "colors": colors, "outline": outline, "engine": self.engine.name, "painted": painted,
                "palette": pixel.palette_from_image(spr, colors) if kind not in ("background",) and not painted else [],
                "created": time.strftime("%Y-%m-%d %H:%M:%S"), "animations": {},
            }
            self.lib.folder(aid).mkdir(parents=True, exist_ok=True)
            self.lib.put_image(aid, "sprite.png", spr)
            raw.save(self.lib.folder(aid) / "ai_picture.jpg", quality=90)
            self.lib.save(asset)
            ids.append(aid)
        progress(1, "Done")
        return ids

    def remix(self, aid: str, change: str, strength: float = 0.5, progress=lambda f, m: None) -> str:
        """Make a changed copy (new outfit, different colours…) of a sprite."""
        a = self.lib.load(aid)
        spr = self.lib.image(aid, "sprite.png")
        desc = f"{a['desc']}, {change}"
        prompt, negative = build_prompt(a["kind"], desc, a["style"])
        ref = Image.new("RGB", spr.size, (255, 255, 255))
        ref.paste(spr, mask=spr.getchannel("A"))
        painted = is_painted(a.get("style", "pixel"))
        ref = (ref.resize((1024, 1024), Image.Resampling.LANCZOS) if painted
               else pixel.upscale(ref, max(1, 1024 // spr.width)))
        progress(0.1, "Redrawing…")
        raw = self.engine.generate(prompt, negative, seed=a["seed"], reference=ref, strength=strength,
                                   painted=painted)
        k = KINDS[a["kind"]]
        if painted:
            new = pixel.make_painted(raw, a["width"], a["height"], anchor=k["anchor"], outline=a["outline"])
        else:
            new = pixel.make_sprite(raw, a["width"], a["height"], colors=a["colors"], outline=a["outline"],
                                    anchor=k["anchor"])
        nid = _new_id(a["name"] + " " + change)
        b = dict(a, id=nid, name=f"{a['name']} ({change})"[:60], desc=desc, prompt=prompt,
                 created=time.strftime("%Y-%m-%d %H:%M:%S"), animations={},
                 palette=[] if painted else pixel.palette_from_image(new, a["colors"]))
        self.lib.folder(nid).mkdir(parents=True, exist_ok=True)
        self.lib.put_image(nid, "sprite.png", new)
        self.lib.save(b)
        progress(1, "Done")
        return nid

    # -- animation ---------------------------------------------------------
    def animate(self, aid: str, preset: str, frames: int | None = None, use_ai: bool = True,
                likeness: float = 0.6, progress=lambda f, m: None, redraw: bool = True,
                strength: float = 0.45) -> dict:
        a = self.lib.load(aid)
        p = anim.PRESETS[preset]
        n = int(frames or p.frames)
        spr = self.lib.image(aid, "sprite.png")
        if p.uses_ai and use_ai and self.engine.name == "ai" and redraw:
            out = self._redraw_frames(a, preset, spr, n, strength=strength, progress=progress)
        elif p.uses_ai and use_ai and self.engine.name == "ai":
            desc = f"{a['desc']}, {p.prompt_hint}"
            prompt, negative = build_prompt(a["kind"], desc, a["style"])
            prompt = prompt.replace("standing, ", "")
            negative = negative + ", front view, facing camera, back view, turned around, facing left"
            ref = Image.new("RGB", spr.size, (255, 255, 255))
            ref.paste(spr, mask=spr.getchannel("A"))
            painted = is_painted(a.get("style", "pixel"))
            ref = (ref.resize((1024, 1024), Image.Resampling.LANCZOS) if painted
                   else pixel.upscale(ref, max(1, 1024 // spr.width)))
            # pixel sprites end up 64 px tall, so 768 px pictures are plenty and
            # about 1.7x quicker than 1024; painted art keeps full size
            poses = anim.pose_frames(preset, n, size=1024 if painted else 768)
            out = []
            t0 = time.time()
            for i, pts in enumerate(poses):
                left = ""
                if i:
                    secs = (time.time() - t0) / i * (n - i)
                    left = f" about {max(1, round(secs / 60))} min left" if secs >= 60 else f" about {int(secs)} s left"
                progress(i / n, f"Drawing frame {i + 1} of {n}…{left}")
                raw = self.engine.generate_pose(prompt, negative, anim.draw_pose(pts), ref, seed=a["seed"],
                                                likeness=likeness, painted=painted)
                if painted:
                    fr = pixel.make_painted(raw, a["width"], a["height"], anchor="bottom",
                                            outline=a["outline"])
                else:
                    fr = pixel.make_sprite(raw, a["width"], a["height"], colors=a["colors"],
                                           palette=a["palette"] or None, outline=a["outline"],
                                           anchor="bottom")
                # keep every frame facing the same way as the first one
                out.append(pixel.match_facing(fr, out[0]) if out else fr)
        else:
            progress(0.2, "Animating…")
            out = anim.procedural(preset, spr, n)
        names = []
        for i, fr in enumerate(out):
            rel = f"anim/{preset}_{i}.png"
            self.lib.put_image(aid, rel, fr)
            names.append(rel)
        a = self.lib.load(aid)
        a["animations"][preset] = {"fps": p.fps, "loop": p.loop, "frames": names,
                                   "ai": bool(p.uses_ai and use_ai and self.engine.name == "ai")}
        self.lib.save(a)
        progress(1, "Done")
        return a

    # -- side views ----------------------------------------------------------
    TURN_PROMPT = ("detailed digital painting, painterly fantasy game art, character turnaround reference sheet "
                   "of the same character shown three times side by side: front view, three-quarter view facing "
                   "right, side view facing right, full body, {desc}, plain flat white background")
    TURN_NEG = ("different characters, multiple people, text, labels, signature, watermark, cropped, close-up, "
                "scenery, floor, shadow, 3d render, photo")

    def side_views(self, aid: str, sheets: int = 3, progress=lambda f, m: None) -> dict:
        """Draw the character as turnaround sheets (front, side and back in
        one picture keeps it the same character) and cut out every figure, so
        a side-on one can be picked to walk left and right."""
        a = self.lib.load(aid)
        folder = self.lib.folder(aid) / "views"
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        cands = []
        base = random.randrange(2 ** 31)
        for k in range(sheets):
            progress(k / sheets, f"Drawing views {k + 1} of {sheets}…")
            raw = self.engine.generate(self.TURN_PROMPT.format(desc=a["desc"]), self.TURN_NEG,
                                       width=1536, height=768, seed=base + k * 7919, painted=True)
            raw.save(folder / f"sheet_{k}.jpg", quality=90)
            for fig, narrow in pixel.split_figures(raw):
                n = len(cands)
                fig.save(folder / f"cand_{n}.png")
                prev = self._finish(a, fig)
                prev.save(folder / f"cand_{n}_sprite.png")
                cands.append({"index": n, "narrow": round(narrow, 2), "file": f"views/cand_{n}_sprite.png"})
        # most likely side views first
        cands.sort(key=lambda c: -c["narrow"])
        a["views"] = cands
        self.lib.save(a)
        progress(1, "Done")
        return a

    def _finish(self, a: dict, raw: Image.Image) -> Image.Image:
        """Turn a cut-out figure into a sprite in the same style as `a`."""
        if is_painted(a.get("style", "pixel")):
            return pixel.make_painted(raw, a["width"], a["height"], anchor="bottom", outline=a.get("outline", False))
        return pixel.make_sprite(raw, a["width"], a["height"], colors=a.get("colors") or 16,
                                 outline=a.get("outline", True), anchor="bottom")

    def adopt_view(self, aid: str, index: int, flip: bool = False) -> str:
        """Make a new sprite from the chosen view (mirrored if needed so it faces right)."""
        a = self.lib.load(aid)
        spr = self.lib.image(aid, f"views/cand_{int(index)}_sprite.png")
        if flip:
            spr = spr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        nid = _new_id(a["name"] + " side")
        b = dict(a, id=nid, name=f"{a['name']} (angled)"[:60], animations={}, views=[],
                 created=time.strftime("%Y-%m-%d %H:%M:%S"),
                 desc=a["desc"], palette=[] if is_painted(a.get("style", "pixel")) else pixel.palette_from_image(spr, a.get("colors") or 16))
        self.lib.folder(nid).mkdir(parents=True, exist_ok=True)
        self.lib.put_image(nid, "sprite.png", spr)
        self.lib.save(b)
        return nid

    def add_left_versions(self, aid: str) -> dict:
        """Mirror every animation so the character can walk left as well as
        right (walk -> walk_left, …)."""
        a = self.lib.load(aid)
        for key, an in list(a["animations"].items()):
            if key.endswith("_left"):
                continue
            rels = []
            for i, rel in enumerate(an["frames"]):
                fr = self.lib.image(aid, rel).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                nrel = f"anim/{key}_left_{i}.png"
                self.lib.put_image(aid, nrel, fr)
                rels.append(nrel)
            a["animations"][f"{key}_left"] = dict(an, frames=rels)
        self.lib.save(a)
        return a

    def _redraw_frames(self, a: dict, preset: str, spr: Image.Image, n: int, strength: float = 0.45,
                       progress=lambda f, m: None) -> list[Image.Image]:
        """AI-redrawn animation that stays the same character.

        1. Build the movement from the sprite itself (legs step, robe sways,
           body bobs) so every frame starts as exactly this character.
        2. The AI repaints each frame lightly (same seed for all), so knees
           bend, cloth folds and limbs look drawn rather than cut and moved.
        3. Each repainted figure is put back at the guide frame's exact size
           and place, and its colours are matched to the original, so nothing
           jumps or changes colour between frames."""
        painted = is_painted(a.get("style", "pixel"))
        guide = anim.procedural(preset, spr, n)
        p = anim.PRESETS[preset]
        prompt, negative = build_prompt(a["kind"], f"{a['desc']}, {p.prompt_hint or preset}, mid-stride", a["style"])
        negative += ", different character, extra limbs, extra arms, extra legs"
        side = 768  # plenty for a 128 px sprite, and much lighter on an 8 GB card
        out = []
        t0 = time.time()
        for i, fr in enumerate(guide):
            left = ""
            if i:
                secs = (time.time() - t0) / i * (n - i)
                left = f" about {max(1, round(secs / 60))} min left" if secs >= 60 else f" about {int(secs)} s left"
            progress(i / n, f"Redrawing frame {i + 1} of {n}…{left}")
            box = fr.getchannel("A").getbbox()
            if not box:
                out.append(fr)
                continue
            # the guide frame on white, filling most of a square picture
            canvas = Image.new("RGB", (side, side), (255, 255, 255))
            k = (side * 0.86) / max(fr.width, fr.height)
            big = fr.resize((round(fr.width * k), round(fr.height * k)),
                            Image.Resampling.LANCZOS if painted else Image.Resampling.NEAREST)
            off = ((side - big.width) // 2, (side - big.height) // 2)
            canvas.paste(big, off, big)
            raw = self.engine.generate(prompt, negative, width=side, height=side, seed=a["seed"],
                                       reference=canvas, strength=strength, painted=painted)
            if hasattr(self.engine, "tidy"):
                self.engine.tidy()
            cut = (pixel.make_painted(raw, side, side, anchor="center") if painted
                   else pixel.make_sprite(raw, side // 8, side // 8, colors=a.get("colors") or 16,
                                          palette=a.get("palette") or None, outline=False, anchor="center"))
            cb = cut.getchannel("A").getbbox()
            if not cb:
                out.append(fr)
                continue
            fig = cut.crop(cb).resize((box[2] - box[0], box[3] - box[1]),
                                      Image.Resampling.LANCZOS if painted else Image.Resampling.NEAREST)
            fig = pixel.match_colours(fig, fr.crop(box))
            if not painted and a.get("palette"):
                fig = pixel.apply_palette(fig, a["palette"])
            new = Image.new("RGBA", fr.size, (0, 0, 0, 0))
            new.alpha_composite(fig, (box[0], box[1]))
            # Only the legs and lower robe move, so only they are taken from the
            # repaint; the head, face and upper body stay the original pixels
            # (no shimmer), blended over a short band at the waist.
            new = _blend_lower(fr, new, top=box[1], height=box[3] - box[1])
            if a.get("outline") and not painted:
                new = pixel.add_outline(new)
            out.append(new)
        return out

    def delete_animation(self, aid: str, preset: str):
        a = self.lib.load(aid)
        a["animations"].pop(preset, None)
        self.lib.save(a)

    def set_frame(self, aid: str, preset: str, index: int, img: Image.Image):
        """Save a hand-touched-up frame (from the pixel editor)."""
        a = self.lib.load(aid)
        rel = a["animations"][preset]["frames"][index]
        self.lib.put_image(aid, rel, img.convert("RGBA"))

    # -- importing pictures made elsewhere ----------------------------------
    def import_path(self, path: str, progress=lambda f, m: None) -> dict:
        from .importer import Importer
        return Importer(self.lib).import_path(paths.to_local_path(path), progress=progress)

    def import_uploads(self, files: list[dict], progress=lambda f, m: None) -> dict:
        """files: [{"name": "folder/walk_0.png", "data": <base64>}] from the browser."""
        import base64, tempfile
        from .importer import Importer
        tmp = Path(tempfile.mkdtemp(prefix="psf-upload-"))
        try:
            for f in files:
                rel = Path(*[p for p in Path(f["name"].replace("\\", "/")).parts if p not in ("..", "/")])
                target = tmp / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                data = f["data"].split(",", 1)[-1]
                target.write_bytes(base64.b64decode(data))
            return Importer(self.lib).import_path(tmp, progress=progress)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # -- tilesets ----------------------------------------------------------
    def tileset(self, base_desc: str, top_desc: str, style: str = "pixel", size: int = 32,
                colors: int = 10, seed: int | None = None, roughness: float = 0.35,
                name: str | None = None, progress=lambda f, m: None) -> str:
        seed = random.randrange(2 ** 31) if seed is None else int(seed)
        progress(0.05, f"Painting {base_desc}…")
        p1, n1 = build_prompt("texture", base_desc, style)
        painted = is_painted(style)
        base_raw = self.engine.generate(p1, n1, seed=seed, tileable="xy", painted=painted)
        progress(0.5, f"Painting {top_desc}…")
        p2, n2 = build_prompt("texture", top_desc, style)
        top_raw = self.engine.generate(p2, n2, seed=seed + 1, tileable="xy", painted=painted)
        progress(0.9, "Cutting the tiles…")
        both = Image.new("RGB", (2048, 1024))
        both.paste(base_raw.convert("RGB"), (0, 0))
        both.paste(top_raw.convert("RGB"), (1024, 0))
        pal = pixel.palette_from_image(both, colors)
        if painted:
            base_t = base_raw.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
            top_t = top_raw.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
        else:
            base_t = pixel.block_downscale(base_raw, size, size, palette=pal)
            top_t = pixel.block_downscale(top_raw, size, size, palette=pal)
        sh, order = tiles.make_blob_tileset(base_t, top_t, size, seed=seed % 1000, roughness=roughness)
        nm = name or f"{top_desc} on {base_desc}"
        aid = _new_id(nm)
        self.lib.folder(aid).mkdir(parents=True, exist_ok=True)
        self.lib.put_image(aid, "sprite.png", sh)
        self.lib.put_image(aid, "base.png", base_t)
        self.lib.put_image(aid, "top.png", top_t)
        prev = tiles.preview_map(sh, order, size, tiles.SAMPLE_MAP)
        self.lib.put_image(aid, "preview.png", prev)
        asset = {"id": aid, "name": nm[:60], "kind": "tileset", "desc": f"{top_desc} on {base_desc}",
                 "style": style, "seed": seed, "width": size, "height": size, "colors": colors,
                 "tile_order": order, "roughness": roughness, "palette": pal, "engine": self.engine.name,
                 "created": time.strftime("%Y-%m-%d %H:%M:%S"), "animations": {}}
        self.lib.save(asset)
        progress(1, "Done")
        return aid

    # -- export ------------------------------------------------------------
    def _sheet_for(self, a: dict):
        aid = a["id"]
        if a["kind"] == "tileset":
            img = self.lib.image(aid, "sprite.png")
            size = a["width"]
            cols = img.width // size
            rects, masks = [], []
            nm = unity.safe_name(a["name"])
            for i, m in enumerate(a["tile_order"]):
                label = "base" if m < 0 else f"{m:03d}"
                rects.append({"name": f"{nm}_{label}", "x": (i % cols) * size, "y": (i // cols) * size,
                              "w": size, "h": size})
                masks.append(m)
            return img, rects, [], masks
        anims = {"idle": [self.lib.image(aid, "sprite.png")]} if not a["animations"] else {}
        for name, info in a["animations"].items():
            anims[name] = [self.lib.image(aid, f) for f in info["frames"]]
        img, layout = sheet.build_sheet(anims)
        nm = unity.safe_name(a["name"])
        rects, anim_list = [], []
        for name, rs in layout["animations"].items():
            names = []
            for r in rs:
                r = dict(r, name=f"{nm}_{r['name']}")
                rects.append(r)
                names.append(r["name"])
            info = a["animations"].get(name, {"fps": 6, "loop": True})
            anim_list.append({"name": name, "fps": info["fps"], "loop": info["loop"], "frames": names})
        return img, rects, anim_list, None

    def unity_files(self, aid: str, existing_guids=None):
        a = self.lib.load(aid)
        img, rects, anim_list, masks = self._sheet_for(a)
        kind = "tileset" if a["kind"] == "tileset" else ("character" if a["animations"] else "sprite")
        default = "idle" if any(x["name"] == "idle" for x in anim_list) else (anim_list[0]["name"] if anim_list else "")
        ppu = int(self.settings.get("pixels_per_unit", 32))
        if a["kind"] == "tileset":
            ppu = a["width"]
        return unity.build_files(a["name"], kind, img, rects, ppu, animations=anim_list,
                                 default_animation=default, tile_masks=masks, existing_guids=existing_guids)

    def export_unitypackage(self, aid: str) -> bytes:
        files, _ = self.unity_files(aid)
        return unity.write_unitypackage(files)

    def send_to_unity(self, aid: str, project: str | None = None) -> list[str]:
        project = paths.to_local_path(project or self.settings.get("unity_project") or "")
        if not project:
            raise ValueError("Choose your Unity project folder in Settings first.")
        a = self.lib.load(aid)
        guids = unity.read_existing_guids(project, a["name"])
        files, _ = self.unity_files(aid, existing_guids=guids)
        return unity.write_into_project(files, project)

    def export_sheet(self, aid: str) -> tuple[bytes, str]:
        a = self.lib.load(aid)
        img, rects, anim_list, _ = self._sheet_for(a)
        return sheet.png_bytes(img), json.dumps({"frames": rects, "animations": anim_list}, indent=2)

    def export_gif(self, aid: str, preset: str | None = None) -> bytes:
        a = self.lib.load(aid)
        if preset and preset in a["animations"]:
            info = a["animations"][preset]
            frames = [self.lib.image(aid, f) for f in info["frames"]]
            return sheet.animated_gif(frames, info["fps"])
        return sheet.animated_gif([self.lib.image(aid, "sprite.png")], 1)


# ---------------------------------------------------------------------------
# Background jobs (so the window stays responsive while the AI works)
# ---------------------------------------------------------------------------

def _blend_lower(guide: Image.Image, painted: Image.Image, top: int, height: int,
                 start: float = 0.50, band: float = 0.10) -> Image.Image:
    import numpy as np
    g = np.asarray(guide.convert("RGBA")).astype(np.float32)
    p = np.asarray(painted.convert("RGBA")).astype(np.float32)
    y = np.arange(g.shape[0], dtype=np.float32)[:, None, None]
    y0 = top + height * start
    w = np.clip((y - y0) / max(1.0, height * band), 0, 1)  # 0 = keep original, 1 = repaint
    out = g * (1 - w) + p * w
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), "RGBA")


class JobCancelled(Exception):
    pass


class Jobs:
    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.jobs: dict[str, dict] = {}
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, label: str, fn, *args, **kwargs) -> str:
        jid = uuid.uuid4().hex[:10]
        self.jobs[jid] = {"id": jid, "label": label, "status": "waiting", "progress": 0.0,
                          "message": "Waiting…", "result": None, "error": None,
                          "started": time.time()}
        self.q.put((jid, fn, args, kwargs))
        return jid

    def _worker(self):
        while True:
            jid, fn, args, kwargs = self.q.get()
            j = self.jobs[jid]
            j["status"] = "running"
            from . import engine as _engine
            _engine.STOP.clear()

            def progress(f, m, j=j):
                if j.get("cancel"):
                    raise JobCancelled()
                j["progress"], j["message"] = float(f), m
            try:
                j["result"] = fn(*args, progress=progress, **kwargs)
                j["status"] = "done"
                j["progress"] = 1.0
            except JobCancelled:
                j["status"] = "failed"
                j["error"] = "Stopped."
            except Exception as e:
                if type(e).__name__ == "Stopped":
                    j["status"], j["error"] = "failed", "Stopped."
                else:
                    j["status"] = "failed"
                    j["error"] = friendly_error(e)
                    j["detail"] = traceback.format_exc()
                _free_memory()
            j["finished"] = time.time()

    def cancel(self, jid: str):
        """Stop a job: mid-picture if the AI is drawing, else at its next step."""
        self.jobs[jid]["cancel"] = True
        from . import engine as _engine
        _engine.STOP.set()

    def get(self, jid: str) -> dict:
        j = dict(self.jobs[jid])
        j.pop("detail", None) if j["status"] != "failed" else None
        return j


def _free_memory():
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def friendly_error(e: Exception) -> str:
    s = f"{type(e).__name__}: {e}"
    if "out of memory" in s.lower():
        return ("The graphics card ran out of memory. Close games or other heavy programs "
                "and try again.")
    if isinstance(e, ValueError):
        return str(e)
    return "Something went wrong: " + s
