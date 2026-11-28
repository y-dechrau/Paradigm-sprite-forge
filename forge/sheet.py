"""Sprite sheets and animated previews."""
from __future__ import annotations

import io
import json
import math

from PIL import Image


def build_sheet(animations: dict[str, list[Image.Image]], columns: int | None = None):
    """Pack animations into one sheet: one row per animation, frames left to right.

    Returns (sheet image, layout) where layout lists every frame's rectangle
    (x, y measured from the top-left, like most tools other than Unity).
    """
    if not animations:
        raise ValueError("nothing to pack")
    fw, fh = next(iter(animations.values()))[0].size
    cols = columns or max(len(f) for f in animations.values())
    rows = sum(math.ceil(len(f) / cols) for f in animations.values())
    sheet = Image.new("RGBA", (cols * fw, rows * fh), (0, 0, 0, 0))
    layout = {"frame_width": fw, "frame_height": fh, "columns": cols, "animations": {}}
    r = 0
    for name, frames in animations.items():
        rects = []
        for i, fr in enumerate(frames):
            x, y = (i % cols) * fw, (r + i // cols) * fh
            sheet.alpha_composite(fr.convert("RGBA").resize((fw, fh), Image.Resampling.NEAREST)
                                  if fr.size != (fw, fh) else fr.convert("RGBA"), (x, y))
            rects.append({"name": f"{name}_{i}", "x": x, "y": y, "w": fw, "h": fh})
        layout["animations"][name] = rects
        r += math.ceil(len(frames) / cols)
    return sheet, layout


def layout_json(layout: dict, fps: dict[str, int] | None = None, loop: dict[str, bool] | None = None) -> str:
    data = dict(layout)
    if fps:
        data["fps"] = fps
    if loop:
        data["loop"] = loop
    return json.dumps(data, indent=2)


def animated_gif(frames: list[Image.Image], fps: int, scale: int = 4) -> bytes:
    """A looping GIF with a see-through background (for sharing or quick looks)."""
    big = [f.convert("RGBA").resize((f.width * scale, f.height * scale), Image.Resampling.NEAREST)
           for f in frames]
    pal_frames = []
    for f in big:
        alpha = f.getchannel("A")
        p = f.convert("RGB").quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        mask = alpha.point(lambda a: 255 if a < 128 else 0)
        p.paste(255, mask=mask)
        pal_frames.append(p)
    buf = io.BytesIO()
    pal_frames[0].save(buf, "GIF", save_all=True, append_images=pal_frames[1:],
                       duration=max(20, int(1000 / max(1, fps))), loop=0,
                       transparency=255, disposal=2)
    return buf.getvalue()


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()
