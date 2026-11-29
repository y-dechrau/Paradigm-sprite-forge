"""Turn big AI pictures into clean pixel-art sprites.

Everything here is plain image maths (Pillow + NumPy). No AI and no graphics
card are needed, so these functions are fast and fully testable.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Palettes
# ---------------------------------------------------------------------------

def palette_from_image(img: Image.Image, colors: int) -> list[tuple[int, int, int]]:
    """Pick the `colors` most representative colours of the opaque pixels."""
    rgba = np.asarray(img.convert("RGBA"))
    px = rgba[rgba[..., 3] > 127][:, :3]
    if len(px) == 0:
        return [(0, 0, 0)]
    strip = Image.fromarray(px.reshape(1, -1, 3).astype(np.uint8), "RGB")
    q = strip.quantize(colors=max(1, min(256, colors)), method=Image.Quantize.MEDIANCUT)
    pal = q.getpalette()[: 3 * colors]
    used = sorted(set(np.asarray(q).ravel().tolist()))
    return [tuple(pal[3 * i: 3 * i + 3]) for i in used]


def _nearest_index(rgb: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Index of the nearest palette colour for every pixel (perceptual-ish weights)."""
    w = np.array([0.30, 0.59, 0.11], dtype=np.float32) * 3
    diff = rgb[..., None, :].astype(np.float32) - palette[None, None, :, :].astype(np.float32)
    dist = (diff * diff * w).sum(-1)
    return dist.argmin(-1)


def apply_palette(img: Image.Image, palette) -> Image.Image:
    """Snap every opaque pixel to the closest colour in `palette`."""
    rgba = np.asarray(img.convert("RGBA")).copy()
    pal = np.asarray(palette, dtype=np.uint8).reshape(-1, 3)
    idx = _nearest_index(rgba[..., :3], pal)
    rgba[..., :3] = pal[idx]
    return Image.fromarray(rgba, "RGBA")


# ---------------------------------------------------------------------------
# Downscaling
# ---------------------------------------------------------------------------

def block_downscale(img: Image.Image, width: int, height: int, colors: int = 16,
                    palette=None) -> Image.Image:
    """Shrink a large image to `width` x `height` pixels, pixel-art style.

    Each output pixel takes the most common palette colour of the block it
    covers (instead of a blurry average), which keeps outlines crisp.
    Works for RGB or RGBA input; transparency is decided by majority too.
    """
    f = max(1, round(max(img.width / width, img.height / height)))
    big = img.convert("RGBA").resize((width * f, height * f), Image.Resampling.LANCZOS)
    arr = np.asarray(big)
    if palette is None:
        palette = palette_from_image(big, colors)
    pal = np.asarray(palette, dtype=np.uint8).reshape(-1, 3)
    idx = _nearest_index(arr[..., :3], pal)
    alpha = arr[..., 3] > 127
    k = len(pal)
    idx = np.where(alpha, idx, k)  # k = transparent
    blocks = idx.reshape(height, f, width, f).transpose(0, 2, 1, 3).reshape(height, width, f * f)
    counts = np.stack([(blocks == c).sum(-1) for c in range(k + 1)], axis=0)
    best = counts.argmax(0)
    out = np.zeros((height, width, 4), dtype=np.uint8)
    solid = best < k
    out[solid, :3] = pal[best[solid]]
    out[solid, 3] = 255
    return Image.fromarray(out, "RGBA")


# ---------------------------------------------------------------------------
# Background removal
# ---------------------------------------------------------------------------

def _border_color(rgb: np.ndarray) -> np.ndarray:
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    return np.median(border, axis=0)


def remove_background(img: Image.Image, tolerance: float = 48.0) -> Image.Image:
    """Make the plain background see-through.

    The AI is asked to draw on a plain flat background. We find that colour
    from the picture's edges, then flood-fill inwards from every edge pixel
    that is close to it. Colours inside the character that happen to match
    are kept, because the fill can't reach them.
    """
    rgba = np.asarray(img.convert("RGBA")).copy()
    rgb = rgba[..., :3].astype(np.float32)
    bg = _border_color(rgb)
    close = np.sqrt(((rgb - bg) ** 2).sum(-1)) < tolerance
    close &= rgba[..., 3] > 0
    h, w = close.shape
    seen = np.zeros_like(close)
    q: deque = deque()
    for x in range(w):
        for y in (0, h - 1):
            if close[y, x] and not seen[y, x]:
                seen[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if close[y, x] and not seen[y, x]:
                seen[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and close[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                q.append((ny, nx))
    rgba[seen, 3] = 0
    return Image.fromarray(rgba, "RGBA")


def background_mask(img: Image.Image, tolerance: float = 40.0, edge: float = 10.0,
                    work: int = 512) -> Image.Image:
    """Find the plain background on the big AI picture, before shrinking.

    Shrinking first blends a white robe's thin outline away, so a white
    character on a white background used to lose parts of itself. Here the
    fill only crosses pixels that are both close to the background colour
    AND part of a flat area (tiny change to their neighbours), so it stops
    at even a faint outline. Returns an L mask, 255 = background."""
    rgb_full = img.convert("RGB")
    s = min(1.0, work / max(rgb_full.size))
    small = rgb_full.resize((max(1, int(rgb_full.width * s)), max(1, int(rgb_full.height * s))),
                            Image.Resampling.BILINEAR) if s < 1 else rgb_full
    rgb = np.asarray(small).astype(np.float32)
    bg = _border_color(rgb)
    close = np.sqrt(((rgb - bg) ** 2).sum(-1)) < tolerance
    # largest colour step to the 4 neighbours
    step = np.zeros(close.shape, dtype=np.float32)
    d = np.abs(rgb[1:] - rgb[:-1]).max(-1)
    step[1:] = np.maximum(step[1:], d)
    step[:-1] = np.maximum(step[:-1], d)
    d = np.abs(rgb[:, 1:] - rgb[:, :-1]).max(-1)
    step[:, 1:] = np.maximum(step[:, 1:], d)
    step[:, :-1] = np.maximum(step[:, :-1], d)
    flat = close & (step < edge)
    seen = np.zeros_like(flat)
    seen[0], seen[-1], seen[:, 0], seen[:, -1] = flat[0], flat[-1], flat[:, 0], flat[:, -1]
    while True:  # grow the fill one pixel at a time (fast in NumPy)
        grow = seen.copy()
        grow[1:] |= seen[:-1]
        grow[:-1] |= seen[1:]
        grow[:, 1:] |= seen[:, :-1]
        grow[:, :-1] |= seen[:, 1:]
        grow &= flat
        if (grow == seen).all():
            break
        seen = grow
    # eat the soft fringe: one more step into background-coloured pixels
    fringe = seen.copy()
    fringe[1:] |= seen[:-1]
    fringe[:-1] |= seen[1:]
    fringe[:, 1:] |= seen[:, :-1]
    fringe[:, :-1] |= seen[:, 1:]
    seen = seen | (fringe & close)
    if seen.mean() < 0.15:
        # the background was too noisy for the careful fill: use the plain one
        seen = np.asarray(remove_background(small, tolerance))[..., 3] == 0
    mask = Image.fromarray((seen * 255).astype(np.uint8), "L")
    return mask.resize(rgb_full.size, Image.Resampling.NEAREST) if s < 1 else mask


def remove_specks(img: Image.Image, min_size: int = 3, keep_ratio: float = 0.08) -> Image.Image:
    """Delete floating islands of pixels left over from the background:
    anything smaller than `min_size` pixels or than `keep_ratio` of the main
    body (so a sword held slightly apart survives, stray blobs don't)."""
    rgba = np.asarray(img.convert("RGBA")).copy()
    solid = rgba[..., 3] > 0
    h, w = solid.shape
    label = np.zeros((h, w), dtype=np.int32)
    sizes = [0]
    cur = 0
    for y in range(h):
        for x in range(w):
            if solid[y, x] and not label[y, x]:
                cur += 1
                n = 0
                q = deque([(y, x)])
                label[y, x] = cur
                while q:
                    cy, cx = q.popleft()
                    n += 1
                    for ny in (cy - 1, cy, cy + 1):
                        for nx in (cx - 1, cx, cx + 1):
                            if 0 <= ny < h and 0 <= nx < w and solid[ny, nx] and not label[ny, nx]:
                                label[ny, nx] = cur
                                q.append((ny, nx))
                sizes.append(n)
    if cur == 0:
        return img
    biggest = max(sizes)
    for i, n in enumerate(sizes):
        if i and n < biggest and (n < min_size or n < biggest * keep_ratio):
            rgba[label == i, 3] = 0
    return Image.fromarray(rgba, "RGBA")


# ---------------------------------------------------------------------------
# Finishing touches
# ---------------------------------------------------------------------------

def add_outline(img: Image.Image, color=(20, 16, 24)) -> Image.Image:
    """Draw a 1-pixel outline around the sprite (outside the opaque pixels)."""
    rgba = np.asarray(img.convert("RGBA")).copy()
    solid = rgba[..., 3] > 0
    grow = solid.copy()
    grow[1:] |= solid[:-1]
    grow[:-1] |= solid[1:]
    grow[:, 1:] |= solid[:, :-1]
    grow[:, :-1] |= solid[:, 1:]
    ring = grow & ~solid
    rgba[ring, :3] = color
    rgba[ring, 3] = 255
    return Image.fromarray(rgba, "RGBA")


def bbox(img: Image.Image):
    return img.getchannel("A").getbbox()


def place_on_canvas(img: Image.Image, width: int, height: int, anchor: str = "bottom",
                    margin: int = 0) -> Image.Image:
    """Centre the sprite on a fixed-size transparent canvas.

    anchor="bottom" stands the character on the bottom edge (feet line up
    across animation frames); anchor="center" centres it (items, icons).
    """
    box = bbox(img)
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if box is None:
        return canvas
    part = img.crop(box)
    if part.width > width - 2 * margin or part.height > height - 2 * margin:
        s = min((width - 2 * margin) / part.width, (height - 2 * margin) / part.height)
        part = part.resize((max(1, int(part.width * s)), max(1, int(part.height * s))),
                           Image.Resampling.NEAREST)
    x = (width - part.width) // 2
    y = height - margin - part.height if anchor == "bottom" else (height - part.height) // 2
    canvas.alpha_composite(part, (x, y))
    return canvas


def make_sprite(raw: Image.Image, width: int, height: int, colors: int = 16,
                palette=None, transparent: bool = True, outline: bool = False,
                anchor: str = "bottom") -> Image.Image:
    """The full clean-up recipe: AI picture in, game-ready sprite out."""
    if transparent:
        # cut the background out on the big picture first (keeps pale colours)
        cut = raw.convert("RGBA")
        cut.putalpha(Image.eval(background_mask(raw), lambda v: 255 - v))
        if cut.getchannel("A").getbbox() is None:  # nothing left: fall back
            cut = raw
        raw = cut
    small = block_downscale(raw, width, height, colors=colors, palette=palette)
    if transparent:
        if raw.mode != "RGBA" or raw.getchannel("A").getextrema()[0] == 255:
            small = remove_background(small)  # the fallback path
        small = remove_specks(small)
        small = place_on_canvas(small, width, height, anchor=anchor, margin=1 if outline else 0)
        if outline:
            small = add_outline(small)
    return small


def _likeness(a: np.ndarray, b: np.ndarray) -> float:
    """How different two same-size RGBA sprites look (lower = more alike)."""
    sa, sb = a[..., 3] > 0, b[..., 3] > 0
    union = sa | sb
    if not union.any():
        return 0.0
    shape = (sa ^ sb).sum() / union.sum()
    both = sa & sb
    colour = 0.0
    if both.any():
        colour = np.abs(a[both, :3].astype(np.float32) - b[both, :3].astype(np.float32)).mean() / 255
    return float(shape + colour)


def match_facing(frame: Image.Image, anchor: Image.Image) -> Image.Image:
    """Mirror `frame` if its mirror image looks more like `anchor`.

    The AI sometimes draws a walk frame facing the other way; flipping it
    back keeps the whole animation walking in one direction."""
    a = np.asarray(anchor.convert("RGBA"))
    f = np.asarray(frame.convert("RGBA"))
    flipped = f[:, ::-1]
    if a.shape != f.shape:
        return frame
    return Image.fromarray(np.ascontiguousarray(flipped), "RGBA") if _likeness(flipped, a) < _likeness(f, a) else frame


# ---------------------------------------------------------------------------
# Painted sprites: smooth, full colour, no palette
# ---------------------------------------------------------------------------

def _remove_ground_shadow(rgba: np.ndarray) -> np.ndarray:
    """The AI often draws a soft grey shadow under the feet. Clear pale, grey
    pixels in the lowest fifth of the figure that touch the cleared background."""
    solid = rgba[..., 3] > 0
    rows = np.where(solid.any(1))[0]
    if len(rows) == 0:
        return rgba
    top, bottom = rows[0], rows[-1]
    start = int(bottom - (bottom - top) * 0.2)
    rgb = rgba[..., :3].astype(np.int32)
    grey = (rgb.max(-1) - rgb.min(-1) < 28) & (rgb.mean(-1) > 120)
    cand = solid & grey
    cand[:start] = False
    h, w = cand.shape
    seen = np.zeros_like(cand)
    q: deque = deque()
    for y in range(start, h):
        for x in range(w):
            if cand[y, x] and ((x > 0 and not solid[y, x - 1]) or (x < w - 1 and not solid[y, x + 1])
                               or (y < h - 1 and not solid[y + 1, x])):
                seen[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if start <= ny < h and 0 <= nx < w and cand[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                q.append((ny, nx))
    rgba[seen, 3] = 0
    return rgba


def _components(mask: np.ndarray):
    """Label 8-connected regions; returns (labels, sizes, boxes)."""
    h, w = mask.shape
    label = np.zeros((h, w), dtype=np.int32)
    sizes, boxes = [0], [None]
    cur = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if label[y0, x0]:
            continue
        cur += 1
        label[y0, x0] = cur
        q = deque([(y0, x0)])
        n, t, b, l, r = 0, y0, y0, x0, x0
        while q:
            y, x = q.popleft()
            n += 1
            t, b, l, r = min(t, y), max(b, y), min(l, x), max(r, x)
            for ny in (y - 1, y, y + 1):
                for nx in (x - 1, x, x + 1):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not label[ny, nx]:
                        label[ny, nx] = cur
                        q.append((ny, nx))
        sizes.append(n)
        boxes.append((t, b, l, r))
    return label, sizes, boxes


def _cut_light_background(rgba: np.ndarray) -> np.ndarray:
    """Painted pictures sit on white that is often shaded grey towards the
    edges. Clear every pale, colourless pixel reachable from the picture's
    edge, then any enclosed pale, flat patch (white seen between an arm and a
    bow, say). Textured pale areas (white fur, silver) are kept."""
    rgb = rgba[..., :3].astype(np.int32)
    bright = rgb.mean(-1)
    pale = (bright > 150) & (rgb.max(-1) - rgb.min(-1) < 34)
    h, w = pale.shape
    seen = np.zeros_like(pale)
    q: deque = deque()
    for x in range(w):
        for y in (0, h - 1):
            if pale[y, x] and not seen[y, x]:
                seen[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if pale[y, x] and not seen[y, x]:
                seen[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and pale[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                q.append((ny, nx))
    # the background's own brightness: enclosed patches must match it and be flat
    bg = bright[seen].mean() if seen.any() else 250.0
    rest = pale & ~seen & (np.abs(bright - bg) < 22)
    label, sizes, _ = _components(rest)
    for i in range(1, len(sizes)):
        if sizes[i] >= max(60, h * w // 2000):
            part = label == i
            if bright[part].std() < 7:
                seen |= part
    rgba[seen, 3] = 0
    return rgba


def _main_figure(rgba: np.ndarray) -> np.ndarray:
    """Keep the main figure and what it holds; drop extra figures drawn beside
    it (the AI sometimes draws a sheet of several)."""
    solid = rgba[..., 3] > 0
    label, sizes, boxes = _components(solid)
    if len(sizes) <= 2:
        return rgba
    main = int(np.argmax(sizes))
    t, b, l, r = boxes[main]
    for i in range(1, len(sizes)):
        if i == main:
            continue
        ti, bi, li, ri = boxes[i]
        overlaps = not (ri < l or li > r or bi < t or ti > b)
        if not overlaps or sizes[i] > sizes[main] * 0.35 and not (li >= l and ri <= r):
            rgba[label == i, 3] = 0
    return rgba


def _resize_premultiplied(img: Image.Image, width: int, height: int) -> Image.Image:
    """Smooth resize that keeps edges free of dark or white fringes."""
    a = np.asarray(img.convert("RGBA")).astype(np.float32) / 255.0
    pm = np.dstack([a[..., :3] * a[..., 3:4], a[..., 3:4]])
    big = Image.fromarray((pm * 255 + 0.5).astype(np.uint8), "RGBA")
    small = np.asarray(big.resize((width, height), Image.Resampling.LANCZOS)).astype(np.float32) / 255.0
    alpha = small[..., 3:4]
    rgb = np.where(alpha > 1e-3, small[..., :3] / np.maximum(alpha, 1e-3), 0)
    out = np.dstack([np.clip(rgb, 0, 1), alpha]) * 255 + 0.5
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def make_painted(raw: Image.Image, width: int, height: int, anchor: str = "bottom",
                 outline: bool = False, transparent: bool = True, work: int = 512) -> Image.Image:
    """Painted-style recipe: the AI picture keeps its full colour and shading.
    The plain background is cut away at a working size, the edge that mixed
    with the background is shaved off, and the figure is scaled smoothly to
    fill the canvas (feet on the bottom edge for characters)."""
    if not transparent:
        return raw.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
    img = raw.convert("RGBA")
    if max(img.size) > work:
        s = work / max(img.size)
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.Resampling.LANCZOS)
    rgba = _cut_light_background(np.asarray(img).copy())
    # the AI sometimes paints a grey or tinted studio backdrop instead of
    # white: also clear any flat area joined to the picture's edge
    flat_bg = np.asarray(background_mask(img.convert("RGB"), tolerance=30, edge=8)) > 0
    if flat_bg.mean() < 0.95:
        rgba[flat_bg, 3] = 0
        # backdrop trapped in pockets (between the robe and a staff, say):
        # enclosed, flat patches of the same colour as the removed backdrop
        if flat_bg.any():
            rgb = np.asarray(img.convert("RGB")).astype(np.int32)
            bgc = np.median(rgb[flat_bg], axis=0)
            near = (np.abs(rgb - bgc).max(-1) <= 12) & (rgba[..., 3] > 0)
            label, sizes, _ = _components(near)
            for i in range(1, len(sizes)):
                if sizes[i] >= 30:
                    part = label == i
                    if rgb[part].std(0).max() < 6:
                        rgba[part, 3] = 0
    if anchor == "bottom":
        rgba = _remove_ground_shadow(rgba)
    rgba = _main_figure(rgba)
    rgba = np.asarray(remove_specks(Image.fromarray(rgba, "RGBA"), min_size=12, keep_ratio=0.03)).copy()
    solid = rgba[..., 3] > 0
    inner = solid.copy()
    inner[1:] &= solid[:-1]
    inner[:-1] &= solid[1:]
    inner[:, 1:] &= solid[:, :-1]
    inner[:, :-1] &= solid[:, 1:]
    rgba[..., 3] = np.where(inner, 255, 0).astype(np.uint8)
    cut = Image.fromarray(rgba, "RGBA")
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    box = bbox(cut)
    if box is None:
        return canvas
    part = cut.crop(box)
    margin = 2 if outline else 1
    s = min((width - 2 * margin) / part.width, (height - margin - (margin if anchor != "bottom" else 0)) / part.height)
    nw, nh = max(1, round(part.width * s)), max(1, round(part.height * s))
    part = _resize_premultiplied(part, nw, nh)
    x = (width - nw) // 2
    y = height - nh if anchor == "bottom" else (height - nh) // 2
    canvas.alpha_composite(part, (x, max(0, y)))
    if outline:
        a = np.asarray(canvas).copy()
        al = a[..., 3].astype(np.float32)
        grow = al.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            grow = np.maximum(grow, np.roll(np.roll(al, dy, 0), dx, 1))
        ring = Image.new("RGBA", canvas.size, (20, 16, 24, 0))
        ra = np.asarray(ring).copy()
        ra[..., 3] = grow.astype(np.uint8)
        under = Image.fromarray(ra, "RGBA")
        under.alpha_composite(canvas)
        canvas = under
    return canvas


def side_on_score(img: Image.Image) -> float:
    """How side-on (profile) a character looks: 0 = facing the viewer.

    Looks only at the head, where it matters most: a face seen from the
    front is a mirror image of itself, a profile isn't (nose one side, hair
    the other). Thin upright things like a staff are ignored."""
    a = np.asarray(img.convert("RGBA")).astype(np.float32)
    solid = a[..., 3] > 0
    rows = np.where(solid.any(1))[0]
    if len(rows) < 4:
        return 0.0
    top, bottom = rows[0], rows[-1] + 1
    band = solid[top:top + max(3, int((bottom - top) * 0.22))].copy()
    # drop thin vertical strokes (staffs, spears): keep runs of >= 3 pixels
    wide = band.copy()
    wide[:, 1:-1] = band[:, :-2] & band[:, 1:-1] & band[:, 2:]
    grow = wide.copy()
    grow[:, 1:] |= wide[:, :-1]
    grow[:, :-1] |= wide[:, 1:]
    band &= grow
    cols = np.where(band.any(0))[0]
    if len(cols) < 3:
        return 0.0
    x0, x1 = cols[0], cols[-1] + 1
    m = band[:, x0:x1]
    rgb = a[top:top + band.shape[0], x0:x1, :3]
    fm, frgb = m[:, ::-1], rgb[:, ::-1]
    union = m | fm
    shape = (m ^ fm).sum() / max(1, union.sum())
    both = m & fm
    colour = (np.abs(rgb[both] - frgb[both]).mean() / 255) if both.any() else 0.0
    return float(shape + colour)


def draft_problem(raw: Image.Image, sprite: Image.Image) -> str:
    """Why a freshly drawn character can't be used, or "" when it's fine."""
    fg = np.asarray(background_mask(raw)) == 0
    h, w = fg.shape
    if fg.mean() > 0.85:
        return "background not removed"
    bottom = fg[int(h * 0.985):]
    if bottom.mean() > 0.04:
        return "feet cut off"
    if fg[:, :int(w * 0.01)].mean() > 0.08 or fg[:, int(w * 0.99):].mean() > 0.08 or fg[:int(h * 0.01)].mean() > 0.08:
        return "cut off at the edge"
    a = np.asarray(sprite.convert("RGBA"))[..., 3] > 0
    if a.mean() > 0.9:
        return "background not removed"
    edges = [a[0].mean(), a[-1].mean(), a[:, 0].mean(), a[:, -1].mean()]
    if sum(e > 0.3 for e in edges) >= 3:
        return "background not removed"
    return ""


def match_colours(img: Image.Image, target: Image.Image) -> Image.Image:
    """Shift img's colours (mean and spread per channel, opaque pixels only)
    to match target's, so a repainted frame keeps the original's colours."""
    a = np.asarray(img.convert("RGBA")).astype(np.float32)
    b = np.asarray(target.convert("RGBA")).astype(np.float32)
    ma, mb = a[..., 3] > 0, b[..., 3] > 0
    if ma.sum() < 4 or mb.sum() < 4:
        return img
    for c in range(3):
        xa, xb = a[..., c][ma], b[..., c][mb]
        sa, sb = xa.std() + 1e-3, xb.std() + 1e-3
        a[..., c][ma] = (xa - xa.mean()) * min(2.0, sb / sa) + xb.mean()
    return Image.fromarray(a.clip(0, 255).astype(np.uint8), "RGBA")


def split_figures(sheet: Image.Image, work: int = 768) -> list[tuple[Image.Image, float]]:
    """Cut the separate figures out of a character turnaround sheet.

    Returns (crop of the original picture, narrowness) for each figure, left
    to right. Lone props (a staff standing on its own) and small bits are
    left out. Narrow figures are usually the side views: a body seen from the
    side is much slimmer than from the front."""
    s = min(1.0, work / max(sheet.size))
    small = sheet.convert("RGB").resize((max(1, int(sheet.width * s)), max(1, int(sheet.height * s))),
                                        Image.Resampling.BILINEAR)
    fg = np.asarray(background_mask(small)) == 0
    # close tiny gaps so one figure stays one piece
    g = fg.copy()
    for _ in range(2):
        g2 = g.copy()
        g2[1:] |= g[:-1]; g2[:-1] |= g[1:]; g2[:, 1:] |= g[:, :-1]; g2[:, :-1] |= g[:, 1:]
        g = g2
    label, sizes, boxes = _components(g)
    h, w = g.shape
    out = []
    for i in range(1, len(sizes)):
        t, b, l, r = boxes[i]
        bh, bw = b - t + 1, r - l + 1
        if bh < h * 0.35 or sizes[i] < h * w * 0.01:
            continue  # a scrap, not a figure
        if bw / bh < 0.16:
            continue  # a staff or spear standing on its own
        part = label[t:b + 1, l:r + 1] == i
        rows = part[int(bh * 0.25):int(bh * 0.6)]  # chest to hips
        width = np.median(rows.sum(1)) if rows.size else bw
        pad = 6
        box = (max(0, int((l - pad) / s)), max(0, int((t - pad) / s)),
               min(sheet.width, int((r + 1 + pad) / s)), min(sheet.height, int((b + 1 + pad) / s)))
        narrow = float(bh / max(1.0, width))
        if narrow > 5.0 or bw / bh > 0.75:
            continue  # a banner/staff with bits attached, or two figures stuck together
        out.append((l, sheet.crop(box), narrow))
    out.sort(key=lambda x: x[0])
    return [(c, n) for _, c, n in out]


def upscale(img: Image.Image, factor: int) -> Image.Image:
    """Make a sprite bigger without blurring (for previews and references)."""
    return img.resize((img.width * factor, img.height * factor), Image.Resampling.NEAREST)


def is_seamless(img: Image.Image, tolerance: float = 0.0) -> bool:
    """True when opposite edges continue each other (used by tests)."""
    a = np.asarray(img.convert("RGB")).astype(np.int32)
    tiled = np.tile(a, (2, 2, 1))
    h, w = a.shape[:2]
    # compare the seam rows/cols to their neighbours' typical difference
    seam_x = np.abs(tiled[:, w - 1] - tiled[:, w]).mean()
    seam_y = np.abs(tiled[h - 1] - tiled[h]).mean()
    inner_x = np.abs(a[:, :-1] - a[:, 1:]).mean()
    inner_y = np.abs(a[:-1] - a[1:]).mean()
    return seam_x <= inner_x * (1 + tolerance) + 1e-6 and seam_y <= inner_y * (1 + tolerance) + 1e-6
