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
    # one extra colour is spent on the plain background, which is removed later
    n = colors + 1 if (transparent and palette is None) else colors
    if transparent and palette is not None:
        bg = _border_color(np.asarray(raw.convert("RGB")).astype(np.float32))
        palette = list(palette) + [tuple(int(v) for v in bg)]
    small = block_downscale(raw, width, height, colors=n, palette=palette)
    if transparent:
        small = remove_background(small)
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
