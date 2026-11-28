"""Tilesets whose tiles join up perfectly.

The AI paints two seamless ground textures (say grass and dirt). This module
then cuts the standard 47-tile "blob" set out of them: every combination of
neighbours a painted tile can have, so paths, lakes and islands always
connect with no visible seams. Unity's Rule Tile can pick the right tile
automatically (the Unity export sets that up).

Why the edges always match: each tile's shape is computed from its 3x3
neighbourhood with a blur that never reaches further than one tile, plus a
wobble pattern that repeats exactly once per tile. Two neighbouring tiles
therefore compute identical pixels along the edge they share.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

# Neighbour bits, clockwise from the top: N, NE, E, SE, S, SW, W, NW
N, NE, E, SE, S, SW, W, NW = (1 << i for i in range(8))
OFFSETS = {N: (0, -1), NE: (1, -1), E: (1, 0), SE: (1, 1),
           S: (0, 1), SW: (-1, 1), W: (-1, 0), NW: (-1, -1)}


def normalise(mask: int) -> int:
    """Drop corner bits that don't matter (a corner only counts when both
    sides next to it are also painted). This is what makes 256 cases into 47."""
    if not (mask & N and mask & E):
        mask &= ~NE
    if not (mask & S and mask & E):
        mask &= ~SE
    if not (mask & S and mask & W):
        mask &= ~SW
    if not (mask & N and mask & W):
        mask &= ~NW
    return mask


BLOB_MASKS: list[int] = sorted({normalise(m) for m in range(256)})
assert len(BLOB_MASKS) == 47


def _value_noise(size: int, cells: int, seed: int) -> np.ndarray:
    """Smooth random pattern in [-1, 1] that repeats exactly every `size` pixels."""
    rng = np.random.default_rng(seed)
    grid = rng.uniform(-1, 1, (cells, cells))
    coords = (np.arange(size) + 0.5) * cells / size
    i0 = np.floor(coords).astype(int) % cells
    i1 = (i0 + 1) % cells
    t = coords - np.floor(coords)
    t = t * t * (3 - 2 * t)
    rows = grid[i0][:, i0] * (1 - t)[None, :] + grid[i0][:, i1] * t[None, :]
    rows2 = grid[i1][:, i0] * (1 - t)[None, :] + grid[i1][:, i1] * t[None, :]
    return rows * (1 - t)[:, None] + rows2 * t[:, None]


def _periodic_noise_1d(size: int, seed: int, amp: float) -> np.ndarray:
    """A wobbly line offset for every pixel position, repeating every `size`."""
    rng = np.random.default_rng(seed)
    x = (np.arange(size) + 0.5) / size * 2 * np.pi
    out = np.zeros(size)
    for k, w in ((1, 1.0), (2, 0.6), (3, 0.35)):
        out += w * np.sin(k * x + rng.uniform(0, 2 * np.pi))
    return out / 1.95 * amp


def tile_shape(mask: int, size: int, roughness: float = 0.35, seed: int = 7,
               margin: float = 0.22) -> np.ndarray:
    """Boolean `size` x `size` array: True where the painted terrain shows.

    The tile is split into four corners. Each corner's look depends only on
    the two side neighbours next to it and the diagonal neighbour, and all
    shorelines use wobble patterns that repeat once per tile, so a shore
    leaving one tile enters the next at exactly the same pixel.
    `margin` is how far (as a share of the tile) a shore sits inside the tile.
    """
    m = margin * size
    amp = min(m * 0.8, roughness * m)
    nv = _periodic_noise_1d(size, seed, amp)       # wobble of up/down shores, by y
    nh = _periodic_noise_1d(size, seed + 101, amp)  # wobble of left/right shores, by x
    R = m * 0.6
    c = np.arange(size) + 0.5
    X, Y = np.meshgrid(c, c)
    # how far a pixel is inside each possible shore (positive = inside the land)
    d_left = X - (m + nv[np.arange(size)][:, None])
    d_right = (size - m + nv[np.arange(size)][:, None]) - X
    d_top = Y - (m + nh[np.arange(size)][None, :])
    d_bottom = (size - m + nh[np.arange(size)][None, :]) - Y
    out = np.ones((size, size), dtype=bool)
    half = size / 2
    quads = (  # (x region, y region, vertical nb, horizontal nb, diagonal, dx, dy)
        (X < half, Y < half, N, W, NW, d_left, d_top),
        (X >= half, Y < half, N, E, NE, d_right, d_top),
        (X < half, Y >= half, S, W, SW, d_left, d_bottom),
        (X >= half, Y >= half, S, E, SE, d_right, d_bottom),
    )
    for qx, qy, vb, hb, db, dx, dy in quads:
        q = qx & qy
        v, h, d = bool(mask & vb), bool(mask & hb), bool(mask & db)
        if v and h and d:
            land = np.ones_like(q)
        elif v and h:  # inner corner: a small rounded bite out of the corner
            bite = (dx < 0) & (dy < 0)
            px, py = dx + R, dy + R
            near_vertex = (dx > -R) & (dy > -R) & (px * px + py * py > R * R) & (px < R) & (py < R)
            land = ~(bite & ~near_vertex)
        elif v:  # shore runs up/down on this side
            land = dx >= 0
        elif h:  # shore runs left/right on this side
            land = dy >= 0
        else:  # outer corner, rounded
            land = (dx >= 0) & (dy >= 0)
            cx, cy = R - dx, R - dy
            land &= ~((cx > 0) & (cy > 0) & (cx * cx + cy * cy > R * R))
        out[q] = land[q]
    return out


def render_tile(mask: int, base: np.ndarray, top: np.ndarray, size: int,
                edge_color=None, seed: int = 7, roughness: float = 0.35) -> Image.Image:
    """Paint one tile: `top` terrain where the shape is, `base` elsewhere,
    with a darker rim along the edge so it reads as pixel art."""
    s = tile_shape(mask, size, roughness=roughness, seed=seed)
    inner = s.copy()
    inner[1:] &= s[:-1]
    inner[:-1] &= s[1:]
    inner[:, 1:] &= s[:, :-1]
    inner[:, :-1] &= s[:, 1:]
    rm = s & ~inner
    out = base.copy()
    out[s] = top[s]
    if edge_color is None:
        edge_color = (top.reshape(-1, top.shape[-1])[:, :3].mean(0) * 0.55).astype(np.uint8)
    out[rm, :3] = edge_color
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def make_blob_tileset(base_tex: Image.Image, top_tex: Image.Image, size: int = 32,
                      seed: int = 7, roughness: float = 0.35, columns: int = 8):
    """Build the 47-tile set. Returns (sheet image, list of tile masks in order).

    Both textures must already be seamless and exactly `size` x `size`.
    Tiles are placed left-to-right, top-to-bottom in BLOB_MASKS order.
    """
    base = np.asarray(base_tex.convert("RGBA").resize((size, size), Image.Resampling.NEAREST))
    top = np.asarray(top_tex.convert("RGBA").resize((size, size), Image.Resampling.NEAREST))
    rows = (len(BLOB_MASKS) + 1 + columns - 1) // columns
    sheet = Image.new("RGBA", (columns * size, rows * size), (0, 0, 0, 0))
    order = list(BLOB_MASKS)
    for i, m in enumerate(order):
        t = render_tile(m, base, top, size, seed=seed, roughness=roughness)
        sheet.paste(t, ((i % columns) * size, (i // columns) * size))
    # last slot: plain base ground, handy for filling large areas
    i = len(order)
    sheet.paste(Image.fromarray(base.astype(np.uint8), "RGBA"), ((i % columns) * size, (i // columns) * size))
    return sheet, order + [-1]


def tile_for_map(grid: np.ndarray) -> np.ndarray:
    """For a 0/1 map of painted cells, return which blob mask each painted
    cell needs (-1 for empty cells). Used for previews and tests; Unity's
    Rule Tile does the same job inside the editor."""
    h, w = grid.shape
    out = np.full((h, w), -1, dtype=np.int32)
    for y in range(h):
        for x in range(w):
            if not grid[y, x]:
                continue
            m = 0
            for bit, (dx, dy) in OFFSETS.items():
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and grid[ny, nx]:
                    m |= bit
            out[y, x] = normalise(m)
    return out


def preview_map(sheet: Image.Image, order: list[int], size: int, grid: np.ndarray,
                columns: int = 8) -> Image.Image:
    """Lay tiles out for a sample map so people can see the set in action."""
    masks = tile_for_map(grid)
    h, w = grid.shape
    out = Image.new("RGBA", (w * size, h * size))
    base_i = order.index(-1)
    for y in range(h):
        for x in range(w):
            m = masks[y, x]
            i = base_i if m < 0 else order.index(int(m))
            tile = sheet.crop(((i % columns) * size, (i // columns) * size,
                               (i % columns + 1) * size, (i // columns + 1) * size))
            out.paste(tile, (x * size, y * size))
    return out


SAMPLE_MAP = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0, 0, 1, 0, 0],
    [0, 1, 1, 1, 1, 0, 1, 1, 1, 0],
    [0, 1, 1, 0, 1, 0, 0, 1, 0, 0],
    [0, 0, 1, 1, 1, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 1, 1, 1, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
], dtype=np.uint8)
