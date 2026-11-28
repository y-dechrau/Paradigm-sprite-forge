"""Animations: pose guides for the AI, plus hand-made effects that need no AI.

Walk, run, attack and jump are drawn by the AI, one frame at a time, by
showing it a stick-figure pose (the format the "openpose" pose guide model
understands) together with the original character so it keeps the same look.

Idle, hurt and death are made directly from the finished sprite with simple
pixel moves, which are instant and keep the character exactly the same.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Preset:
    name: str
    label: str
    frames: int
    fps: int
    loop: bool
    uses_ai: bool
    prompt_hint: str = ""


PRESETS: dict[str, Preset] = {p.name: p for p in [
    Preset("idle", "Idle (breathing)", 4, 6, True, False),
    Preset("walk", "Walk", 8, 10, True, True, "walking, side view, profile facing right"),
    Preset("run", "Run", 8, 12, True, True, "running fast, side view, profile facing right"),
    Preset("attack", "Attack (sword swing)", 6, 12, False, True, "swinging a weapon, attacking, side view, profile facing right"),
    Preset("jump", "Jump", 6, 10, False, True, "jumping, side view, profile facing right"),
    Preset("hurt", "Hurt", 4, 10, False, False),
    Preset("death", "Death", 8, 8, False, False),
]}

# ---------------------------------------------------------------------------
# Pose skeletons (OpenPose COCO-18 layout)
# ---------------------------------------------------------------------------
# index: 0 nose, 1 neck, 2 R shoulder, 3 R elbow, 4 R wrist, 5 L shoulder,
# 6 L elbow, 7 L wrist, 8 R hip, 9 R knee, 10 R ankle, 11 L hip, 12 L knee,
# 13 L ankle, 14 R eye, 15 L eye, 16 R ear, 17 L ear

LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
         (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
          (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
          (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
          (255, 0, 255), (255, 0, 85), (255, 0, 170)]


def _limb(start, angle_deg, length):
    """Point `length` away from `start`, angle measured from straight down,
    positive = towards the way the character faces (right)."""
    a = math.radians(angle_deg)
    return (start[0] + math.sin(a) * length, start[1] + math.cos(a) * length)


def side_pose(hip_y, lean, thigh, knee, arm, elbow, size=1024, scale=1.0,
              head_tilt=0.0):
    """Build 18 keypoints for a side-view figure facing right.

    thigh/knee/arm/elbow are (near, far) angle pairs in degrees.
    """
    H = size * 0.74 * scale
    cx = size / 2
    L_thigh, L_shin = 0.24 * H, 0.23 * H
    L_up, L_fore = 0.16 * H, 0.15 * H
    torso = 0.30 * H
    hip = (cx, hip_y)
    neck = _limb(hip, 180 + lean, torso)
    pts = [None] * 18
    pts[1] = neck
    nose = (neck[0] + 0.07 * H * math.cos(math.radians(head_tilt)),
            neck[1] - 0.09 * H + 0.07 * H * math.sin(math.radians(head_tilt)))
    pts[0] = nose
    pts[15] = (nose[0] - 0.02 * H, nose[1] - 0.025 * H)   # near (left) eye
    pts[17] = (neck[0] - 0.01 * H, nose[1] - 0.02 * H)    # near (left) ear
    sh_far = (neck[0] + 0.015 * H, neck[1] + 0.01 * H)
    sh_near = (neck[0] - 0.015 * H, neck[1] + 0.01 * H)
    # near side = character's left (index 5..7, 11..13); far = right (2..4, 8..10)
    for (s_i, e_i, w_i), shoulder, a, e in (((5, 6, 7), sh_near, arm[0], elbow[0]),
                                           ((2, 3, 4), sh_far, arm[1], elbow[1])):
        el = _limb(shoulder, a, L_up)
        pts[s_i], pts[e_i], pts[w_i] = shoulder, el, _limb(el, a + e, L_fore)
    hip_near = (hip[0] - 0.01 * H, hip[1])
    hip_far = (hip[0] + 0.01 * H, hip[1])
    for (h_i, k_i, a_i), hp, t, k in (((11, 12, 13), hip_near, thigh[0], knee[0]),
                                     ((8, 9, 10), hip_far, thigh[1], knee[1])):
        kn = _limb(hp, t, L_thigh)
        pts[h_i], pts[k_i], pts[a_i] = hp, kn, _limb(kn, t - k, L_shin)
    return pts


def _ground(pts, size):
    """Shift the figure so its lowest foot touches the ground line."""
    ground = size * 0.94
    low = max(p[1] for p in (pts[10], pts[13]))
    dy = ground - low
    return [None if p is None else (p[0], p[1] + dy) for p in pts]


def pose_frames(preset: str, frames: int, size: int = 1024):
    """Keypoints for every frame of an AI-drawn animation."""
    out = []
    H = size * 0.74
    for f in range(frames):
        t = f / frames
        s = math.sin(2 * math.pi * t)
        s2 = math.sin(2 * math.pi * t + math.pi)
        if preset == "walk":
            thigh = (25 * s, 25 * s2)
            knee = (max(0, 35 * math.sin(2 * math.pi * t - 1.2)), max(0, 35 * math.sin(2 * math.pi * t + math.pi - 1.2)))
            arm = (-22 * s, -22 * s2)
            pts = side_pose(size * 0.5, 4, thigh, knee, arm, (15, 15), size)
            pts = _ground(pts, size)
            bob = abs(math.cos(2 * math.pi * t)) * 0.01 * H
            pts = [None if p is None else (p[0], p[1] - bob) for p in pts]
        elif preset == "run":
            thigh = (45 * s, 45 * s2)
            knee = (max(10, 80 * math.sin(2 * math.pi * t - 1.0)), max(10, 80 * math.sin(2 * math.pi * t + math.pi - 1.0)))
            arm = (-40 * s, -40 * s2)
            pts = side_pose(size * 0.5, 14, thigh, knee, arm, (85, 85), size)
            pts = _ground(pts, size)
        elif preset == "attack":
            keys = [(-150, 30), (-170, 20), (-120, -10), (20, 0), (60, 10), (0, 15)]
            a, e = keys[min(f * len(keys) // frames, len(keys) - 1)]
            lean = [-4, -8, 2, 14, 16, 6][min(f * 6 // frames, 5)]
            pts = side_pose(size * 0.52, lean, (22, -18), (12, 8), (a, -10), (e, 40), size)
            pts = _ground(pts, size)
        elif preset == "jump":
            phases = [  # hip height factor, thigh, knee, arm
                (0.58, (40, 30), (80, 70), (-30, -20)),   # crouch
                (0.48, (-5, -10), (5, 5), (-160, -150)),  # take off
                (0.40, (50, 40), (90, 90), (-140, -130)),  # tuck up
                (0.40, (35, 20), (60, 50), (-100, -90)),  # top
                (0.45, (10, 0), (20, 15), (-60, -50)),    # fall
                (0.56, (35, 25), (70, 60), (-20, -10)),   # land
            ]
            hy, th, kn, ar = phases[min(f * len(phases) // frames, len(phases) - 1)]
            pts = side_pose(size * hy, 6, th, kn, ar, (20, 20), size)
            pts = _ground(pts, size)
        else:
            raise ValueError(f"no pose guide for {preset}")
        out.append(pts)
    return out


def draw_pose(pts, size: int = 1024) -> Image.Image:
    """Draw keypoints the way the pose guide model expects (colours matter)."""
    img = Image.new("RGB", (size, size), (0, 0, 0))
    d = ImageDraw.Draw(img)
    w = max(4, size // 110)
    for i, (a, b) in enumerate(LIMBS):
        if pts[a] is None or pts[b] is None:
            continue
        c = tuple(int(v * 0.6) for v in COLORS[i])
        d.line([pts[a], pts[b]], fill=c, width=w * 2)
    r = max(3, size // 170)
    for i, p in enumerate(pts):
        if p is None:
            continue
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=COLORS[i])
    return img


# ---------------------------------------------------------------------------
# Hand-made animations (no AI)
# ---------------------------------------------------------------------------

def _shift_upper(img: Image.Image, frac: float, dy: int) -> Image.Image:
    """Move the top part of the sprite down by dy pixels (a breathing squash)."""
    box = img.getchannel("A").getbbox()
    if not box or dy == 0:
        return img.copy()
    cut = box[1] + int((box[3] - box[1]) * frac)
    out = img.copy()
    top = img.crop((0, 0, img.width, cut))
    out.paste((0, 0, 0, 0), (0, 0, img.width, cut))
    out.alpha_composite(top, (0, dy))
    return out


def _tint(img: Image.Image, color, amount: float) -> Image.Image:
    a = np.asarray(img).astype(np.float32)
    a[..., :3] = a[..., :3] * (1 - amount) + np.array(color, np.float32) * amount
    return Image.fromarray(a.clip(0, 255).astype(np.uint8), "RGBA")


def _offset(img: Image.Image, dx: int, dy: int = 0) -> Image.Image:
    out = Image.new("RGBA", img.size, (0, 0, 0, 0))
    out.alpha_composite(img, (max(0, dx), max(0, dy)), (max(0, -dx), max(0, -dy)))
    return out


def procedural(preset: str, sprite: Image.Image, frames: int | None = None) -> list[Image.Image]:
    """Make an animation straight from the sprite, keeping it pixel-identical."""
    sprite = sprite.convert("RGBA")
    p = PRESETS[preset]
    n = frames or p.frames
    if preset == "idle":
        pattern = [0, 0, 1, 1] if n == 4 else [round((1 - math.cos(2 * math.pi * i / n)) / 2) for i in range(n)]
        return [_shift_upper(sprite, 0.55, d) for d in pattern]
    if preset == "hurt":
        out = []
        for i in range(n):
            if i == 0:
                out.append(_offset(_tint(sprite, (255, 255, 255), 0.85), -2))
            elif i == 1:
                out.append(_offset(_tint(sprite, (230, 40, 40), 0.55), -2))
            elif i == n - 1:
                out.append(sprite.copy())
            else:
                out.append(_offset(_tint(sprite, (230, 40, 40), 0.25), -1))
        return out
    if preset == "death":
        # Work on a wider canvas so the falling body isn't cut off, then pick
        # one window (the same for every frame) that shows the whole fall.
        w, h = sprite.size
        wide = Image.new("RGBA", (w * 3, h * 2), (0, 0, 0, 0))
        wide.alpha_composite(sprite, (w, 0))
        box = wide.getchannel("A").getbbox() or (w, 0, 2 * w, h)
        pivot = ((box[0] + box[2]) / 2, box[3])
        big = []
        for i in range(n):
            t = i / max(1, n - 1)
            ang = 90 * min(1.0, t * 1.4) ** 2
            fr = wide.rotate(ang, resample=Image.Resampling.NEAREST, center=pivot, expand=False)
            if t > 0.25:
                fr = _tint(fr, (60, 40, 50), 0.35 * t)
            if i == n - 1 or (t > 0.8 and i % 2):
                a = np.asarray(fr).copy()
                checker = (np.indices(a.shape[:2]).sum(0) % 2) == 0
                a[..., 3] = np.where((a[..., 3] > 0) & checker, 255, 0)
                fr = Image.fromarray(a.astype(np.uint8), "RGBA")
            fb = fr.getchannel("A").getbbox()
            if fb and fb[3] > box[3]:  # keep the body resting on the ground line
                fr = _offset(fr, 0, -(fb[3] - box[3]))
            big.append(fr)
        xs = [f.getchannel("A").getbbox() for f in big]
        xs = [b for b in xs if b]
        left = min(b[0] for b in xs) if xs else w
        right = max(b[2] for b in xs) if xs else 2 * w
        x0 = int(round((left + right) / 2 - w / 2))
        x0 = max(0, min(2 * w, x0))
        return [f.crop((x0, 0, x0 + w, h)) for f in big]
    if preset in ("jump", "walk", "run", "attack"):
        # Fallback used when the AI is not installed: simple squash and stretch.
        out = []
        for i in range(n):
            t = i / n
            sy = 1 + 0.12 * math.sin(2 * math.pi * t)
            w, h = sprite.size
            box = sprite.getchannel("A").getbbox() or (0, 0, w, h)
            part = sprite.crop(box)
            nh = max(1, int(part.height * sy))
            nw = max(1, int(part.width / sy))
            part = part.resize((nw, nh), Image.Resampling.NEAREST)
            fr = Image.new("RGBA", sprite.size, (0, 0, 0, 0))
            lift = int(abs(math.sin(math.pi * t)) * h * 0.08) if preset == "jump" else 0
            fr.alpha_composite(part, ((w - nw) // 2, max(0, box[3] - nh - lift)))
            out.append(fr)
        return out
    raise ValueError(preset)
