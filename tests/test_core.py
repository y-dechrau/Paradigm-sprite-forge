"""Checks that run without any AI or graphics card (demo engine)."""
import io
import json
import tarfile

import numpy as np
import pytest
from PIL import Image, ImageDraw

from forge import anim, pixel, tiles, unity


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("PSF_DEMO", "1")
    monkeypatch.setenv("PSF_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("PSF_LIBRARY", str(tmp_path / "lib"))
    from forge.studio import Studio
    return Studio()


def fake_ai_picture():
    img = Image.new("RGB", (1024, 1024), (250, 250, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([380, 200, 640, 900], fill=(40, 60, 160))
    d.ellipse([420, 80, 600, 260], fill=(240, 200, 170))
    d.rectangle([470, 500, 530, 560], fill=(250, 250, 250))  # white inside the body
    return img


def test_sprite_cleanup_keeps_inner_white_and_clears_background():
    spr = pixel.make_sprite(fake_ai_picture(), 64, 64, colors=8, outline=True)
    a = np.asarray(spr)
    assert spr.size == (64, 64)
    assert a[0, 0, 3] == 0 and a[5, 60, 3] == 0          # background see-through
    assert a[33, 31, 3] == 255                            # white patch inside body kept
    assert a[-1, :, 3].any()                              # feet on the bottom edge
    assert len({tuple(p) for p in a[a[..., 3] > 0][:, :3]}) <= 10


def test_blob_tileset_has_47_tiles_and_seams_match():
    assert len(tiles.BLOB_MASKS) == 47
    size = 32
    rng = np.random.default_rng(0)
    for _ in range(5):
        grid = (rng.random((10, 12)) < 0.55).astype(np.uint8)
        masks = tiles.tile_for_map(grid)
        shapes = {}
        for y in range(grid.shape[0]):
            for x in range(grid.shape[1]):
                if masks[y, x] >= 0:
                    shapes[(y, x)] = tiles.tile_shape(int(masks[y, x]), size)
        # wherever two painted tiles meet, the edge pixels must agree (within 1px of wobble)
        for (y, x), s in shapes.items():
            if (y, x + 1) in shapes:
                assert np.abs(s[:, -1].astype(int) - shapes[(y, x + 1)][:, 0]).sum() <= 2
            if (y + 1, x) in shapes:
                assert np.abs(s[-1].astype(int) - shapes[(y + 1, x)][0]).sum() <= 2


def test_pose_frames_and_procedural_animations():
    for name, p in anim.PRESETS.items():
        if p.uses_ai:
            frames = anim.pose_frames(name, p.frames)
            assert len(frames) == p.frames
            img = anim.draw_pose(frames[0])
            assert img.size == (1024, 1024) and np.asarray(img).any()
    spr = pixel.make_sprite(fake_ai_picture(), 64, 64)
    for name in ("idle", "hurt", "death"):
        out = anim.procedural(name, spr)
        assert len(out) == anim.PRESETS[name].frames
        assert all(f.size == spr.size for f in out)


def test_unitypackage_layout():
    sheet = Image.new("RGBA", (128, 64))
    rects = [{"name": "Hero_idle_0", "x": 0, "y": 0, "w": 64, "h": 64},
             {"name": "Hero_idle_1", "x": 64, "y": 0, "w": 64, "h": 64}]
    files, _ = unity.build_files("Hero", "character", sheet, rects, 32,
                                 animations=[{"name": "idle", "fps": 6, "loop": True,
                                              "frames": ["Hero_idle_0", "Hero_idle_1"]}],
                                 default_animation="idle")
    pkg = unity.write_unitypackage(files)
    tf = tarfile.open(fileobj=io.BytesIO(pkg))
    paths = {tf.extractfile(m).read().decode() for m in tf.getmembers() if m.name.endswith("pathname")}
    assert "Assets/SpriteForge/Hero/Hero.png" in paths
    assert "Assets/SpriteForge/Editor/SpriteForgeBuilder.cs" in paths
    meta = files["Assets/SpriteForge/Hero/Hero.png"][1]
    assert "spriteMode: 2" in meta and "filterMode: 0" in meta and "name: Hero_idle_1" in meta
    manifest = json.loads(files["Assets/SpriteForge/Hero/Hero.spriteforge.json"][0])
    assert manifest["defaultAnimation"] == "idle"


def test_studio_end_to_end_demo(studio, tmp_path):
    aid = studio.create("character", "a knight", count=1)[0]
    for p in anim.PRESETS:
        studio.animate(aid, p)
    a = studio.lib.load(aid)
    assert set(a["animations"]) == set(anim.PRESETS)
    proj = tmp_path / "Game"
    (proj / "Assets").mkdir(parents=True)
    studio.send_to_unity(aid, str(proj))
    first = (proj / "Assets/SpriteForge/a_knight/a_knight.png.meta").read_text()
    studio.send_to_unity(aid, str(proj))  # re-send keeps the same ids
    assert first.split("\n")[1] == (proj / "Assets/SpriteForge/a_knight/a_knight.png.meta").read_text().split("\n")[1]
    tid = studio.tileset("grass", "dirt", size=16)
    assert studio.export_unitypackage(tid)
    assert studio.export_gif(aid, "walk")[:3] == b"GIF"
    for kind in ("item", "prop", "ui", "background"):
        assert studio.create(kind, "a thing")


def test_match_facing_flips_backwards_frame():
    from PIL import Image
    from forge import pixel
    a = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    for x in range(2, 8):
        for y in range(4, 16):
            a.putpixel((x, y), (200, 40, 40, 255))
    a.putpixel((8, 5), (250, 250, 0, 255))  # nose pointing right
    back = a.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    fixed = pixel.match_facing(back, a)
    assert list(fixed.getdata()) == list(a.getdata())
    same = pixel.match_facing(a, a)
    assert list(same.getdata()) == list(a.getdata())
