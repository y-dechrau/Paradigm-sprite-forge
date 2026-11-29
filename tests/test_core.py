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


def test_painted_sprite_keeps_colour_fills_frame_and_drops_shadow():
    img = fake_ai_picture()
    d = ImageDraw.Draw(img)
    d.ellipse([330, 880, 690, 940], fill=(200, 200, 200))  # grey ground shadow
    spr = pixel.make_painted(img, 128, 128, anchor="bottom")
    a = np.asarray(spr)
    assert spr.size == (128, 128)
    assert a[0, 0, 3] == 0                                    # background gone
    rows = np.where((a[..., 3] > 0).any(1))[0]
    assert rows[-1] == 127 and rows[0] <= 2                  # fills the height, feet on the edge
    assert len({tuple(p) for p in a[a[..., 3] == 255][:, :3]}) > 2
    bottom = a[rows[-1] - 3:, :, :3][a[rows[-1] - 3:, :, 3] > 200]
    assert (bottom[:, 2] > bottom[:, 0]).mean() > 0.9         # bottom is the blue body, not grey shadow


def test_painted_cut_clears_shaded_ground_and_extra_figures():
    img = Image.new("RGB", (512, 512))
    a = np.asarray(img).copy()
    yy, xx = np.mgrid[0:512, 0:512]
    a[...] = (235 - (np.hypot(yy - 256, xx - 256) / 362 * 60)).astype(np.uint8)[..., None]  # grey vignette
    img = Image.fromarray(a)
    d = ImageDraw.Draw(img)
    d.rectangle([180, 100, 300, 480], fill=(120, 40, 40))       # main figure
    d.rectangle([380, 300, 430, 420], fill=(40, 40, 120))       # second figure beside it
    d.rectangle([220, 200, 260, 260], fill=(236, 236, 236))      # white fur inside: flat but inside the body...
    spr = pixel.make_painted(img, 128, 128)
    o = np.asarray(spr).astype(np.int32)
    assert o[0, 0, 3] == 0 and o[64, 2, 3] == 0                # vignette gone
    assert not ((o[..., 2] > o[..., 0] + 30) & (o[..., 3] > 0)).any()  # blue figure dropped


def test_painted_style_in_studio(studio):
    from forge.studio import build_prompt
    p, n = build_prompt("character", "a knight", "painted")
    assert "three-quarter view facing right" in p and "pixel art" in n  # the angled look for all units
    aid = studio.create("character", "a knight", style="painted")[0]
    a = studio.lib.load(aid)
    assert a["painted"] and a["width"] == 128 and a["palette"] == [] and a["outline"] is False
    studio.animate(aid, "idle")
    studio.remix(aid, "red cloak")
    assert studio.tileset("grass", "dirt", style="painted", size=16)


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


def test_white_robe_on_white_background_survives():
    from PIL import Image, ImageDraw
    from forge import pixel
    raw = Image.new("RGB", (1024, 1024), (252, 252, 250))
    d = ImageDraw.Draw(raw)
    # a white robe with only a thin grey outline, plus a dark head
    d.rectangle((380, 300, 640, 950), fill=(246, 246, 240), outline=(170, 170, 175), width=3)
    d.ellipse((440, 160, 580, 300), fill=(90, 60, 40))
    spr = pixel.make_sprite(raw, 64, 64, colors=12)
    a = spr.getchannel("A")
    box = a.getbbox()
    assert box is not None
    w, h = box[2] - box[0], box[3] - box[1]
    # the robe body must still be there (not just the head)
    assert h > 45 and w > 12, (w, h)  # the old way kept only the 9 px head
    solid = sum(1 for v in a.getdata() if v)
    assert solid > 0.6 * (w * h) * 0.8


def test_walk_steps_instead_of_squashing():
    from PIL import Image, ImageDraw
    from forge import anim
    im = Image.new("RGBA", (64, 64))
    d = ImageDraw.Draw(im)
    d.rectangle((26, 40, 30, 62), fill=(60, 60, 90, 255))
    d.rectangle((33, 40, 37, 62), fill=(70, 70, 100, 255))
    d.rectangle((24, 20, 40, 42), fill=(160, 160, 180, 255))
    d.ellipse((26, 6, 38, 20), fill=(220, 180, 140, 255))
    frames = anim.procedural("walk", im)
    assert len(frames) == 8
    boxes = [f.getchannel("A").getbbox() for f in frames]
    widths = [b[2] - b[0] for b in boxes]
    tops = [b[1] for b in boxes]
    assert max(widths) - min(widths) >= 4          # the legs spread and close
    assert 1 <= max(tops) - min(tops) <= 4         # a small bob, not a squash
    assert all(b[3] == 63 for b in boxes)          # feet stay on the ground line
    # the head is never resized: its pixels are identical, only moved
    heads = [f.crop((0, 0, 64, 16)).getchannel("A").getbbox() for f in frames]
    assert len({h[2] - h[0] for h in heads}) == 1


def test_side_on_score_and_left_copies(tmp_path):
    from PIL import Image, ImageDraw
    from forge import pixel
    from forge.engine import DemoEngine
    from forge.studio import Library, Studio
    front = Image.new("RGBA", (64, 64))
    d = ImageDraw.Draw(front)
    d.polygon([(24, 22), (40, 22), (46, 62), (18, 62)], fill=(240, 240, 235, 255))
    d.ellipse((26, 6, 38, 22), fill=(220, 180, 140, 255))
    d.line((50, 4, 50, 62), fill=(120, 80, 40, 255), width=2)  # a staff doesn't count
    side = front.copy()
    ImageDraw.Draw(side).pieslice((24, 4, 36, 20), 90, 270, fill=(90, 70, 50, 255))
    assert pixel.side_on_score(front) < 0.05 < 0.25 < pixel.side_on_score(side)

    st = Studio(Library(tmp_path / "lib"), DemoEngine())
    (aid,) = st.create("character", "a priest", count=1)
    st.animate(aid, "walk")
    a = st.add_left_versions(aid)
    assert len(a["animations"]["walk_left"]["frames"]) == 8
    r = st.lib.image(aid, a["animations"]["walk"]["frames"][2])
    l = st.lib.image(aid, a["animations"]["walk_left"]["frames"][2])
    assert list(l.transpose(Image.Transpose.FLIP_LEFT_RIGHT).getdata()) == list(r.getdata())
    st.unity_files(aid)


def test_split_turnaround_sheet_and_adopt(tmp_path):
    from PIL import Image, ImageDraw
    from forge import pixel
    from forge.engine import DemoEngine
    from forge.studio import Library, Studio
    sheet = Image.new("RGB", (1536, 768), (205, 205, 208))  # grey, like the real ones
    d = ImageDraw.Draw(sheet)
    # front view (wide), side view (narrow), back view (wide), and a lone staff
    for x0, wd in ((150, 260), (650, 120), (1000, 260)):
        d.ellipse((x0 + wd // 2 - 50, 90, x0 + wd // 2 + 50, 200), fill=(220, 180, 140))
        d.rectangle((x0, 200, x0 + wd, 700), fill=(240, 236, 220), outline=(120, 100, 60), width=4)
    d.rectangle((1400, 80, 1412, 700), fill=(120, 80, 40))
    figs = pixel.split_figures(sheet)
    assert len(figs) == 3
    narrow = [n for _, n in figs]
    assert narrow.index(max(narrow)) == 1  # the side view is the slimmest

    class SheetEngine(DemoEngine):
        def generate(self, *a, **k):
            return sheet if k.get("width") == 1536 else super().generate(*a, **k)

    st = Studio(Library(tmp_path / "lib"), SheetEngine())
    (aid,) = st.create("character", "an old priest", style="painted", count=1)
    a = st.side_views(aid, sheets=1)
    assert len(a["views"]) == 3 and a["views"][0]["narrow"] == max(narrow).__round__(2)
    nid = st.adopt_view(aid, a["views"][0]["index"], flip=True)
    st.animate(nid, "walk", use_ai=False)
    assert st.lib.load(nid)["name"].endswith("(angled)")


def test_draft_problem_spots_cut_off_feet():
    from PIL import Image, ImageDraw
    from forge import pixel
    ok = Image.new("RGB", (832, 1216), (250, 250, 250))
    ImageDraw.Draw(ok).rectangle((300, 200, 520, 1100), fill=(150, 30, 40))
    cut = Image.new("RGB", (832, 1216), (250, 250, 250))
    ImageDraw.Draw(cut).rectangle((300, 200, 520, 1215), fill=(150, 30, 40))
    boxed = Image.new("RGB", (832, 1216), (120, 100, 80))
    ImageDraw.Draw(boxed).rectangle((0, 0, 831, 1215), fill=(120, 100, 80), outline=(250, 250, 250), width=2)
    spr = Image.new("RGBA", (128, 128))
    assert pixel.draft_problem(ok, spr) == ""
    assert pixel.draft_problem(cut, spr) == "feet cut off"


def test_painted_grey_backdrop_is_removed():
    from PIL import Image, ImageDraw
    from forge import pixel
    raw = Image.new("RGB", (832, 1216), (176, 172, 170))  # light grey studio backdrop
    d = ImageDraw.Draw(raw)
    d.rectangle((330, 300, 500, 1050), fill=(150, 30, 40))
    d.ellipse((360, 170, 470, 300), fill=(225, 190, 160))
    spr = pixel.make_painted(raw, 128, 128)
    a = spr.getchannel("A")
    assert a.getpixel((2, 64)) == 0 and a.getpixel((125, 64)) == 0
    assert a.getpixel((64, 100)) == 255
    assert pixel.draft_problem(raw, spr) == ""


def test_painted_backdrop_pocket_is_removed():
    from PIL import Image, ImageDraw
    from forge import pixel
    raw = Image.new("RGB", (832, 1216), (143, 136, 136))
    d = ImageDraw.Draw(raw)
    d.rectangle((300, 300, 500, 1150), fill=(150, 30, 40))     # robe
    d.ellipse((340, 170, 460, 300), fill=(225, 190, 160))      # head
    d.rectangle((560, 150, 575, 1150), fill=(200, 170, 60))    # staff
    d.rectangle((500, 900, 560, 920), fill=(225, 190, 160))    # hand: closes the pocket at the top
    d.rectangle((500, 1140, 575, 1150), fill=(90, 60, 40))     # ground line: closes it below
    spr = pixel.make_painted(raw, 128, 128)
    box = spr.getchannel("A").getbbox()
    # a pixel inside the pocket (between robe and staff, below the hand) is see-through
    x = box[0] + round((530 - 300) / (575 - 300) * (box[2] - box[0]))
    assert spr.getchannel("A").getpixel((x, 118)) == 0


def test_ai_redraw_keeps_size_place_and_colours(tmp_path):
    from PIL import Image, ImageDraw
    from forge.engine import DemoEngine
    from forge.studio import Library, Studio

    class EchoAI(DemoEngine):
        """Pretends to be the AI: gives the guide back slightly tinted."""
        name = "ai"
        calls = 0

        def generate(self, prompt, negative, width=1024, height=1024, seed=None, tileable="",
                     reference=None, strength=0.5, steps=None, painted=False):
            EchoAI.calls += 1
            assert reference is not None and 0.3 <= strength <= 0.6
            img = reference.convert("RGB").resize((width, height))
            return Image.blend(img, Image.new("RGB", img.size, (255, 255, 255)), 0.05)

    lib = Library(tmp_path / "lib")
    st = Studio(lib, DemoEngine())
    (aid,) = st.create("character", "an old priest", style="painted", count=1)
    st.engine = EchoAI()
    a = st.animate(aid, "walk", use_ai=True)
    assert EchoAI.calls == 8 and a["animations"]["walk"]["ai"]
    from forge import anim
    guide = anim.procedural("walk", st.lib.image(aid, "sprite.png"))
    for i, rel in enumerate(a["animations"]["walk"]["frames"]):
        fr = st.lib.image(aid, rel)
        gb, fb = guide[i].getchannel("A").getbbox(), fr.getchannel("A").getbbox()
        assert abs(gb[0] - fb[0]) <= 2 and abs(gb[3] - fb[3]) <= 2 and abs(gb[1] - fb[1]) <= 2
