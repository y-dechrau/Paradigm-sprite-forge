import json
import zipfile

from PIL import Image, ImageDraw

from forge.importer import Importer
from forge.studio import Library


def blob(w, h, color=(200, 60, 40)):
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse((w // 6, h // 6, w - w // 6, h - 2), fill=color + (255,))
    return im


def strip(n, s):
    sheet = Image.new("RGBA", (n * s, s), (0, 0, 0, 0))
    for i in range(n):
        sheet.alpha_composite(blob(s, s, (40 + i * 20, 90, 60)), (i * s, 0))
    return sheet


def test_import_spritecook_style_folder(tmp_path):
    src = tmp_path / "River"
    src.mkdir()
    blob(74, 74).save(src / "wheat.png")
    strip(8, 102).save(src / "wheatanim.png")
    strip(6, 50).save(src / "branchanim.png")
    blob(162, 162).save(src / "mill.png")
    farm = src / "SpriteCook"
    farm.mkdir()
    for era in range(2):
        for n in range(1, 3):
            blob(256, 160, (50 + era * 60, 40 * n, 90)).save(farm / f"farm-{era}-{n}.png")
    # numbered frames for a character
    for i in range(4):
        blob(64, 64, (10 * i, 60, 200)).save(src / f"knight_walk_{i}.png")
    # an animated gif
    frames = [blob(48, 48, (i * 50, 100, 100)).convert("RGB") for i in range(3)]
    frames[0].save(src / "slime_idle.gif", save_all=True, append_images=frames[1:], duration=120, loop=0)
    # a zip with a TexturePacker sheet + json
    sheet = strip(4, 32)
    sheet.save(tmp_path / "bat.png")
    meta = {"frames": {f"bat_fly_{i}.png": {"frame": {"x": i * 32, "y": 0, "w": 32, "h": 32}} for i in range(4)}}
    (tmp_path / "bat.json").write_text(json.dumps(meta))
    with zipfile.ZipFile(src / "bat.zip", "w") as z:
        z.write(tmp_path / "bat.png", "bat.png")
        z.write(tmp_path / "bat.json", "bat.json")

    lib = Library(tmp_path / "lib")
    r = Importer(lib).import_path(src)
    assert not r["skipped"], r["skipped"]
    assets = {a["name"]: a for a in lib.list()}
    assert assets["Wheat"]["animations"]["idle"]["frames"].__len__() == 8
    assert len(assets["Branchanim"]["animations"]["imported"]["frames"]) == 6
    assert assets["Mill"]["animations"] == {}
    assert len(assets["Knight"]["animations"]["walk"]["frames"]) == 4
    assert len(assets["Slime Idle"]["animations"]["idle"]["frames"]) == 3
    (bat,) = assets["Bat"]["animations"].values()
    assert len(bat["frames"]) == 4
    farms = [n for n in assets if n.startswith("Farm")]
    assert len(farms) == 4, sorted(assets)
    # originals untouched
    assert (src / "wheat.png").exists() and (src / "bat.zip").exists()
    # every imported sprite can be exported to Unity
    from forge.studio import Studio
    from forge.engine import DemoEngine
    st = Studio(lib, DemoEngine())
    for a in lib.list():
        st.unity_files(a["id"])


def test_import_downloaded_animation_pair_and_duplicates(tmp_path):
    src = tmp_path / "dl"
    src.mkdir()
    frames = [blob(122, 122, (i * 40, 100, 100)) for i in range(6)]
    sheet = Image.new("RGBA", (732, 122))
    for i, f in enumerate(frames):
        sheet.alpha_composite(f, (i * 122, 0))
    sheet.save(src / "scout_sheet.png")
    frames[0].save(src / "scout.webp", save_all=True, append_images=frames[1:], duration=100, loop=0)
    (src / "scout.json").write_text(json.dumps({"name": "Scout standing Animation", "width": 122, "height": 122}))
    blob(64, 64).save(src / "spritecook_ab12cd34.png")
    (src / "spritecook_ab12cd34.json").write_text(json.dumps({"name": "Wheat field"}))
    (src / "_spritecook_manifest.json").write_text("[]")
    lib = Library(tmp_path / "lib")
    r = Importer(lib).import_path(src)
    assert len(r["ids"]) == 2, r
    names = {a["name"]: a for a in lib.list()}
    assert "Wheat Field" in names
    (anim,) = names["Scout Standing Animation"]["animations"].values()
    assert len(anim["frames"]) == 6
    # importing again adds nothing
    r2 = Importer(lib).import_path(src)
    assert r2["ids"] == [] and len(lib.list()) == 2
