"""Draws the app icon (a pixel anvil with a spark) into web/icon.png and windows/icon.ico."""
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ART = [
    "................................",
    "...................Y............",
    "..................YWY...........",
    "...............Y...Y............",
    ".................O....Y.........",
    "...........Y....OYO.............",
    "................................",
    "..............Y.................",
    "................................",
    "...KKKKKKKKKKKKKKKKKKKKKKKK.....",
    "..KLLLLLLLLLLLLLLLLLLLLLLLLKKK..",
    ".KLLWWWWWWWWWWWWWWWWWWWLLLLLLLK.",
    ".KLLLLLLLLLLLLLLLLLLLLLLLLLLLK..",
    "..KMMMMMMMMMMMMMMMMMMMMMMMMKK...",
    "...KKMMMMMMMMMMMMMMMMMMMMK......",
    ".....KKMMMMMMMMMMMMMMMMKK.......",
    ".......KMMMMMMMMMMMMMMK.........",
    "........KMMMMMMMMMMMMK..........",
    "........KDMMMMMMMMMMDK..........",
    "........KDMMMMMMMMMMDK..........",
    ".......KDDMMMMMMMMMMDDK.........",
    "......KDDDDMMMMMMMMDDDDK........",
    ".....KDDDDDDDDDDDDDDDDDDK.......",
    "....KOOOOOOOOOOOOOOOOOOOOK......",
    "....KOAAAAAAAAAAAAAAAAAAOK......",
    "....KKKKKKKKKKKKKKKKKKKKKK......",
    "................................",
    "................................",
    "................................",
    "................................",
    "................................",
    "................................",
]
PAL = {"K": (27, 20, 34), "L": (150, 146, 172), "W": (226, 224, 238), "M": (104, 98, 128),
       "D": (72, 66, 92), "O": (255, 158, 61), "A": (190, 96, 34), "Y": (255, 214, 110)}

img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
for y, row in enumerate(ART):
    for x, ch in enumerate(row):
        if ch in PAL:
            img.putpixel((x, y + 3), PAL[ch] + (255,))
(ROOT / "web").mkdir(exist_ok=True)
img.resize((128, 128), Image.NEAREST).save(ROOT / "web" / "icon.png")
(ROOT / "windows").mkdir(exist_ok=True)
img.resize((256, 256), Image.NEAREST).save(ROOT / "windows" / "icon.ico",
                                           sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print("icon written")
