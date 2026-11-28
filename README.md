# Paradigm Sprite Forge

Make game art for **Paradigm Realm** (or any 2D game) by describing it in plain words.
Everything runs on your own PC with a free AI. No accounts, no credits, no internet needed after setup.

**What it makes**

| | |
|---|---|
| **Characters** | Side-view sprites from a description, or from a picture you drew. |
| **Animations** | Idle, walk, run, attack, jump, hurt and death. Walk, run, attack and jump are drawn by the AI frame by frame using pose guides, and it keeps the same character. Idle, hurt and death are made instantly from the sprite itself. |
| **Tilesets** | Two kinds of ground become a 47-tile set that joins up in every direction, plus a Unity Rule Tile that picks the right piece as you paint. |
| **Items, icons, props, UI** | Inventory icons, pickups, chests, trees, buttons, frames and so on. |
| **Backgrounds** | Wide scenery that repeats seamlessly from side to side. |

Every sprite gets clean pixels, a limited colour palette, a see-through background and an optional outline.
You can touch up any frame in the built-in pixel editor.

**Getting it into Unity**

* **Send to Unity project**: copies the sprite into `Assets/SpriteForge/<name>` of your project.
  When you switch to Unity, a small helper script builds the animation clips, an Animator Controller,
  a ready-to-drag prefab, Tile assets and a Rule Tile (Rule Tiles need the free *2D Tilemap Extras* package).
* **Unity package** (`.unitypackage`), **sprite sheet PNG + JSON**, **single PNG** and **animated GIF** downloads.

## Install (Windows)

1. Download `ParadigmSpriteForge-Setup-x.y.z.exe` from the [Releases](../../releases) page (or the latest *build* run under Actions) and run it.
   It installs the program and its AI libraries (about 3 GB, 10–20 minutes) and puts **Paradigm Sprite Forge** on your desktop.
2. Open it, go to **Settings & AI** and press **Download the AI** (about 11 GB, one time).
   Until then the app works in *demo mode* with simple placeholder pictures.

**If Windows Smart App Control blocks it** (it blocks unsigned programs), run it inside WSL, Windows' built-in Linux, instead:
open *Terminal*, run `wsl --install`, restart, finish setting up Ubuntu, then in Ubuntu run
`curl -LsSf https://raw.githubusercontent.com/y-dechrau/paradigm-sprite-forge/main/wsl/setup.sh | bash`.
It adds the same desktop icon. Your sprites still go to *Documents\Paradigm Sprite Forge* and Unity projects work as normal.

Without the installer: download this repository as a ZIP, unzip it, and double-click `Install.bat`.

**Needs:** Windows 10/11, an NVIDIA graphics card with 8 GB or more (made for the RTX 5060), about 20 GB of free disk space.
Pictures take roughly 10–30 seconds each.

## The AI models (downloaded on first use)

| Model | Job | Licence |
|---|---|---|
| [Stable Diffusion XL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | draws the pictures | CreativeML Open RAIL++-M |
| [SDXL VAE fp16 fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) | colour decoder that works in half precision | MIT |
| [LCM-LoRA SDXL](https://huggingface.co/latent-consistency/lcm-lora-sdxl) | makes pictures in ~8 steps instead of ~30 | Open RAIL++-M |
| [Pixel Art XL](https://huggingface.co/nerijs/pixel-art-xl) | pixel art style | CreativeML Open RAIL-M |
| [T2I-Adapter OpenPose SDXL](https://huggingface.co/TencentARC/t2i-adapter-openpose-sdxl-1.0) | follows the pose guides for animation frames | Apache 2.0 |
| [IP-Adapter (SDXL, ViT-H)](https://huggingface.co/h94/IP-Adapter) | keeps animation frames looking like your character | Apache 2.0 |

These licences let you use the pictures you make in your own games, including commercial ones, within their use-based restrictions.

## For developers

```
pip install -r requirements.txt   # plus torch (CUDA 12.8 build for RTX 50-series)
python -m forge.server            # opens the app window
PSF_DEMO=1 python -m forge.server # demo engine, no GPU or models needed
python -m pytest -q               # tests (the tiny-model AI test runs when torch + diffusers are installed)
```

Code layout: `forge/pixel.py` (pixel clean-up), `forge/tiles.py` (47-tile blob sets), `forge/anim.py` (pose guides and hand-made animations),
`forge/engine.py` (AI models), `forge/studio.py` (what the buttons do), `forge/unity.py` + `unity/Editor/SpriteForgeBuilder.cs` (Unity export),
`forge/server.py` + `web/` (the app window), `windows/` (installer).

The code is MIT licensed.
