"""The AI picture engine.

Runs entirely on the user's own PC with free, openly licensed models:
  * Stable Diffusion XL 1.0 (the picture model)
  * "Pixel Art XL" style add-on, so pictures come out as pixel art
  * "LCM" speed add-on, so a picture takes ~8 steps instead of ~30
  (painted styles switch both add-ons off and draw in full, ~28 steps)
  * a pose guide (T2I-Adapter OpenPose) for animation frames
  * IP-Adapter, which shows the AI the original character so animation
    frames keep the same look

Nothing is sent over the internet except the one-time model download.

If the AI isn't installed (or there's no NVIDIA card), `DemoEngine` stands in:
it draws simple placeholder pictures so every other part of the app can still
be tried out.
"""
from __future__ import annotations

import gc
import math
import os
import random
import shutil
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import paths

# ---------------------------------------------------------------------------
# Model list (downloaded once, ~11 GB in total)
# ---------------------------------------------------------------------------

MODELS = {
    "sdxl": {
        "repo": "stabilityai/stable-diffusion-xl-base-1.0",
        "label": "Picture model (Stable Diffusion XL)",
        "size_gb": 6.9,
        "allow": [
            "model_index.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*",
            "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
            "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
            "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json",
        ],
    },
    "vae": {
        "repo": "madebyollin/sdxl-vae-fp16-fix",
        "label": "Colour decoder (fp16 fix)",
        "size_gb": 0.33,
        "allow": ["config.json", "diffusion_pytorch_model.safetensors"],
    },
    "lcm": {
        "repo": "latent-consistency/lcm-lora-sdxl",
        "label": "Speed add-on (LCM)",
        "size_gb": 0.39,
        "allow": ["pytorch_lora_weights.safetensors"],
    },
    "pixel": {
        "repo": "nerijs/pixel-art-xl",
        "label": "Pixel art style add-on",
        "size_gb": 0.17,
        "allow": ["pixel-art-xl.safetensors"],
    },
    "pose": {
        "repo": "TencentARC/t2i-adapter-openpose-sdxl-1.0",
        "label": "Pose guide for animations",
        "size_gb": 0.32,
        "allow": ["config.json", "diffusion_pytorch_model.safetensors"],
    },
    "ipadapter": {
        "repo": "h94/IP-Adapter",
        "label": "Same-character helper (IP-Adapter)",
        "size_gb": 3.2,
        "allow": ["sdxl_models/ip-adapter_sdxl_vit-h.safetensors",
                  "models/image_encoder/config.json", "models/image_encoder/model.safetensors"],
    },
}
TOTAL_GB = sum(m["size_gb"] for m in MODELS.values())


def model_dir(key: str) -> Path:
    return paths.models_dir() / key


def _folder_bytes(p: Path) -> int:
    total = 0
    if p.exists():
        for f in p.rglob("*"):
            try:
                if f.is_file():
                    total += f.stat().st_size
            except OSError:
                pass
    return total


def models_present() -> bool:
    return all((model_dir(k) / ".complete").exists() for k in MODELS)


class Downloader:
    """Downloads the models in the background and reports progress."""

    def __init__(self):
        self.thread: threading.Thread | None = None
        self.error: str | None = None
        self.current: str | None = None
        self.done = models_present()

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            from huggingface_hub import snapshot_download
            for key, m in MODELS.items():
                d = model_dir(key)
                if (d / ".complete").exists():
                    continue
                self.current = m["label"]
                d.mkdir(parents=True, exist_ok=True)
                snapshot_download(m["repo"], allow_patterns=m["allow"], local_dir=str(d))
                (d / ".complete").write_text("ok")
            self.done = True
            self.current = None
        except Exception as e:  # shown to the user in plain words by the UI
            self.error = f"{type(e).__name__}: {e}"

    def progress(self) -> dict:
        have = sum(_folder_bytes(model_dir(k)) for k in MODELS) / 1e9
        free = shutil.disk_usage(paths.models_dir()).free / 1e9
        return {
            "running": bool(self.thread and self.thread.is_alive()),
            "done": self.done or models_present(),
            "downloaded_gb": round(have, 2),
            "total_gb": round(TOTAL_GB, 1),
            "current": self.current,
            "error": self.error,
            "free_disk_gb": round(free, 1),
        }


# ---------------------------------------------------------------------------
# Graphics card check
# ---------------------------------------------------------------------------

def gpu_info() -> dict:
    try:
        import torch
    except Exception:
        return {"ok": False, "reason": "The AI parts aren't installed yet."}
    try:
        if not torch.cuda.is_available():
            return {"ok": False, "reason": "No NVIDIA graphics card was found (or its driver is too old)."}
        p = torch.cuda.get_device_properties(0)
        return {"ok": True, "name": p.name, "vram_gb": round(p.total_memory / 1024 ** 3, 1),
                "torch": torch.__version__, "cuda": torch.version.cuda}
    except Exception as e:
        return {"ok": False, "reason": f"Graphics card check failed: {e}"}


# ---------------------------------------------------------------------------
# Seamless (tileable) pictures: make every convolution wrap around the edges
# ---------------------------------------------------------------------------

def set_tileable(modules, x: bool, y: bool):
    import torch
    import torch.nn.functional as F

    for module in modules:
        for layer in module.modules():
            if not isinstance(layer, torch.nn.Conv2d):
                continue
            if not hasattr(layer, "_psf_orig_pad"):
                layer._psf_orig_pad = layer.padding
                layer._psf_orig_fwd = layer._conv_forward
            ph, pw = layer._psf_orig_pad if isinstance(layer._psf_orig_pad, tuple) else (0, 0)
            if not (x or y) or (ph == 0 and pw == 0):
                layer._conv_forward = layer._psf_orig_fwd
                continue

            def fwd(inp, weight, bias, _l=layer, _ph=ph, _pw=pw):
                inp = F.pad(inp, (_pw, _pw, 0, 0), mode="circular" if x else "constant")
                inp = F.pad(inp, (0, 0, _ph, _ph), mode="circular" if y else "constant")
                return F.conv2d(inp, weight, bias, _l.stride, 0, _l.dilation, _l.groups)
            layer._conv_forward = fwd


# ---------------------------------------------------------------------------
# The real engine
# ---------------------------------------------------------------------------

# Painted styles: full drawing without the speed add-on (slower, much more detail).
PAINT_STEPS = 28
PAINT_GUIDANCE = 6.0

STOP = threading.Event()  # set to stop the current picture mid-way


class Stopped(Exception):
    pass


def _stop_check(pipe, step, timestep, kwargs):
    if STOP.is_set():
        raise Stopped()
    return kwargs


def _log_memory(what: str):
    """One line in the log about memory use (helps on 8 GB cards)."""
    try:
        import torch
        try:
            import psutil
            rss = psutil.Process().memory_info().rss / 1024 ** 3
        except ImportError:
            with open("/proc/self/status") as f:
                rss = next(int(l.split()[1]) for l in f if l.startswith("VmRSS")) / 1024 ** 2
        gpu = torch.cuda.memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0
        print(f"[memory] {what}: RAM {rss:.1f} GB, GPU {gpu:.1f} GB", flush=True)
    except Exception:
        pass


class AIEngine:
    name = "ai"

    def __init__(self):
        self.lock = threading.Lock()
        self.pipe = None
        self.pose_pipe = None
        self.ip_loaded = False
        self.low_vram = True
        self.device = "cuda"
        # On 8 GB cards keep the big picture model (5 GB) on the graphics card
        # and let only the smaller parts take turns. This saves ~5 GB of normal
        # memory, which matters on 16 GB laptops. Falls back automatically.
        self.unet_on_gpu = True

    # -- loading -----------------------------------------------------------
    def _load(self):
        if self.pipe is not None:
            return
        import torch
        from diffusers import (AutoencoderKL, DPMSolverMultistepScheduler, LCMScheduler,
                               StableDiffusionXLPipeline)

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        vae = AutoencoderKL.from_pretrained(str(model_dir("vae")), torch_dtype=dtype)
        pipe = StableDiffusionXLPipeline.from_pretrained(
            str(model_dir("sdxl")), vae=vae, torch_dtype=dtype, variant="fp16",
            use_safetensors=True)
        # Two ways of drawing: pixel art (both add-ons on, 8 quick steps) and
        # painted (add-ons off, the picture model's own painterly look, full steps).
        self.lcm_scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        self.paint_scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,
                                                                       use_karras_sigmas=True)
        pipe.scheduler = self.lcm_scheduler
        pipe.load_lora_weights(str(model_dir("lcm")), weight_name="pytorch_lora_weights.safetensors",
                               adapter_name="lcm")
        pipe.load_lora_weights(str(model_dir("pixel")), weight_name="pixel-art-xl.safetensors",
                               adapter_name="pixel")
        pipe.set_adapters(["lcm", "pixel"], adapter_weights=[1.0, 1.2])
        # The add-ons are kept as switchable layers (not baked in) so painted
        # styles can turn them off.
        self.painted = False
        if self.device == "cuda":
            vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            self.low_vram = vram < 14
            if self.low_vram:
                # On Windows/WSL the driver quietly spills into shared system
                # memory when the card is full, which makes a step take minutes
                # instead of seconds. Capping PyTorch just under the card's size
                # turns that into a normal out-of-memory error, which we handle
                # by letting every part take turns on the card.
                try:
                    torch.cuda.set_per_process_memory_fraction(0.85)  # Windows itself uses some of the card
                except Exception:
                    pass
        else:
            self.low_vram = False
        self._active = None
        if not self.low_vram:
            pipe.to(self.device)
        pipe.vae.enable_tiling()
        self.pipe = pipe

    def _load_pose(self):
        self._load()
        if self.pose_pipe is not None:
            return
        import torch
        from diffusers import StableDiffusionXLAdapterPipeline, T2IAdapter

        adapter = T2IAdapter.from_pretrained(str(model_dir("pose")),
                                             torch_dtype=torch.float16 if self.device == "cuda" else torch.float32)
        p = self.pipe
        pose = StableDiffusionXLAdapterPipeline(
            vae=p.vae, text_encoder=p.text_encoder, text_encoder_2=p.text_encoder_2,
            tokenizer=p.tokenizer, tokenizer_2=p.tokenizer_2, unet=p.unet,
            adapter=adapter, scheduler=p.scheduler)
        if not self.low_vram:
            pose.to(self.device)
        pose.scheduler = self.paint_scheduler if self.painted else self.lcm_scheduler
        self.pose_pipe = pose

    def _set_painted(self, painted: bool):
        """Pixel art: speed and pixel add-ons on. Painted: both off, full steps."""
        if painted == getattr(self, "painted", False):
            return
        if painted:
            self.pipe.disable_lora()
        else:
            self.pipe.enable_lora()
        sched = self.paint_scheduler if painted else self.lcm_scheduler
        for p in (self.pipe, self.pose_pipe):
            if p is not None:
                p.scheduler = sched
        self.painted = painted

    def _activate(self, pipe):
        """With 8 GB cards the model parts take turns on the graphics card.
        The pipelines share parts, so the turn-taking is reset whenever we
        switch between them."""
        if self.low_vram and getattr(self, "_active", None) is not pipe:
            prev = getattr(self, "_active", None)
            if prev is not None:
                # the parts are shared: take the old pipeline's turn-taking
                # hooks off first, or both sets fight and everything piles up
                # on the card at once
                try:
                    prev.remove_all_hooks()
                except Exception:
                    pass
            pipe._exclude_from_cpu_offload = ["unet"] if self.unet_on_gpu else []
            pipe.enable_model_cpu_offload()
            self._active = pipe
            _log_memory(f"switched to {type(pipe).__name__}")

    def _with_memory_fallback(self, fn):
        """If the graphics card runs out of memory, retry once with every part
        taking turns (slower, but it fits)."""
        import torch
        try:
            return fn()
        except torch.cuda.OutOfMemoryError:
            if not (self.low_vram and self.unet_on_gpu):
                raise
            self.unet_on_gpu = False
            if self._active is not None:
                try:
                    self._active.remove_all_hooks()
                except Exception:
                    pass
            self._active = None
            _log_memory("out of memory: every part now takes turns on the card")
            for p in (self.pipe, self.pose_pipe):
                if p is not None:
                    p.unet.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
            return fn()

    def _ensure_ip(self, on: bool):
        """Turn the same-character helper on or off (it changes the shared model)."""
        if on and not self.ip_loaded:
            self.pose_pipe.load_ip_adapter(str(model_dir("ipadapter")), subfolder="sdxl_models",
                                           weight_name="ip-adapter_sdxl_vit-h.safetensors",
                                           image_encoder_folder="models/image_encoder")
            self._active = None
            self.ip_loaded = True
            self._ip_cache = None
        elif not on and self.ip_loaded:
            self.pose_pipe.unload_ip_adapter()
            self._active = None
            self.ip_loaded = False

    def status(self) -> dict:
        return {"engine": "ai", "loaded": self.pipe is not None}

    # -- generation --------------------------------------------------------
    def generate(self, prompt: str, negative: str, width: int = 1024, height: int = 1024,
                 seed: int | None = None, tileable: str = "", reference: Image.Image | None = None,
                 strength: float = 0.55, steps: int | None = None, painted: bool = False) -> Image.Image:
        import torch
        with self.lock:
            self._load()
            if self.ip_loaded:
                self._ensure_ip(False)
            self._set_painted(painted)
            steps = steps or (PAINT_STEPS if painted else 8)
            seed = random.randrange(2 ** 31) if seed is None else seed
            return self._with_memory_fallback(
                lambda: self._generate(prompt, negative, width, height, seed, tileable, reference, strength, steps))

    def _generate(self, prompt, negative, width, height, seed, tileable, reference, strength, steps):
        import torch
        guidance = PAINT_GUIDANCE if self.painted else 1.5
        if True:
            g = torch.Generator("cpu").manual_seed(seed)
            set_tileable([self.pipe.unet, self.pipe.vae], "x" in tileable, "y" in tileable)
            try:
                if reference is not None:
                    from diffusers import StableDiffusionXLImg2ImgPipeline
                    i2i = getattr(self, "_i2i", None)
                    if i2i is None:
                        # Built from the very same parts objects (no copies): the
                        # earlier from_pipe() route doubled memory on 8 GB machines.
                        comps = {k: v for k, v in self.pipe.components.items()
                                 if k in ("vae", "text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2",
                                          "unet", "scheduler", "image_encoder", "feature_extractor")}
                        i2i = self._i2i = StableDiffusionXLImg2ImgPipeline(**comps)
                        _log_memory("img2img ready (unet shared: %s, dtype %s)"
                                    % (i2i.unet is self.pipe.unet, i2i.unet.dtype))
                    i2i.scheduler = self.pipe.scheduler
                    self._activate(i2i)
                    resample = Image.Resampling.LANCZOS if self.painted else Image.Resampling.NEAREST
                    img = i2i(prompt=prompt, negative_prompt=negative,
                              image=reference.convert("RGB").resize((width, height), resample),
                              strength=strength,
                              num_inference_steps=min(60, max(steps, int(steps / max(strength, 0.2)))),
                              guidance_scale=guidance, generator=g,
                              callback_on_step_end=_stop_check).images[0]
                else:
                    self._activate(self.pipe)
                    img = self.pipe(prompt=prompt, negative_prompt=negative, width=width, height=height,
                                    num_inference_steps=steps, guidance_scale=guidance, generator=g,
                                    callback_on_step_end=_stop_check).images[0]
            finally:
                set_tileable([self.pipe.unet, self.pipe.vae], False, False)
            return img

    def generate_pose(self, prompt: str, negative: str, pose: Image.Image,
                      reference: Image.Image | None, seed: int, steps: int | None = None,
                      pose_strength: float = 0.9, likeness: float = 0.6,
                      painted: bool = False) -> Image.Image:
        import torch
        with self.lock:
            self._load_pose()
            self._ensure_ip(reference is not None)
            self._set_painted(painted)
            steps = steps or (PAINT_STEPS if painted else 8)
            return self._with_memory_fallback(
                lambda: self._generate_pose(prompt, negative, pose, reference, seed, steps, pose_strength, likeness))

    def _ip_embeds(self, reference: Image.Image) -> dict:
        """Look at the reference character once per animation, not once per frame.

        Running the picture-reading model for every frame cost time and moved
        another ~1 GB on and off the graphics card each frame."""
        import hashlib
        key = hashlib.sha1(reference.convert("RGB").tobytes()).hexdigest() + str(self.painted)
        cached = getattr(self, "_ip_cache", None)
        if cached and cached[0] == key:
            return {"ip_adapter_image_embeds": cached[1]}
        try:
            cfg = (PAINT_GUIDANCE if self.painted else 1.5) > 1
            embeds = self.pose_pipe.prepare_ip_adapter_image_embeds(
                reference.convert("RGB"), None, self.pose_pipe._execution_device, 1, cfg)
            self._ip_cache = (key, embeds)
            return {"ip_adapter_image_embeds": embeds}
        except Exception:  # older/newer diffusers: fall back to the slow way
            self._ip_cache = None
            return {"ip_adapter_image": reference.convert("RGB")}

    def _generate_pose(self, prompt, negative, pose, reference, seed, steps, pose_strength, likeness):
        import torch
        if True:
            self._activate(self.pose_pipe)
            g = torch.Generator("cpu").manual_seed(seed)
            kw = {}
            if reference is not None:
                self.pose_pipe.set_ip_adapter_scale(likeness)
                kw.update(self._ip_embeds(reference))
            img = self.pose_pipe(prompt=prompt, negative_prompt=negative, image=pose,
                                 width=pose.width, height=pose.height,
                                 num_inference_steps=steps,
                                 guidance_scale=PAINT_GUIDANCE if self.painted else 1.5,
                                 adapter_conditioning_scale=pose_strength,
                                 adapter_conditioning_factor=1.0, generator=g, **kw).images[0]
            return img

    def tidy(self):
        """Give back spare memory between frames (matters on 8 GB cards)."""
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    def unload(self):
        with self.lock:
            self.pipe = self.pose_pipe = None
            self._i2i = None
            self.ip_loaded = False
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Demo engine: placeholder pictures, no AI needed
# ---------------------------------------------------------------------------

class DemoEngine:
    """Draws simple stand-in pictures so the app can be explored before the
    AI is installed. Every picture says clearly that it's a demo."""

    name = "demo"

    def status(self) -> dict:
        return {"engine": "demo", "loaded": True}

    def _rng(self, prompt, seed):
        return random.Random(f"{prompt}|{seed}")

    def _colors(self, r):
        h = r.random()
        def hsv(h, s, v):
            import colorsys
            return tuple(int(c * 255) for c in colorsys.hsv_to_rgb(h % 1, s, v))
        return hsv(h, .55, .85), hsv(h + .5, .6, .6), hsv(h + .1, .3, .95)

    def generate(self, prompt, negative="", width=1024, height=1024, seed=None, tileable="",
                 reference=None, strength=0.55, steps=None, painted=False):
        r = self._rng(prompt, seed)
        main, second, light = self._colors(r)
        if tileable:
            # seamless noise texture
            a = np.zeros((height // 16, width // 16, 3))
            base = np.array(main, float)
            rng = np.random.default_rng(r.randrange(10 ** 6))
            a[:] = base
            spots = rng.random(a.shape[:2])
            a[spots > 0.8] = np.array(light, float)
            a[spots < 0.12] = np.array(second, float)
            img = Image.fromarray(a.astype(np.uint8)).resize((width, height), Image.Resampling.NEAREST)
            return img
        img = Image.new("RGB", (width, height), (255, 255, 255))
        d = ImageDraw.Draw(img)
        if reference is not None:
            img.paste(reference.convert("RGB").resize((width, height), Image.Resampling.NEAREST))
            return img
        u = width / 32
        lower = prompt.lower()
        if any(k in lower for k in ("character", "hero", "knight", "warrior", "wizard", "person", "full body")):
            # simple chunky figure
            d.rectangle([12 * u, 20 * u, 15 * u, 30 * u], fill=second)
            d.rectangle([17 * u, 20 * u, 20 * u, 30 * u], fill=second)
            d.rectangle([10 * u, 11 * u, 22 * u, 21 * u], fill=main)
            d.ellipse([11 * u, 2 * u, 21 * u, 12 * u], fill=light)
            d.rectangle([17 * u, 6 * u, 19 * u, 8 * u], fill=(30, 30, 40))
            d.rectangle([21 * u, 12 * u, 24 * u, 19 * u], fill=light)
        else:
            k = r.randint(0, 2)
            if k == 0:
                d.ellipse([8 * u, 8 * u, 24 * u, 24 * u], fill=main)
                d.ellipse([11 * u, 10 * u, 16 * u, 15 * u], fill=light)
            elif k == 1:
                d.polygon([(16 * u, 4 * u), (27 * u, 26 * u), (5 * u, 26 * u)], fill=main)
                d.rectangle([14 * u, 16 * u, 18 * u, 26 * u], fill=second)
            else:
                d.rectangle([7 * u, 9 * u, 25 * u, 25 * u], fill=main)
                d.rectangle([7 * u, 9 * u, 25 * u, 13 * u], fill=second)
                d.rectangle([14 * u, 13 * u, 18 * u, 18 * u], fill=light)
        return img

    def generate_pose(self, prompt, negative, pose, reference, seed, steps=None,
                      pose_strength=0.9, likeness=0.6, painted=False):
        # Paint the stick figure thickly in the reference's main colour.
        arr = np.asarray(pose.convert("RGB"))
        mask = Image.fromarray(((arr.sum(-1) > 0) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(41))
        col = (90, 90, 160)
        if reference is not None:
            ref = np.asarray(reference.convert("RGBA"))
            solid = ref[..., 3] > 0
            if solid.any():
                col = tuple(int(c) for c in np.median(ref[solid][:, :3], axis=0))
        img = Image.new("RGB", pose.size, (255, 255, 255))
        img.paste(Image.new("RGB", pose.size, col), mask=mask)
        return img

    def unload(self):
        pass


def make_engine():
    """Use the real AI when it's installed and a graphics card is present."""
    if os.environ.get("PSF_DEMO") == "1":
        return DemoEngine()
    info = gpu_info()
    if info.get("ok") and models_present():
        return AIEngine()
    return DemoEngine()
