"""Runs the real AI code path end to end with tiny random models on the CPU.

The pictures are noise, but this proves the loading, the style/speed
add-ons, seamless mode, img2img and the pose-guided animation all wire up.
Skipped when PyTorch / diffusers aren't installed (e.g. in quick CI runs).
"""
import json

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")


def _tokenizer(path):
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    chars = [chr(c) for c in cs]
    vocab = {c: i for i, c in enumerate(chars)}
    for c in chars:
        vocab[c + "</w>"] = len(vocab)
    vocab["<|startoftext|>"] = len(vocab)
    vocab["<|endoftext|>"] = len(vocab)
    path.mkdir(parents=True)
    (path / "vocab.json").write_text(json.dumps(vocab))
    (path / "merges.txt").write_text("#version: 0.2\n")
    from transformers import CLIPTokenizer
    tok = CLIPTokenizer(str(path / "vocab.json"), str(path / "merges.txt"), pad_token="<|endoftext|>", model_max_length=77)
    tok.save_pretrained(str(path))


def build_tiny_models(root):
    from diffusers import (AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline, T2IAdapter,
                           UNet2DConditionModel)
    from peft import LoraConfig, get_peft_model_state_dict
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64), layers_per_block=2, sample_size=32, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        attention_head_dim=(2, 4), use_linear_projection=True, addition_embed_type="text_time",
        addition_time_embed_dim=8, transformer_layers_per_block=(1, 2), projection_class_embeddings_input_dim=80,
        cross_attention_dim=64, norm_num_groups=1)
    vae = AutoencoderKL(block_out_channels=[32, 64], in_channels=3, out_channels=3,
                        down_block_types=["DownEncoderBlock2D"] * 2, up_block_types=["UpDecoderBlock2D"] * 2,
                        latent_channels=4, sample_size=128, norm_num_groups=1)
    cfg = dict(bos_token_id=0, eos_token_id=2, hidden_size=32, intermediate_size=37, layer_norm_eps=1e-05,
               num_attention_heads=4, num_hidden_layers=5, pad_token_id=1, vocab_size=1000, hidden_act="gelu",
               projection_dim=32)
    te = CLIPTextModel(CLIPTextConfig(**cfg))
    te2 = CLIPTextModelWithProjection(CLIPTextConfig(**cfg))
    _tokenizer(root / "tok")
    tok = CLIPTokenizer.from_pretrained(str(root / "tok"))
    sched = EulerDiscreteScheduler(beta_start=0.00085, beta_end=0.012, steps_offset=1, beta_schedule="scaled_linear",
                                   timestep_spacing="leading")
    pipe = StableDiffusionXLPipeline(vae=vae, text_encoder=te, text_encoder_2=te2, tokenizer=tok, tokenizer_2=tok,
                                     unet=unet, scheduler=sched)
    pipe.save_pretrained(str(root / "sdxl"), variant="fp16")
    vae.save_pretrained(str(root / "vae"))
    # two LoRA files in the usual format
    for key, fname in (("lcm", "pytorch_lora_weights.safetensors"), ("pixel", "pixel-art-xl.safetensors")):
        u = UNet2DConditionModel.from_pretrained(str(root / "sdxl"), subfolder="unet", variant="fp16")
        u.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=["to_q", "to_k", "to_v", "to_out.0"],
                                 init_lora_weights=False))
        layers = get_peft_model_state_dict(u)
        StableDiffusionXLPipeline.save_lora_weights(str(root / key), unet_lora_layers=layers, weight_name=fname)
    T2IAdapter(in_channels=3, channels=[32, 64], num_res_blocks=2, downscale_factor=4,
               adapter_type="full_adapter_xl").save_pretrained(str(root / "pose"))
    for key in ("sdxl", "vae", "lcm", "pixel", "pose", "ipadapter"):
        (root / key).mkdir(exist_ok=True)
        (root / key / ".complete").write_text("ok")


def test_ai_engine_with_tiny_models(tmp_path, monkeypatch):
    monkeypatch.setenv("PSF_DATA", str(tmp_path / "data"))
    from forge import anim, engine, paths, pixel
    build_tiny_models(paths.models_dir())
    assert engine.models_present()
    eng = engine.AIEngine()
    eng.device = "cpu"
    img = eng.generate("pixel art knight", "blurry", width=128, height=128, seed=1)
    assert img.size == (128, 128)
    again = eng.generate("pixel art knight", "blurry", width=128, height=128, seed=1)
    assert list(img.getdata())[:50] == list(again.getdata())[:50]  # same seed, same picture
    tex = eng.generate("grass", "", width=128, height=128, seed=2, tileable="xy")
    assert tex.size == (128, 128)
    ref = eng.generate("knight", "", width=128, height=128, seed=3, reference=img, strength=0.6)
    assert ref.size == (128, 128)
    pose = anim.draw_pose(anim.pose_frames("walk", 8)[0], size=128)
    fr = eng.generate_pose("knight walking", "", pose, None, seed=4)
    assert fr.size == (128, 128)
    # the normal txt2img still works after using the pose pipeline
    assert eng.generate("knight", "", width=128, height=128, seed=5).size == (128, 128)
    spr = pixel.make_sprite(fr, 32, 32)
    assert spr.size == (32, 32)
    # painted mode switches the add-ons off and back on
    p = eng.generate("painted knight", "", width=128, height=128, seed=1, painted=True, steps=2)
    assert p.size == (128, 128) and eng.painted
    back = eng.generate("pixel art knight", "blurry", width=128, height=128, seed=1)
    assert not eng.painted and list(back.getdata())[:50] == list(img.getdata())[:50]
    assert eng.generate_pose("knight walking", "", pose, None, seed=4, painted=True, steps=2).size == (128, 128)
