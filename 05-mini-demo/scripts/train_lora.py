"""Minimal SD1.5 LoRA trainer for Apple Silicon (MPS).

基于 diffusers + peft，无 Kohya 依赖。支持多种 LoRA 变体做对照实验：
  baseline  标准 LoRA（注意力层）
  attn_ffn  注意力 + FFN 全线性层注入
  dora      DoRA（幅值-方向分解）
  rslora    rsLoRA（alpha/sqrt(r) 缩放）
  pissa     PiSSA（SVD 主成分初始化）
  olora     OLoRA（QR 正交初始化）

用法：
  python train_lora.py --steps 300 --rank 8 --variant baseline --out_dir experiments/E0_baseline
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from diffusers import StableDiffusionPipeline, DDPMScheduler
from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
MODEL_ID = str(ROOT / "models" / "sd15")
TRIGGER = "primalclash_style"

# 各变体注入的模块
ATTN_MODULES = ["to_q", "to_k", "to_v", "to_out.0"]
FFN_MODULES = ["ff.net.0.proj", "ff.net.2"]


def load_pixels(path: Path, flip: bool = False) -> torch.Tensor:
    """读图 -> CHW float32 [-1,1]，不依赖 torchvision。"""
    image = Image.open(path).convert("RGB")
    if flip:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
    arr = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous().unsqueeze(0)


def build_lora_config(variant: str, rank: int) -> LoraConfig:
    """按变体返回 LoraConfig。每组只改一个变量，其余保持基线一致。"""
    common = dict(r=rank, lora_alpha=rank * 2, lora_dropout=0.0)

    if variant == "baseline":
        return LoraConfig(target_modules=ATTN_MODULES, **common)
    if variant == "attn_ffn":
        return LoraConfig(target_modules=ATTN_MODULES + FFN_MODULES, **common)
    if variant == "dora":
        return LoraConfig(target_modules=ATTN_MODULES, use_dora=True, **common)
    if variant == "rslora":
        return LoraConfig(target_modules=ATTN_MODULES, use_rslora=True, **common)
    if variant == "pissa":
        return LoraConfig(target_modules=ATTN_MODULES, init_lora_weights="pissa", **common)
    if variant == "olora":
        return LoraConfig(target_modules=ATTN_MODULES, init_lora_weights="olora", **common)
    raise ValueError(f"unknown variant: {variant}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--variant", default="baseline",
                        choices=["baseline", "attn_ffn", "dora", "rslora", "pissa", "olora"])
    parser.add_argument("--out_dir", default="", help="实验输出目录（相对 05-mini-demo）")
    parser.add_argument("--hflip", action="store_true", help="奇数索引样本水平翻转（数据增强）")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    # 输出目录：默认沿用旧路径，指定 out_dir 时完全隔离
    if args.out_dir:
        out = ROOT / args.out_dir
        ckpt = out / "checkpoints"
        out.mkdir(parents=True, exist_ok=True)
        ckpt.mkdir(parents=True, exist_ok=True)
    else:
        out, ckpt = ROOT / "output", ROOT / "checkpoints"
        for d in (out, ckpt):
            if not d.exists():
                d.mkdir(parents=True, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32
    print(f"device={device} variant={args.variant} rank={args.rank} steps={args.steps}", flush=True)

    print(f"loading model from {MODEL_ID}", flush=True)
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID, safety_checker=None, feature_extractor=None,
        requires_safety_checker=False,
    )
    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder.to(device, dtype)
    vae = pipe.vae.to(device, dtype)
    unet = pipe.unet.to(device, dtype)
    noise_scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
    del pipe

    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    unet.requires_grad_(False)

    lora_config = build_lora_config(args.variant, args.rank)
    unet = get_peft_model(unet, lora_config)
    n_trainable = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    unet.print_trainable_parameters()

    # —— 预计算 latent 与文本 embedding，之后释放 VAE/text_encoder ——
    # M1 16GB 下三份 fp32 权重常驻会触发 swap 风暴（实测慢 12 倍）。
    # 9 张小图预计算只需几秒，但每步省掉 VAE+TE 前向，训练时只留 UNet 在显存/内存里。
    paths = sorted(DATA.glob("*.png"))
    if not paths:
        raise RuntimeError(f"No images found in {DATA}")
    latents_all, embeds_all = [], []
    with torch.no_grad():
        for p in paths:
            caption = p.with_suffix(".txt").read_text(encoding="utf-8").strip()
            px = load_pixels(p, flip=args.hflip and len(latents_all) % 2 == 1).to(device, dtype)
            latents_all.append(vae.encode(px).latent_dist.sample().squeeze(0))
            tokens = tokenizer(
                caption, padding="max_length",
                max_length=tokenizer.model_max_length, truncation=True,
                return_tensors="pt",
            ).input_ids.to(device)
            embeds_all.append(text_encoder(tokens)[0].squeeze(0))
    # 释放编码器和原图管道，回收内存
    del vae, text_encoder
    import gc
    gc.collect()
    latents_all = torch.stack(latents_all)
    embeds_all = torch.stack(embeds_all)
    print(f"precomputed {len(paths)} latents; released VAE + text_encoder", flush=True)

    n = latents_all.shape[0]
    indices = list(range(n))

    optimizer = torch.optim.AdamW(
        [p for p in unet.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-4,
    )

    unet.train()
    import random
    rng = random.Random(args.seed)
    step = 0
    log = []
    t0 = time.time()
    print(f"training {args.steps} steps on {len(paths)} images...", flush=True)

    while step < args.steps:
        rng.shuffle(indices)
        for i in indices:
            if step >= args.steps:
                break
            latents = latents_all[i:i + 1].to(device) * 0.18215
            encoder_hidden_states = embeds_all[i:i + 1].to(device)

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],), device=device,
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            noise_pred = unet(
                noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states,
            ).sample
            loss = torch.nn.functional.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 10 == 0:
                elapsed = time.time() - t0
                print(f"step {step:4d}/{args.steps} loss={loss.item():.5f} "
                      f"elapsed={elapsed/60:.1f}min", flush=True)
                log.append({"step": step, "loss": loss.item()})

            if args.save_every > 0 and (step + 1) % args.save_every == 0:
                p = ckpt / f"lora_step{step+1}"
                unet.save_pretrained(p)
                print(f"  saved -> {p}", flush=True)

            step += 1

    final = ckpt / "lora_final"
    unet.save_pretrained(final)

    from safetensors.torch import save_file
    state = {k: v.detach().to("cpu") for k, v in unet.state_dict().items() if "lora_" in k}
    lora_path = out / "lora_raw.safetensors"
    save_file(state, str(lora_path))

    meta = {
        "variant": args.variant,
        "rank": args.rank,
        "alpha": args.rank * 2,
        "steps": args.steps,
        "lr": args.lr,
        "batch": args.batch,
        "hflip": args.hflip,
        "seed": args.seed,
        "trainable_params": n_trainable,
        "train_minutes": round((time.time() - t0) / 60, 1),
        "final_loss": log[-1]["loss"] if log else None,
        "lora_raw": str(lora_path.relative_to(ROOT)),
    }
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    (out / "train_log.json").write_text(json.dumps(log, indent=2))

    print(f"\nDone. variant={args.variant} params={n_trainable:,} "
          f"time={meta['train_minutes']}min", flush=True)
    print(f"weights -> {lora_path}", flush=True)


if __name__ == "__main__":
    main()
