"""Minimal SD1.5 LoRA trainer for Apple Silicon (MPS).
基于 diffusers + peft，无 Kohya 依赖。适合 mini demo 跑通完整闭环。
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import numpy as np
from diffusers import StableDiffusionPipeline, DDPMScheduler
from peft import LoraConfig, get_peft_model
from transformers import CLIPTokenizer, CLIPTextModel


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
OUT = ROOT / "output"
CKPT = ROOT / "checkpoints"
for _d in (OUT, CKPT):
    if not _d.exists():
        _d.mkdir(parents=True, exist_ok=True)

MODEL_ID = str(Path(__file__).resolve().parent.parent / "models" / "sd15")
TRIGGER = "primalclash_style"


class StyleDataset(Dataset):
    def __init__(self, data_dir, tokenizer):
        self.paths = sorted(data_dir.glob("*.png"))
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        caption = p.with_suffix(".txt").read_text(encoding="utf-8").strip()
        image = Image.open(p).convert("RGB")
        # HWC uint8 -> CHG float32 [-1, 1]，不依赖 torchvision
        arr = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        image = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        tokens = self.tokenizer(
            caption,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        return {
            "pixel_values": image,
            "input_ids": tokens.input_ids[0],
        }


def collate(batch):
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--save_every", type=int, default=100)
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32
    print(f"device={device} dtype={dtype}")

    # 加载组件（一次加载完整管线再取组件，避免重复读盘）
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

    # LoRA 注入 UNet 注意力层
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        lora_dropout=0.0,
    )
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    dataset = StyleDataset(DATA, tokenizer)
    if len(dataset) == 0:
        raise RuntimeError(f"No images found in {DATA}")
    dataloader = DataLoader(dataset, batch_size=args.batch, shuffle=True, collate_fn=collate)

    optimizer = torch.optim.AdamW(
        [p for p in unet.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-4,
    )

    unet.train()
    step = 0
    log = []
    t0 = time.time()
    print(f"training {args.steps} steps on {len(dataset)} images...")

    while step < args.steps:
        for batch in dataloader:
            if step >= args.steps:
                break
            pixel_values = batch["pixel_values"].to(device, dtype)
            input_ids = batch["input_ids"].to(device)

            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample() * 0.18215
                encoder_hidden_states = text_encoder(input_ids)[0]

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],), device=device,
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            noise_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=encoder_hidden_states,
            ).sample
            loss = torch.nn.functional.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 10 == 0:
                elapsed = time.time() - t0
                print(f"step {step:4d}/{args.steps} loss={loss.item():.5f} "
                      f"elapsed={elapsed/60:.1f}min")
                log.append({"step": step, "loss": loss.item()})

            if args.save_every > 0 and (step + 1) % args.save_every == 0:
                p = CKPT / f"lora_step{step+1}"
                unet.save_pretrained(p)
                print(f"  saved -> {p}")

            step += 1

    # 保存最终权重
    final = CKPT / "lora_final"
    unet.save_pretrained(final)

    # 保存 LoRA 为 diffusers 可加载的 safetensors
    from safetensors.torch import save_file
    state = {k: v.detach().to("cpu") for k, v in unet.state_dict().items()
             if "lora_" in k}
    save_file(state, str(OUT / "primalclash_mini_lora.safetensors"))

    (OUT / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"\nDone. final weights -> {final}")
    print(f"standalone safetensors -> {OUT / 'primalclash_mini_lora.safetensors'}")


if __name__ == "__main__":
    main()
