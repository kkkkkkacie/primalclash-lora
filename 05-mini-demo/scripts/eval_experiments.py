"""LoRA 变体横向评测：同一 prompt × 同一种子 × 同一采样参数，逐组出图并量化。

与 evaluate.py 的区别：evaluate.py 评的是单个 checkpoint 的泛化；
本脚本评的是不同 LoRA 变体之间的横向优劣。

产出：
  experiments/compare/<exp_id>/<scene>.png
  experiments/compare/report.json   # 每组每场景的风格指纹
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

ROOT = Path(__file__).resolve().parent.parent
MODEL = str(ROOT / "models" / "sd15")
EXP = ROOT / "experiments"
OUT = EXP / "compare"

NEG = "blurry, low quality, photorealistic"
STEPS = 20
SEED = 20261207

# 4 类训练集未见场景：风格 + 内容响应同时考察
SCENES = {
    "new_character": "primitive caveman chief with bone horn helmet, oversized head, toon shading, orange palette, 2.5D game art",
    "new_item": "a chunky stone war hammer, bold dark outline, high saturation, 2.5D game item icon, centered",
    "new_scene": "a tribal campfire village at night, isometric view, warm ochre light, cartoon stylized",
    "new_medium": "flat vector app icon of a caveman face, simple shapes, bold colors",
}


def style_metrics(img: Image.Image) -> dict:
    """风格指纹：中心区域 + 排除近中性色背景。与 stability.py 保持一致以保证可比。"""
    w, h = img.size
    cx, cy = int(w * 0.15), int(h * 0.15)
    crop = img.crop((cx, cy, w - cx, h - cy)).convert("RGB")
    a = np.asarray(crop).astype(float)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
    # 排除低饱和近背景像素（浅色或灰色底）
    subject = sat > 0.15
    if subject.sum() < 100:
        subject = np.ones_like(sat, dtype=bool)
    gray = np.asarray(crop.convert("L")).astype(float)
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    return {
        "warm_ratio": round(float(((r > b + 10) & (r > g))[subject].mean()), 4),
        "high_sat_ratio": round(float((sat[subject] > 0.35).mean()), 4),
        "edge_density": round(float((gx + gy) / 2), 2),
        "mean_sat": round(float(sat[subject].mean()), 4),
    }


def build_pipe(device):
    p = StableDiffusionPipeline.from_pretrained(
        MODEL, safety_checker=None, feature_extractor=None,
        requires_safety_checker=False, dtype=torch.float32)
    p.scheduler = DPMSolverMultistepScheduler.from_config(p.scheduler.config)
    return p.to(device)


def render(pipe, prompt, device):
    g = torch.Generator(device=device).manual_seed(SEED)
    return pipe(prompt, negative_prompt=NEG, generator=g,
                num_inference_steps=STEPS, width=512, height=512).images[0]


def load_adapter(pipe, ckpt_dir: Path):
    """用 peft 直接挂载 adapter。

    比手动转 diffusers 格式更稳妥：DoRA 的 magnitude 向量、rsLoRA 的
    alpha/sqrt(r) 缩放都由 peft 自身语义处理，不会在换算中出错，
    且所有变体走同一条加载路径，横向对比才公平。
    """
    from peft import PeftModel
    pipe.unet = PeftModel.from_pretrained(pipe.unet, str(ckpt_dir))
    return pipe


def main():
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    OUT.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    exps = []
    for d in sorted(EXP.iterdir()):
        if not d.is_dir() or d.name in ("compare",) or d.name.startswith("_"):
            continue
        meta_p = d / "train_meta.json"
        ckpt_dir = d / "checkpoints" / "lora_final"
        if meta_p.exists() and (ckpt_dir / "adapter_config.json").exists():
            exps.append((d.name, meta_p, ckpt_dir))

    if only:
        exps = [e for e in exps if e[0] in only]

    print(f"评测 {len(exps)} 组实验", flush=True)

    # 基线：裸模型
    base_dir = OUT / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    report = {"seed": SEED, "steps": STEPS, "scenes": list(SCENES), "groups": {}}

    pipe = build_pipe(device)
    base_imgs = {}
    for scene, prompt in SCENES.items():
        img = render(pipe, prompt, device)
        img.save(base_dir / f"{scene}.png")
        base_imgs[scene] = img
        report["groups"].setdefault("base", {})[scene] = style_metrics(img)
    del pipe
    print("base done", flush=True)

    for eid, meta_p, ckpt_dir in exps:
        meta = json.loads(meta_p.read_text())
        gdir = OUT / eid
        gdir.mkdir(parents=True, exist_ok=True)

        pipe = build_pipe(device)
        pipe = load_adapter(pipe, ckpt_dir)
        for scene, prompt in SCENES.items():
            img = render(pipe, prompt, device)
            img.save(gdir / f"{scene}.png")
            m = style_metrics(img)
            # 与基线的像素差，衡量风格偏离程度
            d = np.asarray(img, dtype=float) - np.asarray(base_imgs[scene], dtype=float)
            m["pixel_diff_vs_base"] = round(float(np.abs(d).mean()), 2)
            report["groups"].setdefault(eid, {})[scene] = m
        del pipe
        print(f"{eid} done (variant={meta['variant']} rank={meta['rank']})", flush=True)

    (OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # 汇总表
    print("\n=== 汇总（4 场景均值）===", flush=True)
    print(f"{'组':<16}{'暖色':<9}{'高饱和':<10}{'边缘':<9}{'像素差':<9}", flush=True)
    for gid, scenes in report["groups"].items():
        vals = list(scenes.values())
        avg = lambda k: sum(v[k] for v in vals) / len(vals)
        # base 组没有 pixel_diff_vs_base，显示 "-"
        pd = f"{avg('pixel_diff_vs_base'):<9.2f}" if "pixel_diff_vs_base" in vals[0] else "-"
        print(f"{gid:<16}{avg('warm_ratio'):<9.3f}{avg('high_sat_ratio'):<10.3f}"
              f"{avg('edge_density'):<9.2f}{pd}", flush=True)
    print(f"\n报告 -> {OUT/'report.json'}", flush=True)


if __name__ == "__main__":
    main()
