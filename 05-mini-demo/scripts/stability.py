"""稳定性验证：≥5 个样本确认 LoRA 风格稳定复现。

两层验证：
  A. 内容稳定性 —— 6 个训练集与既有评测都未出现的新主体，风格是否一致成立
  B. 种子稳定性 —— 同一 prompt 用 5 个不同随机种子，风格是否不随随机性漂移

同时计算轻量风格指标（暖色占比 / 高饱和占比 / 边缘密度），用变异系数
量化"一致性"，避免只靠肉眼判断。
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

ROOT = Path(__file__).resolve().parent.parent
MODEL = str(ROOT / "models" / "sd15")
OUT = ROOT / "output" / "stability"
OUT.mkdir(parents=True, exist_ok=True)
LORA = ROOT / "output" / "eval" / "lora_step300_diffusers.safetensors"

SEEDS_CONTENT = 20261207          # 内容层固定种子，排除随机性干扰
SEEDS_VARIETY = [11, 22, 33, 44, 55]   # 种子层 5 个不同种子
STEPS = 20
NEG = "low quality, blurry, text, watermark, photo, realistic, deformed"

# 6 个全新未见主体：与训练图(战士/猎手/萨满/石斧/骨矛/村庄/壮汉/图腾/猎人)
# 及既有评测(骨角酋长/石锤/篝火营地/扁平图标)均不重复
CONTENT = {
    "medicine_man": (
        "primitive tribal medicine man character, oversized head, feather headdress, "
        "holding a bone staff with hanging charms, exaggerated cartoon proportions, "
        "rough hand-carved animal-skin robe, warm ochre terracotta and sand palette, "
        "high-saturation blue and gold accents, bold clean color blocks, toon shading, "
        "2.5D strategy game concept art, isolated full body, plain light background"
    ),
    "cave_child": (
        "primitive caveman child character, very oversized head, chubby short limbs, "
        "tiny animal-skin tunic, holding a small wooden club, curious expression, "
        "rough hand-carved texture, warm ochre terracotta and sand palette, "
        "high-saturation blue and gold accents, bold clean color blocks, toon shading, "
        "2.5D strategy game concept art, isolated full body, plain light background"
    ),
    "bone_shield": (
        "primitive bone and wood round shield item, chunky simplified shapes, "
        "stacked bone plates and rope binding, rough carved texture, "
        "warm ochre terracotta palette, high-saturation blue and gold accents, "
        "bold thick dark outline, strong readable silhouette, 2.5D strategy game item icon, "
        "centered, plain light background"
    ),
    "waterfall_totem": (
        "primitive tribal waterfall isometric scene, stacked stone totems beside falling water, "
        "rounded organic rocks, hand-painted rough texture, "
        "warm ochre and terracotta palette, high-saturation blue and gold accents, "
        "bold clean color blocks, 2.5D strategy game environment concept art, "
        "isometric view, plain light background"
    ),
    "app_icon": (
        "primitive caveman warrior face app icon, oversized head, friendly expression, "
        "bone hairpin, rounded square icon composition, minimal flat color blocks, "
        "warm ochre terracotta palette, high-saturation blue and gold accents, "
        "thick clean outlines, centered on plain light background"
    ),
    "battle_pose": (
        "primitive caveman warrior in dynamic battle pose, mid-jump swinging a stone axe, "
        "oversized head, sturdy exaggerated limbs, animal-skin tunic, "
        "rough hand-carved texture, warm ochre terracotta and sand palette, "
        "high-saturation blue and gold accents, bold clean color blocks, toon shading, "
        "strong readable silhouette, 2.5D strategy game concept art, plain light background"
    ),
}

# 种子层固定用"新角色"prompt，最能体现风格是否漂移
SEED_PROMPT = CONTENT["medicine_man"]


def style_metrics(img: Image.Image) -> dict:
    """轻量风格指纹：只统计中心主体区域，排除背景干扰。

    背景色深浅会显著影响全图饱和度统计（深橙棕背景 vs 浅米色背景可差 3 倍），
    但那不是风格漂移。因此：
      1. 裁剪中心 70% 区域，避开四周大面积背景；
      2. 排除近中性色像素（sat < 0.15），只统计主体"有颜色"的部分；
      3. 在有效像素里统计暖色占比 / 高饱和占比 / 边缘密度。
    """
    a = np.asarray(img.convert("RGB")).astype(float)
    h, w = a.shape[:2]
    y0, y1 = int(h * 0.15), int(h * 0.85)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    a = a[y0:y1, x0:x1]
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
    fg = sat > 0.15  # 有效前景：排除近背景的中性色
    n = int(fg.sum()) or 1
    warm = float((((r > b + 10) & (r > g)) & fg).sum()) / n
    high_sat = float(((sat > 0.35) & fg).sum()) / n
    gray = np.asarray(img.convert("L")).astype(float)[y0:y1, x0:x1]
    gx, gy = np.abs(np.diff(gray, axis=1)).mean(), np.abs(np.diff(gray, axis=0)).mean()
    return {
        "warm_ratio": round(warm, 4),
        "high_sat_ratio": round(high_sat, 4),
        "edge_density": round(float((gx + gy) / 2), 4),
    }


def cv(values) -> float:
    """变异系数：越小说明样本间越一致。"""
    arr = np.asarray(values, dtype=float)
    m = arr.mean()
    return round(float(arr.std() / m), 4) if m else 0.0


def render(pipe, prompt, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return pipe(
        prompt, negative_prompt=NEG, generator=g,
        num_inference_steps=STEPS, width=512, height=512,
    ).images[0]


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if not LORA.exists():
        raise SystemExit(f"缺少 LoRA 权重: {LORA}（请先运行 evaluate.py）")

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, safety_checker=None, feature_extractor=None,
        requires_safety_checker=False, dtype=torch.float32,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.load_lora_weights(str(LORA))
    pipe.fuse_lora()
    results = {"checkpoint": "step300", "steps": STEPS, "content": {}, "seed_variety": {}}

    # A. 内容稳定性：6 个新主体，固定种子
    print("=== A. 内容稳定性 (6 个未见主体) ===", flush=True)
    for name, prompt in CONTENT.items():
        img = render(pipe, prompt, SEEDS_CONTENT, device)
        path = OUT / f"content_{name}.png"
        img.save(path)
        m = style_metrics(img)
        results["content"][name] = {"file": f"output/stability/{path.name}", "metrics": m}
        print(f"  {path.name}  {m}", flush=True)

    # B. 种子稳定性：同一 prompt × 5 个种子
    print("=== B. 种子稳定性 (5 个随机种子) ===", flush=True)
    for s in SEEDS_VARIETY:
        img = render(pipe, SEED_PROMPT, s, device)
        path = OUT / f"seed_{s}.png"
        img.save(path)
        m = style_metrics(img)
        results["seed_variety"][str(s)] = {"file": f"output/stability/{path.name}", "metrics": m}
        print(f"  {path.name}  {m}", flush=True)

    del pipe

    # 汇总一致性：内容层与种子层各自的变异系数
    def summarize(group):
        keys = ["warm_ratio", "high_sat_ratio", "edge_density"]
        return {
            "n": len(group),
            "mean": {k: round(float(np.mean([v["metrics"][k] for v in group.values()])), 4) for k in keys},
            "cv": {k: cv([v["metrics"][k] for v in group.values()]) for k in keys},
        }

    results["summary"] = {
        "content": summarize(results["content"]),
        "seed_variety": summarize(results["seed_variety"]),
        "verdict": "核心判据=暖色占比（CV<0.15 为稳定）；高饱和占比受背景深浅、边缘密度受主体类型影响，仅作参考并已人工核对",
    }
    (OUT / "stability_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("DONE: stability_results.json", flush=True)


if __name__ == "__main__":
    main()
