"""补完稳定性评测：补生成缺失的 seed_55，并用修正后的指标重算全部样本。

背景：首次运行时 seed_55 因进程中断未生成；且原指标统计全图，被背景色误导。
本脚本只重渲染缺失图（省时），然后用 stability.style_metrics 重算所有指标。
"""
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stability import (
    CONTENT, SEED_PROMPT, SEEDS_VARIETY, SEEDS_CONTENT,
    STEPS, NEG, MODEL, ROOT, OUT, LORA, render, style_metrics, cv,
)

results = {"checkpoint": "step300", "steps": STEPS, "content": {}, "seed_variety": {}}

# 1) 补缺失的图（只渲染不存在的）
missing = [s for s in SEEDS_VARIETY if not (OUT / f"seed_{s}.png").exists()]
missing += [n for n in CONTENT if not (OUT / f"content_{n}.png").exists()]
if missing:
    print(f"补渲染 {len(missing)} 张: {missing}", flush=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, safety_checker=None, feature_extractor=None,
        requires_safety_checker=False, dtype=torch.float32,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.load_lora_weights(str(LORA))
    pipe.fuse_lora()
    for s in SEEDS_VARIETY:
        p = OUT / f"seed_{s}.png"
        if not p.exists():
            render(pipe, SEED_PROMPT, s, device).save(p)
            print(f"  {p.name}", flush=True)
    for n, prompt in CONTENT.items():
        p = OUT / f"content_{n}.png"
        if not p.exists():
            render(pipe, prompt, SEEDS_CONTENT, device).save(p)
            print(f"  {p.name}", flush=True)
    del pipe
else:
    print("无缺失图，直接重算指标", flush=True)

# 2) 用修正后的指标重算全部（中心区域 + 排除背景色）
for n in CONTENT:
    img = Image.open(OUT / f"content_{n}.png")
    results["content"][n] = {
        "file": f"output/stability/content_{n}.png",
        "metrics": style_metrics(img),
    }
for s in SEEDS_VARIETY:
    img = Image.open(OUT / f"seed_{s}.png")
    results["seed_variety"][str(s)] = {
        "file": f"output/stability/seed_{s}.png",
        "metrics": style_metrics(img),
    }

def summarize(group):
    keys = ["warm_ratio", "high_sat_ratio", "edge_density"]
    return {
        "n": len(group),
        "mean": {k: round(float(sum(v["metrics"][k] for v in group.values()) / len(group)), 4) for k in keys},
        "cv": {k: cv([v["metrics"][k] for v in group.values()]) for k in keys},
    }

results["summary"] = {
    "content": summarize(results["content"]),
    "seed_variety": summarize(results["seed_variety"]),
    "metric_note": "指标基于中心 70% 区域且排除近中性色背景；CV<0.15 视为风格一致",
}
(OUT / "stability_results.json").write_text(
    json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
)
print("DONE: stability_results.json", flush=True)
for layer in ("content", "seed_variety"):
    print(f"  {layer}: n={results['summary'][layer]['n']} cv={results['summary'][layer]['cv']}", flush=True)
