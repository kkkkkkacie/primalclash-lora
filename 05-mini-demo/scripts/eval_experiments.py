"""LoRA 变体横向评测：同一 prompt × 3 种子重复采样 × 同一采样参数，逐组出图并量化。

第二轮（2026-12-09）升级：
- 每场景 3 个种子（20261207/20261208/20261209），全部指标输出 mean±std 与 CV；
  "组间差异" 从此有噪声参照系，不再拿单样本点当结论；
- seed0 图像命名与首轮完全兼容（experiments/compare/<组>/<场景>.png），
  额外种子存为 <场景>_s1.png / <场景>_s2.png；
- 像素差改为与同种子裸模型图对比（paired），逐对可比。

与 evaluate.py 的区别：evaluate.py 评的是单个 checkpoint 的泛化；
本脚本评的是不同 LoRA 变体之间的横向优劣。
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
EXP = ROOT / "experiments"
OUT = EXP / "compare"

NEG = "blurry, low quality, photorealistic"
STEPS = 20
# 第三轮：种子 3→5。诊断发现 pixel_diff 组内 CV(0.21-0.29)是 SD 跨种子输出
# 的固有方差(换成布局无关的色方图指标 CV 并不降)，不是指标缺陷——因此唯一
# 有效的降噪手段是增加种子压标准误 + 用配对检验(场景×种子配对，df=n-1)。
SEEDS = [20261207, 20261208, 20261209, 20261210, 20261211]

# 4 类训练集未见场景：风格 + 内容响应同时考察
# new_medium 是"反风格哨兵"：flat vector 与目标风格天然冲突，最能暴露提示词响应丢失
SCENES = {
    "new_character": "primitive caveman chief with bone horn helmet, oversized head, toon shading, orange palette, 2.5D game art",
    "new_item": "a chunky stone war hammer, bold dark outline, high saturation, 2.5D game item icon, centered",
    "new_scene": "a tribal campfire village at night, isometric view, warm ochre light, cartoon stylized",
    "new_medium": "flat vector app icon of a caveman face, simple shapes, bold colors",
}

METRIC_KEYS = ["warm_ratio", "high_sat_ratio", "edge_density", "mean_sat", "pixel_diff_vs_base"]


def style_metrics(img: Image.Image) -> dict:
    """风格指纹：中心区域 + 排除近中性色背景。与 stability.py 保持一致以保证可比。"""
    w, h = img.size
    cx, cy = int(w * 0.15), int(h * 0.15)
    crop = img.crop((cx, cy, w - cx, h - cy)).convert("RGB")
    a = np.asarray(crop).astype(float)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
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


def render(pipe, prompt, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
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


def agg(per_seed: list) -> dict:
    """3 种子聚合：mean/std/CV。键随实际存在字段动态（base 无 pixel_diff）。"""
    keys = [k for k in METRIC_KEYS if k in per_seed[0]]
    out = {"per_seed": per_seed}
    for stat, fn in (("mean", np.mean), ("std", np.std)):
        out[stat] = {k: round(float(fn([m[k] for m in per_seed])), 4) for k in keys}
    out["cv"] = {
        k: round(out["std"][k] / out["mean"][k], 4) if out["mean"][k] else None
        for k in keys
    }
    return out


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

    n_total = (1 + len(exps)) * len(SCENES) * len(SEEDS)
    print(f"评测 {len(exps)} 组实验 × {len(SCENES)} 场景 × {len(SEEDS)} 种子 = {n_total} 张", flush=True)

    base_dir = OUT / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    report = {"seeds": SEEDS, "steps": STEPS, "scenes": SCENES, "groups": {}}

    def scene_file(scene, si):
        return f"{scene}.png" if si == 0 else f"{scene}_s{si}.png"

    def render_or_cached(pipe_factory, gdir, scene, si, seed):
        """断点续跑：图已存在则直接读盘，省掉重复生成（swap 环境下渲染很贵）。"""
        fp = gdir / scene_file(scene, si)
        if fp.exists():
            return Image.open(fp)
        img = render(pipe_factory(), SCENES[scene], device, seed)
        img.save(fp)
        return img

    # 裸模型基准：同 3 种子（后续像素差按种子配对）
    base_imgs = {}
    pipe = build_pipe(device)
    for scene in SCENES:
        per_seed = []
        for si, seed in enumerate(SEEDS):
            img = render_or_cached(lambda: pipe, base_dir, scene, si, seed)
            base_imgs[(scene, si)] = img
            per_seed.append(style_metrics(img))
        report["groups"].setdefault("base", {})[scene] = agg(per_seed)
    del pipe
    print("base done", flush=True)

    for eid, meta_p, ckpt_dir in exps:
        meta = json.loads(meta_p.read_text())
        gdir = OUT / eid
        gdir.mkdir(parents=True, exist_ok=True)

        all_cached = all((gdir / scene_file(sc, si)).exists()
                         for sc in SCENES for si in range(len(SEEDS)))
        if all_cached:
            print(f"{eid} 图已齐全，跳过加载 adapter", flush=True)
            pipe = None
        else:
            pipe = build_pipe(device)
            pipe = load_adapter(pipe, ckpt_dir)

        def get_pipe():
            nonlocal pipe
            if pipe is None:
                p = build_pipe(device)
                pipe = load_adapter(p, ckpt_dir)
            return pipe

        for scene in SCENES:
            per_seed = []
            for si, seed in enumerate(SEEDS):
                img = render_or_cached(get_pipe, gdir, scene, si, seed)
                m = style_metrics(img)
                # 与同种子裸模型图的像素差（paired，逐种子可比）
                d = np.asarray(img, dtype=float) - np.asarray(base_imgs[(scene, si)], dtype=float)
                m["pixel_diff_vs_base"] = round(float(np.abs(d).mean()), 2)
                per_seed.append(m)
            report["groups"].setdefault(eid, {})[scene] = agg(per_seed)
        if pipe is not None:
            del pipe
        print(f"{eid} done (variant={meta['variant']} rank={meta['rank']})", flush=True)

    (OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # 汇总表（4 场景 × 3 种子 的 mean±std）
    print("\n=== 汇总（4 场景 × 3 种子 均值±std）===", flush=True)
    print(f"{'组':<16}{'暖色':<18}{'高饱和':<18}{'边缘':<16}{'像素差':<18}", flush=True)
    for gid, scenes in report["groups"].items():
        all_seed = [m for sc in scenes.values() for m in sc["per_seed"]]
        def cell(k):
            vals = [m[k] for m in all_seed]
            return f"{np.mean(vals):.3f}±{np.std(vals):.3f}"
        pd_cell = cell("pixel_diff_vs_base") if "pixel_diff_vs_base" in all_seed[0] else "-"
        print(f"{gid:<16}{cell('warm_ratio'):<18}{cell('high_sat_ratio'):<18}"
              f"{cell('edge_density'):<16}{pd_cell:<18}", flush=True)
    print(f"\n报告 -> {OUT/'report.json'}", flush=True)


if __name__ == "__main__":
    main()
