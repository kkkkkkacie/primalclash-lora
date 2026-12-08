"""Mini LoRA 增强评测：多 checkpoint × 多未见 prompt + 权重强度扫描。

用训练集没出现过的主体/场景/媒介测试泛化，避免"背训练图"的假象。
输出按 checkpoint 分目录，供 make_demo.py 组装成评测画廊。
"""
import json
import sys
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_lora import convert

ROOT = Path(__file__).resolve().parent.parent
MODEL = str(ROOT / "models" / "sd15")
EVAL = ROOT / "output" / "eval"
CKPT = ROOT / "checkpoints"
EVAL.mkdir(parents=True, exist_ok=True)

SEED = 20261207
STEPS = 20
NEG = "low quality, blurry, text, watermark, photo, realistic, deformed"

# 4 个训练集未出现的测试场景（新角色 / 新道具 / 新场景 / 新媒介）
PROMPTS = {
    "new_character": (
        "primitive caveman chief character, oversized head, wearing a horned bone helmet, "
        "exaggerated cartoon proportions, rough animal-skin cape, warm ochre terracotta palette, "
        "high-saturation blue and gold accents, bold clean color blocks, toon shading, "
        "2.5D strategy game concept art, isolated full body, plain light background"
    ),
    "new_item": (
        "primitive stone hammer weapon item, chunky simplified shapes, rough carved stone head, "
        "rope-wrapped wooden handle, warm ochre terracotta palette, high-saturation blue and gold accents, "
        "bold thick dark outline, strong readable silhouette, 2.5D strategy game item icon, "
        "centered, plain light background"
    ),
    "new_scene": (
        "primitive tribal campfire isometric scene, rounded organic rocks, bone totems around fire, "
        "hand-painted rough texture, warm ochre and terracotta palette, high-saturation blue and gold accents, "
        "bold clean color blocks, 2.5D strategy game environment concept art, isometric view, plain light background"
    ),
    "new_medium": (
        "primitive caveman warrior flat vector icon, oversized head, stone axe, "
        "warm ochre terracotta palette, high-saturation blue and gold accents, "
        "minimal flat color blocks, thick clean outlines, centered on plain light background"
    ),
}

CHECKPOINTS = {
    "step100": CKPT / "lora_step100" / "adapter_model.safetensors",
    "step200": CKPT / "lora_step200" / "adapter_model.safetensors",
    "step300": CKPT / "lora_step300" / "adapter_model.safetensors",
}


def build_pipe(device):
    p = StableDiffusionPipeline.from_pretrained(
        MODEL, safety_checker=None, feature_extractor=None,
        requires_safety_checker=False, dtype=torch.float32,
    )
    p.scheduler = DPMSolverMultistepScheduler.from_config(p.scheduler.config)
    return p.to(device)


def render(pipe, prompt, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    return pipe(prompt, negative_prompt=NEG, generator=g,
                num_inference_steps=STEPS, width=512, height=512).images[0]


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    results = {"prompts": PROMPTS, "seed": SEED, "steps": STEPS, "renders": {}}

    # 1) 裸模型基线（所有 prompt 各一张）
    print("=== 裸模型基线 ===", flush=True)
    pipe = build_pipe(device)
    base_dir = EVAL / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    for name, prompt in PROMPTS.items():
        img = render(pipe, prompt, SEED, device)
        img.save(base_dir / f"{name}.png")
        results["renders"].setdefault("base", {})[name] = f"eval/base/{name}.png"
        print(f"  base/{name}.png", flush=True)
    del pipe

    # 2) 各 checkpoint × 各 prompt
    for ck_name, src in CHECKPOINTS.items():
        if not src.exists():
            print(f"skip {ck_name}: no weights", flush=True)
            continue
        print(f"=== {ck_name} ===", flush=True)
        dst = EVAL / f"lora_{ck_name}_diffusers.safetensors"
        n = convert(src, dst, alpha=16.0, rank=8.0)
        print(f"  converted {n} keys", flush=True)

        pipe = build_pipe(device)
        pipe.load_lora_weights(str(dst))
        pipe.fuse_lora()
        out_dir = EVAL / f"lora_{ck_name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for pname, prompt in PROMPTS.items():
            img = render(pipe, prompt, SEED, device)
            img.save(out_dir / f"{pname}.png")
            results["renders"].setdefault(ck_name, {})[pname] = f"eval/lora_{ck_name}/{pname}.png"
            print(f"  lora_{ck_name}/{pname}.png", flush=True)
        del pipe

    # 3) 权重强度扫描（step300，0.4 / 0.7 / 1.0）
    # 用不同缩放的权重文件分别加载，比动态改 scale 可靠
    print("=== 权重强度扫描 (step300) ===", flush=True)
    scan_dir = EVAL / "strength"
    scan_dir.mkdir(parents=True, exist_ok=True)
    src300 = CHECKPOINTS["step300"]
    scan_prompt = PROMPTS["new_character"]
    base300 = EVAL / "lora_step300_diffusers.safetensors"
    state300 = load_file(str(base300))
    for w in (0.4, 0.7, 1.0):
        scaled = {k: (v * w if "lora_B" in k else v) for k, v in state300.items()}
        wpath = scan_dir / f"w{w}.safetensors"
        save_file(scaled, str(wpath))
        pipe = build_pipe(device)
        pipe.load_lora_weights(str(wpath))
        pipe.fuse_lora()
        img = render(pipe, scan_prompt, SEED, device)
        img.save(scan_dir / f"w{w}.png")
        results["renders"].setdefault("strength", {})[str(w)] = f"eval/strength/w{w}.png"
        print(f"  strength/w{w}.png", flush=True)
        del pipe

    (EVAL / "eval_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("DONE: eval_results.json", flush=True)


if __name__ == "__main__":
    main()
