"""固定种子与 prompt，分别用裸模型和 LoRA 出图，生成前后对比。"""
import json
import torch
from pathlib import Path
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

ROOT = Path(__file__).resolve().parent.parent
MODEL = str(ROOT / "models" / "sd15")
LORA = ROOT / "output" / "primalclash_mini_lora_diffusers.safetensors"
OUT = ROOT / "output"
if not OUT.exists():
    OUT.mkdir(parents=True, exist_ok=True)

PROMPT = (
    "primitive caveman warrior character, oversized head, thick sturdy limbs, "
    "rough animal-skin tunic, bone necklace, holding a stone axe, "
    "warm ochre terracotta palette, high-saturation blue and gold accents, "
    "bold clean color blocks, toon shading, 2.5D strategy game concept art, "
    "isolated full body, plain light background"
)
NEG = "low quality, blurry, text, watermark, photo, realistic"
SEED = 20261207
STEPS = 20


def build_pipe():
    p = StableDiffusionPipeline.from_pretrained(
        MODEL, safety_checker=None, feature_extractor=None,
        requires_safety_checker=False, torch_dtype=torch.float32,
    )
    p.scheduler = DPMSolverMultistepScheduler.from_config(p.scheduler.config)
    return p


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    gen = torch.Generator(device=device).manual_seed(SEED)

    print("=== 裸模型出图 ===", flush=True)
    pipe = build_pipe().to(device)
    img_base = pipe(PROMPT, negative_prompt=NEG, generator=gen,
                    num_inference_steps=STEPS, width=512, height=512).images[0]
    img_base.save(OUT / "compare_base.png")
    del pipe

    print("=== 加载 LoRA 出图 ===", flush=True)
    pipe = build_pipe().to(device)
    pipe.load_lora_weights(str(LORA))
    pipe.fuse_lora()
    gen2 = torch.Generator(device=device).manual_seed(SEED)
    img_lora = pipe(PROMPT, negative_prompt=NEG, generator=gen2,
                    num_inference_steps=STEPS, width=512, height=512).images[0]
    img_lora.save(OUT / "compare_lora.png")

    meta = {
        "prompt": PROMPT, "negative_prompt": NEG, "seed": SEED,
        "steps": STEPS, "lora_file": str(LORA),
    }
    (OUT / "compare_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print("DONE: compare_base.png / compare_lora.png", flush=True)


if __name__ == "__main__":
    main()
