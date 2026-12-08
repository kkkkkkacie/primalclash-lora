"""把 peft 原生 LoRA 权重转为 diffusers load_lora_weights 可识别格式。

peft 键名: base_model.model.<module>.lora_A.default.weight
diffusers: unet.<module>.lora_A.weight
训练时 lora_alpha/rank 决定缩放；diffusers 无 alpha 元数据时按 1 处理，
因此把 lora_B 乘 (alpha/rank) 以还原训练时的实际缩放。

用法:
  python scripts/convert_lora.py                       # 转换最终权重
  python scripts/convert_lora.py --src <path> --dst <path> --alpha 16 --rank 8
"""
import argparse
import math
from pathlib import Path
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent


def convert(src: Path, dst: Path, alpha: float = 16.0, rank: float = 8.0,
            scale_mode: str = "lora") -> int:
    """转换单个权重文件，返回转换的键数。

    scale_mode:
      lora   标准缩放 alpha/rank
      rslora rsLoRA 缩放 alpha/sqrt(rank)
    """
    if scale_mode == "rslora":
        scale = alpha / math.sqrt(rank)
    else:
        scale = alpha / rank
    state = load_file(str(src))
    converted = {}
    for k, v in state.items():
        nk = k.replace("base_model.model.", "unet.", 1).replace(".default.weight", ".weight")
        if "lora_B" in nk:
            v = v * scale
        converted[nk] = v
    if not dst.parent.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(converted, str(dst))
    return len(converted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=ROOT / "output" / "primalclash_mini_lora.safetensors")
    parser.add_argument("--dst", type=Path, default=ROOT / "output" / "primalclash_mini_lora_diffusers.safetensors")
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--rank", type=float, default=8.0)
    parser.add_argument("--scale_mode", default="lora", choices=["lora", "rslora"])
    args = parser.parse_args()

    n = convert(args.src, args.dst, args.alpha, args.rank, args.scale_mode)
    print(f"converted {n} keys (mode={args.scale_mode}) -> {args.dst}")


if __name__ == "__main__":
    main()
