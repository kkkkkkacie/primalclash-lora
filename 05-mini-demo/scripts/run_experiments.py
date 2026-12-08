"""LoRA 变体对照实验调度器。

阶段一（筛查）：每组训练 + 单 prompt 出图，快速判断是否值得进入完整评测。
阶段二（评测）：对通过的组跑 4 未见场景 + 双种子稳定性。

用法：
  python run_experiments.py --stage train --batch A      # 跑 A 批（E1 部分 + E2）
  python run_experiments.py --stage train --batch B      # 跑 B 批（DoRA 等）
  python run_experiments.py --stage list                 # 查看实验清单
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
PY = str(Path(sys.executable))

# 实验清单：每组只改一个变量，基线与其他组对齐（同 150 步 / lr1e-4 / 同种子）
# 训练已改为「预计算 latents + 释放 VAE/TE」：baseline ~2.4s/步、DoRA ~3s/步（此前 swap 风暴导致 12 倍减速）
EXPERIMENTS = [
    # id,          变体,      rank, steps, 说明
    ("E0_baseline",   "baseline", 8,  150, "基线：标准 LoRA 注意力层（重跑以对齐协议）"),
    ("E1_rank4",      "baseline", 4,  150, "秩减半：验证 9 张小样本是否 rank4 足够"),
    ("E1_rank16",     "baseline", 16, 150, "秩翻倍：观察容量提升与过拟合拐点"),
    ("E1_rank32",     "baseline", 32, 150, "高秩：小样本下应明显过拟合，作为上界对照"),
    ("E2_attn_ffn",   "attn_ffn", 8,  150, "注入 FFN：验证风格是否需要全线性层"),
    ("E4_rslora",     "rslora",   8,  150, "rsLoRA：alpha/sqrt(r) 缩放"),
    ("E6_dora",       "dora",     8,  150, "DoRA：幅值-方向分解（优化后速度可与其他组对齐）"),
]

BATCHES = {
    "A": ["E0_baseline", "E1_rank16", "E2_attn_ffn"],
    "B": ["E1_rank4", "E1_rank32", "E4_rslora"],
    "C": ["E6_dora"],
}


def cmd_list():
    print(f"{'ID':<16}{'变体':<12}{'rank':<6}{'步数':<6}说明")
    for eid, variant, rank, steps, desc in EXPERIMENTS:
        done = (EXP / eid / "train_meta.json").exists()
        mark = "✓" if done else " "
        print(f"{mark}{eid:<15}{variant:<12}{rank:<6}{steps:<6}{desc}")


def cmd_train(batch: str, steps_override: int | None):
    ids = BATCHES.get(batch, [])
    if not ids:
        print(f"未知批次: {batch}，可选 {list(BATCHES)}")
        return
    todo = [e for e in EXPERIMENTS if e[0] in ids]
    print(f"批次 {batch}: {len(todo)} 组实验", flush=True)

    for eid, variant, rank, steps, desc in todo:
        out_dir = f"experiments/{eid}"
        meta_path = EXP / eid / "train_meta.json"
        if meta_path.exists():
            print(f"跳过 {eid}（已完成）", flush=True)
            continue

        use_steps = steps_override or steps
        print(f"\n{'='*60}", flush=True)
        print(f"[{eid}] {desc}", flush=True)
        print(f"variant={variant} rank={rank} steps={use_steps}", flush=True)
        print(f"{'='*60}", flush=True)

        t0 = time.time()
        cmd = [
            PY, str(ROOT / "scripts" / "train_lora.py"),
            "--variant", variant,
            "--rank", str(rank),
            "--steps", str(use_steps),
            "--lr", "1e-4",
            "--save_every", "0",
            "--out_dir", out_dir,
        ]
        log_path = EXP / eid / "train.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)
        status = "OK" if r.returncode == 0 else f"FAIL({r.returncode})"
        print(f"[{eid}] {status} 用时 {(time.time()-t0)/60:.1f}min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="list", choices=["list", "train"])
    ap.add_argument("--batch", default="A")
    ap.add_argument("--steps", type=int, default=0, help="覆盖步数，用于快速筛选")
    args = ap.parse_args()

    if args.stage == "list":
        cmd_list()
    elif args.stage == "train":
        cmd_train(args.batch, args.steps or None)


if __name__ == "__main__":
    main()
