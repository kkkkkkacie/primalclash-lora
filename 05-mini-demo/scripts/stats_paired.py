"""秩/变体组间差异的配对统计检验——把"组间差 vs 种子噪声"从目测升级为检验。

为什么用配对：pixel_diff 的组内 CV(0.21-0.29)是 SD 跨种子输出的固有方差
(诊断：换成布局无关的色方图指标 CV 并不降低)，直接拿"组均值差"比"组内 std"
既高估噪声又混淆场景间差异。正确做法是把每个 (场景×种子) 当作一个配对区块，
比较两组在同一区块上的差 → 消除场景间方差、只留组效应。

n 个区块 → df=n-1，配对 t 检验 + 95% 置信区间。CI 不含 0 记为显著。

用法：python scripts/stats_paired.py            # 全部组对 vs 基线/秩序列
输入：experiments/compare/report.json
输出：experiments/compare/paired_stats.json + 终端表
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "compare"

TCRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
         7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
         13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
         19: 2.093}  # 双侧 95% t 临界值（df→19，更大取 2.09）


def tcrit(df):
    return TCRIT.get(df, 2.09 if df > 19 else 12.706)


def paired_t(a, b):
    """a-b 逐区块配对。返回 dict。"""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    df = n - 1
    m = sum(d) / n
    var = sum((x - m) ** 2 for x in d) / df if df else 0.0
    sem = math.sqrt(var / n) if n else 0.0
    t = m / sem if sem else 0.0
    tc = tcrit(df)
    ci = (m - tc * sem, m + tc * sem)
    return {"mean_diff": round(m, 2), "sem": round(sem, 2), "t": round(t, 2),
            "df": df, "ci95": [round(ci[0], 1), round(ci[1], 1)],
            "significant": abs(t) > tc}


def cell_series(groups, scenes, group, key):
    """按 (场景×种子) 顺序展平成配对向量。base 无该 key。"""
    vec = []
    for sc in scenes:
        e = groups[group][sc]
        seeds = e["per_seed"] if "per_seed" in e else [e]
        for m in seeds:
            if key in m:
                vec.append(m[key])
    return vec


def main():
    report = json.loads((OUT / "report.json").read_text())
    nseeds = len(report.get("seeds", [1]))
    scenes = report["scenes"]
    if isinstance(scenes, dict):
        scenes = list(scenes)
    nblocks = len(scenes) * nseeds
    print(f"配对区块 = {len(scenes)} 场景 × {nseeds} 种子 = {nblocks}"
          f"（df={nblocks-1}），指标=pixel_diff_vs_base\n", flush=True)

    g = report["groups"]
    # 有意义的组对：秩单调 + 各变体 vs 基线
    pairs = [("E1_rank4", "E1_rank8"), ("E0_baseline", "E1_rank4"),
             ("E1_rank16", "E0_baseline"), ("E1_rank32", "E0_baseline"),
             ("E1_rank16", "E1_rank4"), ("E1_rank32", "E1_rank4"),
             ("E2_attn_ffn", "E0_baseline"), ("E4_rslora", "E0_baseline"),
             ("E6_dora", "E0_baseline")]
    # E1_rank8 不存在，基线即 rank8，去掉那条
    pairs = [p for p in pairs if p[0] in g and p[1] in g]

    out = {"metric": "pixel_diff_vs_base", "n_blocks": nblocks, "df": nblocks - 1,
           "tests": {}}
    print(f"{'对比 (高 - 低)':<34}{'Δ':>8}{'SEM':>7}{'t':>7}{'95%CI':>18}  判定", flush=True)
    for hi, lo in pairs:
        a = cell_series(g, scenes, hi, "pixel_diff_vs_base")
        b = cell_series(g, scenes, lo, "pixel_diff_vs_base")
        # 需要相同区块顺序：都是 场景×种子 展平，顺序一致
        if len(a) != len(b):
            continue
        r = paired_t(a, b)
        out["tests"][f"{hi}-{lo}"] = r
        verdict = "✅显著" if r["significant"] else "❌噪声内"
        ci = f"[{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}]"
        print(f"{hi + ' - ' + lo:<34}{r['mean_diff']:>+8.2f}{r['sem']:>7.2f}"
              f"{r['t']:>+7.2f}{ci:>18}  {verdict}", flush=True)

    # 哨兵场景单独（模式切换最严重）
    print("\n--- 仅 new_medium 哨兵场景（按种子配对）---", flush=True)
    def scene_series(group, sc):
        e = g[group][sc]
        seeds = e["per_seed"] if "per_seed" in e else [e]
        return [m["pixel_diff_vs_base"] for m in seeds if "pixel_diff_vs_base" in m]
    for hi, lo in [("E1_rank32", "E1_rank4"), ("E1_rank16", "E1_rank4")]:
        a, b = scene_series(hi, "new_medium"), scene_series(lo, "new_medium")
        if len(a) == len(b) and len(a) > 1:
            r = paired_t(a, b)
            verdict = "✅显著" if r["significant"] else "❌噪声内"
            print(f"{hi + ' - ' + lo:<34}{r['mean_diff']:>+8.2f}{r['sem']:>7.2f}"
                  f"{r['t']:>+7.2f}  [{r['ci95'][0]:+.1f},{r['ci95'][1]:+.1f}]  {verdict}", flush=True)

    (OUT / "paired_stats.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n-> {OUT/'paired_stats.json'}", flush=True)


if __name__ == "__main__":
    main()
