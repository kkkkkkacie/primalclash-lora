"""盲评分数 × 自动指标 相关性检验：把"指标可信"从主张变成证据。

输入：
  experiments/compare/blind/blind_scores.json   # 盲评导出（style/follow 两个 0-5 分）
  （放在 blind/ 下即可；也可放 scripts 同级，会自动搜索）
  experiments/compare/blind/blind_key.json      # 匿名 id → 组/场景真值
  experiments/compare/report.json               # 自研像素指标（seed0）
  experiments/compare/deep_metrics.json         # CLIP / Gram 指标（seed0）

输出：experiments/compare/correlation.json + 终端汇总
  对每套指标与两个人工维度算 Spearman ρ（秩相关，对单调非线性稳健）
  和 Kendall tau-b（小样本下更稳），并给出 p 值（t 近似 / 精确小样本表）。
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "compare"
BLIND = OUT / "blind"


def rank(a):
    """平均秩（处理并列）。"""
    order = sorted(range(len(a)), key=lambda i: a[i])
    r = [0.0] * len(a)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and a[order[j + 1]] == a[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = rank(x), rank(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def kendall_tau_b(x, y):
    n = len(x)
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = (x[i] > x[j]) - (x[i] < x[j])
            dy = (y[i] > y[j]) - (y[i] < y[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0 or dy == 0:
                if dx == 0:
                    tx += 1
                else:
                    ty += 1
                continue
            if dx == dy:
                c += 1
            else:
                d += 1
    n0 = n * (n - 1) / 2
    den = math.sqrt((n0 - tx) * (n0 - ty))
    return (c - d) / den if den else 0.0


def p_value(rho, n):
    """Spearman 双侧 p（t 近似；n>=10 时够用，n=32 更稳）。"""
    if abs(rho) >= 1:
        return 0.0
    t = rho * math.sqrt((n - 2) / (1 - rho * rho))
    # 正态近似（n=32 时与 t 分布差异很小）
    return math.erfc(abs(t) / math.sqrt(2))


def find_scores():
    for p in (BLIND / "blind_scores.json", ROOT / "blind_scores.json",
              ROOT / "scripts" / "blind_scores.json"):
        if p.exists():
            return p
    return None


def main():
    scores_path = find_scores()
    if not scores_path:
        print("未找到 blind_scores.json —— 先在 blind/index.html 打分并导出。")
        sys.exit(1)
    scores = json.loads(scores_path.read_text())
    key = json.loads((BLIND / "blind_key.json").read_text())
    report = json.loads((OUT / "report.json").read_text())
    deep = json.loads((OUT / "deep_metrics.json").read_text())

    rows = []
    for bid, s in scores.items():
        if not s.get("style") and not s.get("follow"):
            continue
        k = key[bid]
        g, sc = k["group"], k["scene"]
        entry = report["groups"][g][sc]
        # 兼容两轮结构：第二轮含 per_seed（seed0 即 index 0），第一轮直接是指标 dict
        px = entry["per_seed"][0] if "per_seed" in entry else entry
        dm = deep.get(g, {}).get(sc)
        if dm is None:
            continue
        rows.append({
            "id": bid, "group": g, "scene": sc,
            "human_style": s["style"], "human_follow": s["follow"],
            "warm_ratio": px["warm_ratio"], "high_sat_ratio": px["high_sat_ratio"],
            "edge_density": px["edge_density"],
            "pixel_diff": px.get("pixel_diff_vs_base"),
            "clip_style_sim": dm["clip_style_sim"],
            "gram_dist_to_train": dm["gram_dist_to_train"],
        })
    n = len(rows)
    print(f"配对样本: {n}", flush=True)

    metrics = {
        "自研: warm_ratio": "warm_ratio",
        "自研: high_sat_ratio": "high_sat_ratio",
        "自研: edge_density": "edge_density",
        "自研: pixel_diff": "pixel_diff",
        "CLIP: clip_style_sim": "clip_style_sim",
        "Gram: gram_dist_to_train": "gram_dist_to_train",
    }
    out = {"n": n, "correlations": {}}
    for human in ("human_style", "human_follow"):
        print(f"\n=== 与人工 {human} 的相关性 ===", flush=True)
        print(f"{'指标':<28}{'Spearman':<10}{'Kendall':<10}{'p':<8}", flush=True)
        for label, mk in metrics.items():
            pairs = [(r[mk], r[human]) for r in rows if r.get(mk) is not None]
            if len(pairs) < 5:
                continue
            xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
            rho, tau = spearman(xs, ys), kendall_tau_b(xs, ys)
            pv = p_value(rho, len(pairs))
            sig = "*" if pv < 0.05 else " "
            print(f"{label:<28}{rho:>+.3f}    {tau:>+.3f}    {pv:.3f}{sig}", flush=True)
            out["correlations"].setdefault(human, {})[mk] = {
                "spearman": round(rho, 3), "kendall_tau_b": round(tau, 3),
                "p_spearman": round(pv, 4), "n": len(pairs),
            }
    (OUT / "correlation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n-> {OUT/'correlation.json'}", flush=True)


if __name__ == "__main__":
    main()
