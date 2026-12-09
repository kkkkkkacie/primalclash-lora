"""盲评分数 × 自动指标 相关性检验：把"指标可信"从主张变成证据。

输入：
  experiments/compare/blind/blind_scores.json      # 评分者 1（项目作者）
  experiments/compare/blind/blind_scores_rater2.json # 评分者 2（对项目假设零知识）
  experiments/compare/blind/blind_key.json         # 匿名 id → 组/场景真值
  experiments/compare/report.json                  # 自研像素指标（含 5 种子）
  experiments/compare/deep_metrics.json            # CLIP / Gram 指标

v2（按评审意见整改）：
  1. 特征用多种子均值（report.per_seed→mean，第三轮起为 5 种子），不再用噪声最大的单种子观测；
     CLIP/Gram 只有 seed0，如实标注。
  2. 报告伪重复声明：32 个观测 = 8 组(共用 1 个训练种子) × 4 场景(固定 prompt)，
     非独立样本，p 值只作描述性参考。同时给"场景内"相关（同 prompt 内做秩，
     消除内容类型放大）。
  3. 偏相关：风格分控制响应分（反之亦然），拆开"风格分被响应分污染"的歧义。
  4. 评分者间信度：两评分者的 Spearman + Kendall + Krippendorff alpha（序数、
      interval 级简化的自定义距离实现，无第三方依赖）。

输出：experiments/compare/correlation.json + 终端汇总
"""
import itertools
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "compare"
BLIND = OUT / "blind"

METRICS = {
    "warm_ratio": "自研像素",
    "high_sat_ratio": "自研像素",
    "edge_density": "自研像素",
    "pixel_diff": "自研像素",
    "clip_style_sim": "CLIP(seed0)",
    "gram_dist_to_train": "Gram(seed0)",
    "gram_dist_to_style_ref": "Gram(seed0)",
}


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


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den if den else 0.0


def spearman(x, y):
    return pearson(rank(x), rank(y))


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
    if abs(rho) >= 1:
        return 0.0
    t = rho * math.sqrt((n - 2) / (1 - rho * rho))
    return math.erfc(abs(t) / math.sqrt(2))


def partial_spearman(x, y, z):
    """秩空间内的偏 Spearman：corr(x,y | z)。"""
    rx, ry, rz = rank(x), rank(y), rank(z)
    rxy, rxz, ryz = pearson(rx, ry), pearson(rx, rz), pearson(ry, rz)
    den = math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    return (rxy - rxz * ryz) / den if den else 0.0


def krippendorff_alpha_ordinal(unit_values, scale):
    """Krippendorff's alpha，interval 级距离（0-5 序数按数值距离）。
    unit_values: list of {rater: value}，这里两评分者全覆盖。"""
    units = [u for u in unit_values if len(u) >= 2]
    if not units:
        return None
    # observed disagreement
    do_num = 0.0
    n_u = 0
    for u in units:
        vals = list(u.values())
        m = len(vals)
        n_u += 1
        for a, b in itertools.combinations(vals, 2):
            do_num += (a - b) ** 2
    do = do_num / (n_u * 1)  # 每单元 C(m,2)=1 对
    # expected disagreement over all values
    all_vals = [v for u in units for v in u.values()]
    n_total = len(all_vals)
    de_num = 0.0
    for a, b in itertools.combinations(all_vals, 2):
        de_num += (a - b) ** 2
    de = de_num / (n_total * (n_total - 1) / 2)
    return 1 - do / de if de else None


def find_scores():
    p1 = BLIND / "blind_scores.json"
    p2 = BLIND / "blind_scores_rater2.json"
    if not p1.exists():
        return None, None
    return p1, (p2 if p2.exists() else None)


def main():
    p1, p2 = find_scores()
    if not p1:
        print("未找到 blind_scores.json")
        sys.exit(1)
    s1 = json.loads(p1.read_text())
    s2 = json.loads(p2.read_text()) if p2 else {}
    key = json.loads((BLIND / "blind_key.json").read_text())
    report = json.loads((OUT / "report.json").read_text())
    deep = json.loads((OUT / "deep_metrics.json").read_text())

    rows = []
    for bid, s in s1.items():
        if not s.get("style") and not s.get("follow"):
            continue
        k = key[bid]
        g, sc = k["group"], k["scene"]
        entry = report["groups"][g][sc]
        px = entry["mean"] if "mean" in entry else entry
        dm = deep.get(g, {}).get(sc, {})
        row = {
            "id": bid, "group": g, "scene": sc,
            "style1": s.get("style"), "follow1": s.get("follow"),
            "style2": s2.get(bid, {}).get("style"),
            "follow2": s2.get(bid, {}).get("follow"),
        }
        for mk in ("warm_ratio", "high_sat_ratio", "edge_density", "pixel_diff_vs_base"):
            row[mk if mk != "pixel_diff_vs_base" else "pixel_diff"] = px.get(mk)
        row["clip_style_sim"] = dm.get("clip_style_sim")
        row["gram_dist_to_train"] = dm.get("gram_dist_to_train")
        row["gram_dist_to_style_ref"] = dm.get("gram_dist_to_style_ref")
        rows.append(row)
    n = len(rows)
    print(f"配对样本: {n}（特征=5 种子均值；CLIP/Gram 仍为 seed0）", flush=True)
    print("⚠ 伪重复声明：观测来自 8 组(共用训练种子)×4 场景(固定 prompt)，非独立样本；"
          "p 值仅作描述性参考，不当作假设检验结论。\n", flush=True)

    # ---- 0. 评分者间信度 ----
    reliab = {}
    if s2:
        pairs = [(r["style1"], r["style2"]) for r in rows if r["style2"] is not None]
        xs, ys = [a for a, b in pairs], [b for a, b in pairs]
        a_style = krippendorff_alpha_ordinal(
            [{"a": r["style1"], "b": r["style2"]} for r in rows if r["style2"] is not None], None)
        pairs_f = [(r["follow1"], r["follow2"]) for r in rows if r["follow2"] is not None]
        xf, yf = [a for a, b in pairs_f], [b for a, b in pairs_f]
        a_follow = krippendorff_alpha_ordinal(
            [{"a": r["follow1"], "b": r["follow2"]} for r in rows if r["follow2"] is not None], None)
        reliab = {
            "style": {"spearman": round(spearman(xs, ys), 3),
                      "kendall": round(kendall_tau_b(xs, ys), 3),
                      "krippendorff_alpha": round(a_style, 3), "n": len(pairs)},
            "follow": {"spearman": round(spearman(xf, yf), 3),
                       "kendall": round(kendall_tau_b(xf, yf), 3),
                       "krippendorff_alpha": round(a_follow, 3), "n": len(pairs_f)},
        }
        print("=== 评分者间信度（作者 vs 零知识第二评分者）===", flush=True)
        for dim, v in reliab.items():
            print(f"  {dim:8s} Spearman={v['spearman']:+.3f} Kendall={v['kendall']:+.3f} "
                  f"Krippendorff α={v['krippendorff_alpha']:+.3f}", flush=True)
        print(flush=True)
        # 后续相关性用两评分者均值
        for r in rows:
            if r["style2"] is not None:
                r["style_avg"] = (r["style1"] + r["style2"]) / 2
                r["follow_avg"] = (r["follow1"] + r["follow2"]) / 2
            else:
                r["style_avg"], r["follow_avg"] = r["style1"], r["follow1"]
    else:
        for r in rows:
            r["style_avg"], r["follow_avg"] = r["style1"], r["follow1"]

    # ---- 1. 全局相关 + 偏相关 ----
    out = {"n": n, "feature_seeds": "5种子均值(自研) / seed0(CLIP,Gram)",
           "caveat_pseudoreplication": "8组×4场景非独立样本，p 值仅描述性参考",
           "inter_rater": reliab, "correlations": {}, "within_scene": {}, "partial": {}}

    mkeys = [m for m in METRICS if any(r.get(m) is not None for r in rows)]
    for human in ("style_avg", "follow_avg"):
        print(f"=== 与人工 {human}（两评分者均值）的全局相关性 ===", flush=True)
        print(f"{'指标':<26}{'ρ':>7}{'τ':>8}{'p':>7}   {'偏相关(控另一维)':>10}", flush=True)
        other = "follow_avg" if human == "style_avg" else "style_avg"
        for mk in mkeys:
            sub = [r for r in rows if r.get(mk) is not None]
            if len(sub) < 5:
                continue
            xs = [r[mk] for r in sub]
            ys = [r[human] for r in sub]
            zs = [r[other] for r in sub]
            rho, tau = spearman(xs, ys), kendall_tau_b(xs, ys)
            pv = p_value(rho, len(sub))
            pcor = partial_spearman(xs, ys, zs)
            sig = "*" if pv < 0.05 else " "
            print(f"{mk:<26}{rho:>+.3f}{tau:>+.3f}{pv:>7.3f}{sig} {pcor:>+10.3f}", flush=True)
            out["correlations"].setdefault(human, {})[mk] = {
                "spearman": round(rho, 3), "kendall_tau_b": round(tau, 3),
                "p_spearman_descriptive": round(pv, 4), "n": len(sub),
                "partial_given_other": round(pcor, 3),
            }
        print(flush=True)

    # ---- 2. 场景内相关（同 prompt 内秩，消除内容类型放大）----
    print("=== 场景内 Spearman ρ（同 prompt 内做秩，8 组/场景）===", flush=True)
    header = f"{'指标':<26}" + "".join(f"{sc[:14]:>16}" for sc in
                                       ("new_character", "new_item", "new_scene", "new_medium"))
    for human in ("style_avg", "follow_avg"):
        print(f"--- {human} ---", flush=True)
        print(header, flush=True)
        for mk in mkeys:
            cells = []
            for sc in ("new_character", "new_item", "new_scene", "new_medium"):
                sub = [r for r in rows if r["scene"] == sc and r.get(mk) is not None]
                if len(sub) < 5:
                    cells.append(f"{'n/a':>16}")
                    continue
                rho = spearman([r[mk] for r in sub], [r[human] for r in sub])
                cells.append(f"{rho:>+16.3f}")
                out["within_scene"].setdefault(f"{human}|{sc}", {})[mk] = round(rho, 3)
            print(f"{mk:<26}" + "".join(cells), flush=True)
        print(flush=True)

    (OUT / "correlation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"-> {OUT/'correlation.json'}", flush=True)


if __name__ == "__main__":
    main()
