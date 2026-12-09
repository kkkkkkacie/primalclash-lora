"""从评测产物重新生成实验画廊 experiments_report.html（可重复执行）。

数据源（都在 experiments/compare/ 下）：
  report.json          自研像素指标（第二轮含 per_seed/mean/std）
  deep_metrics.json    CLIP 风格相似度 + Gram 距离（seed0）
  correlation.json     盲评 × 指标相关性（若已生成）
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CMP = ROOT / "experiments" / "compare"

GROUPS = ["base", "E0_baseline", "E1_rank4", "E1_rank16",
          "E1_rank32", "E2_attn_ffn", "E4_rslora", "E6_dora"]
GROUP_LABEL = {
    "base": "裸模型", "E0_baseline": "基线 rank8", "E1_rank4": "rank4",
    "E1_rank16": "rank16", "E1_rank32": "rank32", "E2_attn_ffn": "attn+FFN",
    "E4_rslora": "rsLoRA", "E6_dora": "DoRA",
}
SCENE_LABEL = {
    "new_character": "新角色", "new_item": "新道具",
    "new_scene": "新场景", "new_medium": "反风格哨兵（扁平矢量图标）",
}


def main():
    rep = json.loads((CMP / "report.json").read_text())
    scenes = list(rep["scenes"]) if isinstance(rep["scenes"], dict) else rep["scenes"]
    deep = {}
    dp = CMP / "deep_metrics.json"
    if dp.exists():
        deep = json.loads(dp.read_text())

    meta = {}
    for g in GROUPS:
        mp = ROOT / "experiments" / g / "train_meta.json"
        if g != "base" and mp.exists():
            m = json.loads(mp.read_text())
            meta[g] = f"{m['variant']} r{m['rank']} · {m['trainable_params']:,} 参数"
        else:
            meta[g] = "无 LoRA"

    def seed_files(sc, n):
        # 第二轮含 _s1/_s2；第一轮只有 seed0
        outs = [f"{sc}.png"]
        for i in range(1, n):
            p = f"{sc}_s{i}.png"
            if (CMP / "base" / p).exists():
                outs.append(p)
        return outs

    n_seeds = len(rep.get("seeds", [20261207]))
    rows = []
    for sc in scenes:
        cells = []
        for g in GROUPS:
            entry = rep["groups"][g][sc]
            if "mean" in entry:
                m, s = entry["mean"], entry["std"]
                pd = (f"Δ{m['pixel_diff_vs_base']:.1f}±{s['pixel_diff_vs_base']:.1f}"
                      if "pixel_diff_vs_base" in m else "基准")
                metrics = f"Δ{pd} 暖{m['warm_ratio']:.2f}±{s['warm_ratio']:.2f}"
            else:
                pd = entry.get("pixel_diff_vs_base")
                metrics = f"Δ{pd}" if pd is not None else "基准"
            dm = deep.get(g, {}).get(sc)
            if dm:
                gr = dm.get("gram_dist_to_style_ref")
                gr_txt = f" GramRef{gr/1000:.0f}k" if gr else ""
                metrics += f"  CLIP{dm['clip_style_sim']:+.2f} Gram{dm['gram_dist_to_train']/1000:.0f}k{gr_txt}"
            img = seed_files(sc, n_seeds)[0]
            cells.append(
                f'<figure><img loading="lazy" src="experiments/compare/{g}/{img}">'
                f'<figcaption><b>{GROUP_LABEL[g]}</b><br>{meta[g]}<br>'
                f'<span class="pd">{metrics}</span></figcaption></figure>')
        rows.append(f'<section><h2>{SCENE_LABEL[sc]}</h2><div class="grid">{"".join(cells)}</div></section>')

    corr_html = ""
    cp = CMP / "correlation.json"
    if cp.exists():
        c = json.loads(cp.read_text())
        def fmt(human):
            d = c["correlations"].get(human, {})
            order = ["warm_ratio", "high_sat_ratio", "edge_density",
                     "pixel_diff", "clip_style_sim", "gram_dist_to_train",
                     "gram_dist_to_style_ref"]
            # 兼容 v1（human_style/human_follow）与 v2（style_avg/follow_avg）
            if not d:
                d = c["correlations"].get(
                    "human_style" if human == "style_avg" else "human_follow", {})
            return " · ".join(f"{k} {d[k]['spearman']:+.2f}" for k in order if k in d)
        corr_html = (f'<div class="concl"><div><b>指标可信度校验 v2</b>（盲评 n={c["n"]}，双评分者均值，特征=3 种子均值，Spearman ρ）<br>'
                     f'风格分：{fmt("style_avg")}<br>'
                     f'响应分：{fmt("follow_avg")}<br>'
                     f'高饱和比是最稳正向代理(+0.73)；像素差与风格分负相关(-0.42，控响应分仍 -0.33)；'
                     f'Gram→独立风格参考(-0.37)优于 Gram→训练图——记忆化反噬坐实；评分者间 α≈0.25 是最大短板。'
                     f'协议一改数字就变：指标只用于筛异常，结论以看图为准。</div></div>')

    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LoRA 变体对照实验画廊 — primalclash_style</title>
<style>
body{{font-family:-apple-system,"PingFang SC",sans-serif;margin:0;background:#141414;color:#e8e8e8}}
header{{padding:32px 24px;max-width:1240px;margin:0 auto}}
h1{{font-size:24px;margin:0 0 8px}}
.sub{{color:#999;font-size:14px;line-height:1.7}}
section{{max-width:1240px;margin:24px auto;padding:0 24px}}
h2{{font-size:17px;border-left:4px solid #e8892e;padding-left:10px}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}
@media(max-width:900px){{.grid{{grid-template-columns:repeat(2,1fr)}}}}
figure{{margin:0;background:#1e1e1e;border-radius:10px;overflow:hidden}}
figure img{{width:100%;display:block;aspect-ratio:1;object-fit:cover}}
figcaption{{padding:8px 10px;font-size:12px;color:#bbb;line-height:1.6}}
.pd{{display:inline-block;margin-top:3px;padding:1px 7px;border-radius:8px;background:#2b2b2b;color:#e8892e;font-size:11px}}
.concl{{max-width:1240px;margin:24px auto;padding:0 24px}}
.concl div{{background:#1e1e1e;border-radius:10px;padding:16px 20px;font-size:13px;line-height:1.9}}
</style></head><body>
<header><h1>LoRA 变体对照实验画廊</h1>
<div class="sub">7 组单变量对照 + 裸模型基准 · {n_seeds} 种子重复采样 · {len(scenes)} 个训练集未见场景 · 每组只改一个变量<br>
Δ=与同种子裸模型像素差（mean±std）；CLIP=正负风格 prompt 对比相似度；Gramk=到训练集 Gram 距离(k)。Δ 大≠风格好——须结合看图与相关性校验。</div></header>
{''.join(rows)}
{corr_html}
<div class="concl"><div><b>结论速览（3 种子修正后）</b><br>
① rank4–8 是小样本甜点：造型成立且保住提示词响应。<br>
② rank16/32 与 attn+FFN 抬高反风格哨兵场景的复杂化基线、更易丢用户意图——是概率不是开关：补 3 种子后发现初版"rank&gt;8 必然吞 prompt"有一半是种子噪声（有一个种子连裸模型都崩）。<br>
③ rsLoRA / DoRA 差距在种子噪声范围内、未兑现理论收益，不进默认配方。<br>
→ 4090 生产配置据此修订：rank 64→32、默认只注入注意力层、评测加入反风格哨兵场景 + 每场景至少 3 种子。详见 <code>04-验证记录/变体对照实验结论-20261209.md</code>。</div></div>
</body></html>"""
    out = ROOT / "experiments_report.html"
    out.write_text(html)
    print(f"画廊 -> {out}（seed 文件 {n_seeds} 张/场景）", flush=True)


if __name__ == "__main__":
    main()
