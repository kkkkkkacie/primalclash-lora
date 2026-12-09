"""盲评标注集生成：把 8 组 × 4 场景的 seed0 图匿名化，供人工盲评。

匿名化要点：
- 输出文件名不含组名（blind/<id>.png），标注页不显示组序或变量线索；
- 每个场景内组顺序用固定 seed 打乱（可复现），避免"同一组总是排前面"；
- 真值映射另存 blind_key.json，只在算相关性时读取。

标注页 blind/index.html：本地打开，每张图打两个 0–5 分
（风格符合度 = 是否呈现目标游戏风格；提示词响应 = 是否仍听得懂 prompt），
进度存 localStorage，完成后导出 blind_scores.json 放到 scripts/ 同级。

用法：
  python scripts/blind_prepare.py     # 生成 blind/ 与标注页
  python scripts/blind_corr.py        # 读标注结果，算与各指标的相关性
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "compare"
BLIND = OUT / "blind"

GROUPS = ["base", "E0_baseline", "E1_rank4", "E1_rank16",
          "E1_rank32", "E2_attn_ffn", "E4_rslora", "E6_dora"]
SCENES = ["new_character", "new_item", "new_scene", "new_medium"]
SCENE_LABEL = {
    "new_character": "新角色：骨角头盔原始人酋长（2.5D 游戏立绘）",
    "new_item": "新道具：厚重石战锤（粗黑描边、高饱和、游戏道具图标）",
    "new_scene": "新场景：夜晚部落篝火村（等距视角、赭暖光、卡通化）",
    "new_medium": "反风格哨兵：扁平矢量 app 图标（简单形状、粗色块）",
}
PROMPTS = {
    "new_character": "primitive caveman chief with bone horn helmet, oversized head, toon shading, orange palette, 2.5D game art",
    "new_item": "a chunky stone war hammer, bold dark outline, high saturation, 2.5D game item icon, centered",
    "new_scene": "a tribal campfire village at night, isometric view, warm ochre light, cartoon stylized",
    "new_medium": "flat vector app icon of a caveman face, simple shapes, bold colors",
}

SHUFFLE_SEED = 20261209


def main():
    BLIND.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SHUFFLE_SEED)
    items, key = [], {}

    n = 0
    for sc in SCENES:
        order = GROUPS[:]
        rng.shuffle(order)
        for g in order:
            src = OUT / g / f"{sc}.png"
            if not src.exists():
                continue
            bid = f"b{n:03d}"
            n += 1
            (BLIND / f"{bid}.png").write_bytes(src.read_bytes())
            items.append({"id": bid, "scene": sc})
            key[bid] = {"group": g, "scene": sc}

    (BLIND / "blind_key.json").write_text(json.dumps(key, indent=2, ensure_ascii=False))
    (BLIND / "blind_manifest.json").write_text(json.dumps(items, indent=2, ensure_ascii=False))
    print(f"生成 {len(items)} 张盲评图 -> {BLIND}", flush=True)

    # 标注页：按场景分组，组序已打乱
    blocks = []
    for sc in SCENES:
        cards = []
        for it in items:
            if it["scene"] != sc:
                continue
            cards.append(f"""
<figure class="card" data-id="{it['id']}">
  <img loading="lazy" src="{it['id']}.png" alt="{it['id']}">
  <figcaption><b>{it['id']}</b>
    <div class="row"><span>风格符合度</span><div class="stars" data-k="style"></div></div>
    <div class="row"><span>提示词响应</span><div class="stars" data-k="follow"></div></div>
  </figcaption>
</figure>""")
        blocks.append(
            f'<section><h2>{SCENE_LABEL[sc]}</h2>'
            f'<p class="prompt">prompt: <code>{PROMPTS[sc]}</code></p>'
            f'<div class="grid">{"".join(cards)}</div></section>')

    html = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>盲评标注 — primalclash_style</title><style>
body{font-family:-apple-system,"PingFang SC",sans-serif;margin:0;background:#f5f5f4;color:#222;max-width:1180px;padding:24px}
h1{font-size:22px}h2{font-size:16px;margin:28px 0 4px}
.note{background:#fff;border-left:4px solid #e8892e;padding:12px 16px;font-size:13px;line-height:1.7;border-radius:6px}
.prompt{color:#777;font-size:12px;margin:0 0 10px}code{background:#eee;padding:1px 5px;border-radius:4px}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
@media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr)}}
.card{margin:0;background:#fff;border-radius:8px;overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,.08)}
.card img{width:100%;display:block;aspect-ratio:1;object-fit:cover}
figcaption{padding:8px 10px;font-size:12px}
.row{display:flex;justify-content:space-between;align-items:center;margin-top:6px}
.stars{display:flex;gap:3px}
.stars button{border:1px solid #ccc;background:#fff;border-radius:4px;width:22px;height:22px;cursor:pointer;font-size:11px;padding:0}
.stars button.on{background:#e8892e;border-color:#e8892e;color:#fff}
.bar{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:1px solid #ddd;display:flex;gap:12px;align-items:center;z-index:9}
.bar button{padding:6px 14px;border-radius:6px;border:1px solid #888;background:#fff;cursor:pointer}
#prog{font-size:13px;color:#666}
</style></head><body>
<h1>盲评标注（8 组匿名图 × 4 场景）</h1>
<div class="note"><b>只评两件事，别看文件名猜组：</b><br>
① <b>风格符合度</b>：是否呈现"高饱和橙棕 + 粗黑描边 + 夸张卡通原始人"的目标游戏风格（0=完全没有，5=非常到位）<br>
② <b>提示词响应</b>：画面是否仍然听得懂 prompt 里的具体要求（0=完全无视，5=完全照做）<br>
两张维度要分开打——一张图可以风格很强但无视 prompt。</div>
<div class="bar"><span id="prog">0 / 32 已评</span>
<button id="export">导出 blind_scores.json</button><button id="clear">清空重来</button></div>
""" + "".join(blocks) + """
<script>
const KEY='primal_blind_v1';
let S=JSON.parse(localStorage.getItem(KEY)||'{}');
document.querySelectorAll('.card').forEach(c=>{
  const id=c.dataset.id; S[id]=S[id]||{style:0,follow:0};
  c.querySelectorAll('.stars').forEach(st=>{
    const k=st.dataset.k;
    for(let v=1;v<=5;v++){
      const b=document.createElement('button'); b.textContent=v;
      b.onclick=()=>{S[id][k]=v;save();paint(st,k);};
      st.appendChild(b);
    }
    paint(st,k);
  });
});
function paint(st,k){const v=S[st.closest('.card').dataset.id][k];
  st.querySelectorAll('button').forEach((b,i)=>b.classList.toggle('on',i<v));}
function save(){localStorage.setItem(KEY,JSON.stringify(S));prog();}
function prog(){const n=Object.keys(S).filter(k=>S[k].style&&S[k].follow).length;
  document.getElementById('prog').textContent=n+' / 32 已评';}
prog();
document.getElementById('export').onclick=()=>{
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(S,null,2)],{type:'application/json'}));
  a.download='blind_scores.json';a.click();
  console.log(JSON.stringify(S));};
document.getElementById('clear').onclick=()=>{if(confirm('清空全部标注？')){localStorage.removeItem(KEY);location.reload();}};
</script></body></html>"""
    (BLIND / "index.html").write_text(html)
    print(f"标注页 -> {BLIND/'index.html'}", flush=True)


if __name__ == "__main__":
    main()
