"""Mini demo 数据预处理：裁水印、缩放、生成 caption。"""
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

TRIGGER = "primalclash_style"

# 每张图的内容描述（不含风格词，风格交由触发词承载）
CAPTIONS = {
    "01_warrior_axe": "a caveman warrior holding a stone axe, full body",
    "02_huntress_spear": "a caveman huntress holding a bone spear, full body",
    "03_shaman_staff": "a caveman shaman with tribal mask holding a staff, full body",
    "04_brute_club": "a caveman brute holding a stone club, full body",
    "05_hunter_bow": "a caveman hunter holding a wooden bow, full body",
    "06_stone_axe": "a stone axe weapon, centered",
    "07_bone_spear": "a bone spear weapon, centered",
    "08_stone_totem": "a carved stone totem pole, centered",
    "09_tribal_village": "a primitive tribal village, isometric view",
}

count = 0
for src in sorted(RAW.glob("*.png")):
    stem = src.stem.split("_2026-")[0]
    caption = CAPTIONS.get(stem, "a primitive tribe character or object")
    img = Image.open(src).convert("RGB")
    w, h = img.size
    # 裁掉右下角水印：底部裁 8%，右侧不裁（水印在右下角小块）
    crop_h = int(h * 0.92)
    img = img.crop((0, 0, w, crop_h))
    # 中心正方形裁剪后缩放到 512
    side = min(img.size)
    left = (img.width - side) // 2
    top = (img.height - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((512, 512), Image.LANCZOS)
    out_name = f"{stem}.png"
    img.save(OUT / out_name)
    (OUT / f"{stem}.txt").write_text(
        f"{TRIGGER}, {caption}, 2.5D strategy game concept art, toon shading",
        encoding="utf-8",
    )
    count += 1
    print(f"processed: {out_name}")

print(f"\nDone: {count} images -> {OUT}")
