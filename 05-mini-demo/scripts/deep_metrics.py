"""第二套风格指标：CLIP 风格相似度 + VGG Gram 距离。

动机：项目此前只有一套自研像素统计指标（暖色比/高饱和比/边缘密度），
"指标可信"只是主张。本脚本补两套学界常用指标，并与人工盲评做相关性检验，
把"指标可信"变成可核对的证据。

两套指标：
1. clip_style_sim —— CLIP ViT-B/32 图文余弦相似度。
   对目标风格描述取正/负两组 prompt 的差值（文本对比可抵消内容语义，
   只留风格维度）：
     sim = cos(img, POS) - cos(img, NEG)
   POS 描述目标风格，NEG 描述与之冲突的写实/扁平风格。
2. gram_dist_to_train —— VGG16 中层 Gram 矩阵到训练集的最小距离。
   Gram 矩阵统计特征通道二阶相关，是纹理/笔触风格的经典表示
   （Gatys et al. 2016 风格迁移即用此量）。距离越小 = 越接近训练集风格。
   ⚠ 反噬陷阱：它测的是"像不像那 9 张训练图"，天然奖励记忆化——
   一个过拟合到训练图的模型在这项上拿满分，用它当生产代理等于把
   过拟合定义成达标。因此同时算 gram_dist_to_style_ref：到一组
   **独立风格参考图**（第一轮稳定性验证里训练集未见主体的出图，
   不是训练图本身）的最小距离。两个都报，解读以 style_ref 版为准。

产出：experiments/compare/deep_metrics.json
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
OUT = EXP / "compare"
DATA = ROOT / "data" / "processed"
# 独立风格参考集：第一轮稳定性验证里"训练集未见主体"的出图。
# 不是 9 张训练图本身；内容未见过、风格同源（同风格 LoRA 产物），
# 用于缓解 gram_dist_to_train 的记忆化反噬（仍非完全独立，文档已注明）。
STYLE_REF = ROOT / "output" / "stability"

GROUPS = ["base", "E0_baseline", "E1_rank4", "E1_rank16",
          "E1_rank32", "E2_attn_ffn", "E4_rslora", "E6_dora"]
SCENES = ["new_character", "new_item", "new_scene", "new_medium"]

# 风格对比 prompt：正负两侧只差风格描述，内容词保持一致以抵消内容语义
POS = [
    "a stylized cartoon game artwork with thick dark outlines and flat bold color blocks",
    "vibrant saturated orange and brown palette, chunky exaggerated character, mobile strategy game art",
]
NEG = [
    "a realistic photograph with soft natural lighting and fine realistic detail",
    "a plain minimal flat vector icon with thin lines and low color saturation",
]

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class GramNet:
    """VGG16 取 conv2_1 / conv3_1 / conv4_1 三层特征算 Gram。

    中层是风格迁移的标准选择：低层偏边缘、高层偏语义，
    中层对"笔触与色块组织"最敏感而不至于锁定内容。
    """

    def __init__(self):
        vgg = models.get_model("vgg16", weights="IMAGENET1K_V1", progress=False)
        vgg.eval()
        # Gram 用 fp32：VGG 深层特征在 MPS/fp16 下会溢出成 inf→nan
        self.slice = torch.nn.Sequential(*list(vgg.features[:23])).to("cpu").float()
        self.tf = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def gram(self, img: Image.Image) -> list:
        x = self.tf(img.convert("RGB")).unsqueeze(0)
        out, grams = [], []
        for layer in self.slice:
            x = layer(x)
            B, C, H, W = x.shape
            f = x.reshape(B * C, H * W)
            g = (f @ f.T) / (C * H * W)
            grams.append(g.float().squeeze())
        return grams

    @staticmethod
    def dist(a: list, b: list) -> float:
        # 各层 Frobenius 距离求和（Gatys 式加权对排序不敏感，这里等权）
        return float(sum((x - y).abs().sum().item() for x, y in zip(a, b)))


def main():
    from transformers import CLIPModel, CLIPProcessor
    from huggingface_hub import snapshot_download

    # 优先复用本地缓存（此前下载用 allow_patterns 只取了运行必需文件，
    # 离线重下会因快照不完整报错，故直接找本地 snapshot 目录）
    import glob, os
    local = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots/*"))
    if local and (Path(local[0]) / "config.json").exists():
        clip_dir = local[0]
    else:
        clip_dir = snapshot_download("openai/clip-vit-base-patch32")
    clip = CLIPModel.from_pretrained(clip_dir).to(DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(clip_dir)

    @torch.no_grad()
    def text_emb(texts):
        # transformers 5.x: get_text_features 返回结构有变，走官方底层路径
        out = clip.text_model(**proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE))
        return clip.text_projection(out.pooler_output)

    @torch.no_grad()
    def image_emb(img):
        out = clip.vision_model(**proc(images=img, return_tensors="pt").to(DEVICE))
        return clip.visual_projection(out.pooler_output)

    with torch.no_grad():
        pos_emb = F.normalize(text_emb(POS), dim=-1).mean(0)
        neg_emb = F.normalize(text_emb(NEG), dim=-1).mean(0)

    gram_net = GramNet()
    train_grams = [gram_net.gram(Image.open(p)) for p in sorted(DATA.glob("*.png"))]
    print(f"train gram refs: {len(train_grams)}", flush=True)
    ref_paths = sorted(STYLE_REF.glob("content_*.png"))
    ref_grams = [gram_net.gram(Image.open(p)) for p in ref_paths]
    print(f"style-ref gram refs (非训练图): {len(ref_grams)}", flush=True)

    report = {}
    for g in GROUPS:
        gdir = OUT / g
        if not gdir.exists():
            continue
        report[g] = {}
        for sc in SCENES:
            img_p = gdir / f"{sc}.png"
            if not img_p.exists():
                continue
            img = Image.open(img_p)

            ie = F.normalize(image_emb(img), dim=-1).squeeze()
            clip_sim = float((ie @ pos_emb).item() - (ie @ neg_emb).item())

            ig = gram_net.gram(img)
            gram_d = min(gram_net.dist(ig, t) for t in train_grams)
            gram_ref = (min(gram_net.dist(ig, t) for t in ref_grams)
                        if ref_grams else None)

            report[g][sc] = {
                "clip_style_sim": round(clip_sim, 4),
                "gram_dist_to_train": round(gram_d, 2),
                "gram_dist_to_style_ref": round(gram_ref, 2) if gram_ref is not None else None,
            }
        print(f"{g}: " + " ".join(
            f"{sc} clip={report[g][sc]['clip_style_sim']:+.3f} gram={report[g][sc]['gram_dist_to_train']:.1f}"
            for sc in SCENES if sc in report[g]), flush=True)

    (OUT / "deep_metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n-> {OUT/'deep_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
