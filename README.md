# 原始人风格游戏 LoRA

面向 3D 游戏的风格 LoRA 项目：融合**夸张有机卡通造型**（《疯狂原始人》式的大头粗肢、手绘雕刻肌理）与**高饱和策略游戏配色**（《皇室战争》式的纯色块、强剪影、蓝金点缀）。触发词为 `primalclash_style`。

> 风格为抽象融合与复现，训练数据为自行生成的原创素材，不含任何电影截图或游戏 IP 素材。

## 项目结构

```
01-策划案/     项目总纲、风格定义与提示词大纲、4090 与本机训练流程对比
02-资产/       3D 风格验证模型（GLB / FBX / OBJ）、预览页
03-训练配置/   4090 生产训练参数表、全流程逻辑梳理
04-验证记录/   3D 验证、mini LoRA 训练验证、稳定性验证结论
05-mini-demo/  本机 M1/MPS 训练闭环：数据、脚本、权重、评测、展示页
```

## 两条训练路线

| | 本机 mini demo | 4090 生产训练 |
|---|---|---|
| 底模 | SD 1.5 | SDXL → FLUX |
| 数据 | 9 张 512px | 40–60 张 ≥1024px |
| rank | 4–32（对照实验） | 32（依据实验修订，原 64） |
| 精度 | fp32 (MPS) | bf16 |
| 状态 | ✅ 训练 + 七组变体对照实验完成 | ⬜ 待执行 |

**五阶段流程两轨相同**：数据构建 → 标注 → 训练 → 评测 → 落地。差异只在参数规模。详见 `01-策划案/4090与本机训练流程对比.md`。

## Mini demo 复现

环境：M1 Mac / Python **3.12** / torch 2.15（MPS）。

> **务必用 Python 3.12**：系统默认的 Python 3.13 没有 torch 预编译包，pip 会卡在源码编译。本机用 `/opt/homebrew/bin/python3.12`。模型权重（约 2 GB fp16）和 Python 环境均不入库，需按下方命令重建。

```bash
cd 05-mini-demo
/opt/homebrew/bin/python3.12 -m venv .venv && source .venv/bin/activate
pip install torch torchvision diffusers peft transformers accelerate safetensors Pillow huggingface_hub
python scripts/download_model.py        # 从 hf-mirror 下载 SD1.5 fp16 到 models/sd15
```

训练与评测：

```bash
python scripts/prepare_data.py                                      # 数据预处理
python scripts/train_lora.py --steps 300 --rank 8 --lr 1e-4 --save_every 100
python scripts/convert_lora.py                                      # peft 键名 → diffusers 格式
python scripts/compare.py                                           # 训练前后对比图
python scripts/evaluate.py                                          # 4 checkpoint × 4 未见场景 + 权重扫描
python scripts/stability.py && python scripts/finish_stability.py   # 双层稳定性验证
python scripts/make_demo.py                                         # 生成 mini_demo.html
```

打开 `05-mini-demo/mini_demo.html` 查看效果：前后对比、泛化矩阵、权重扫描、稳定性画廊、loss 曲线。

## 变体对照实验（experiments/）

7 组单变量对照，决出 4090 生产配方：秩扫描（4/8/16/32）、注入范围（attn vs attn+FFN）、缩放与分解（rsLoRA、DoRA）。

```bash
python scripts/run_experiments.py --stage list            # 查看实验矩阵
python scripts/run_experiments.py --stage train --batch A # 分批训练（A/B/C）
python scripts/eval_experiments.py                        # 横向评测（4 未见场景 × 固定种子）
```

产物在 `05-mini-demo/experiments/<组>/`（权重 + 训练日志）与 `experiments/compare/`（评测图 + report.json）。结论与对 4090 配置的修订见 `04-验证记录/变体对照实验结论-20261209.md`。

## 关键结论

1. **风格迁移成立**：裸模型写实厚涂 → LoRA 高饱和橙棕平涂卡通、粗描边、大头粗肢（像素差 64.7/255）。
2. **泛化有效**：4 个未见场景（新角色/道具/场景/媒介）均呈现目标风格，且提示词内容仍正确响应，排除"背训练图"。
3. **稳定性成立**：6 个未见主体 + 5 个随机种子的双层验证，核心判据暖色占比 CV 分别为 0.083 / 0.036（< 0.15）。
4. **指标教训**：全图饱和度会被背景色误导（深浅背景差 3 倍差点误判），改用中心区域 + 排除背景色后修正。量化指标必须人工看图核对。
5. **权重建议**：推理时用 0.7–1.0；0.4 为中间态。
6. **变体实验（2026-12-09）**：秩升高的代价是可控性而非画质——rank16/32 与 FFN 注入会在 `flat vector icon` 这类反风格提示词上吞掉用户意图；rank4–8 既立住造型又保住响应。rsLoRA/DoRA 在小样本 rank≤32 量级无显著收益。据此把 4090 生产 rank 从 64 修订为 32、默认只注入注意力层、评测增加反风格哨兵场景。

## 工程要点

- **触发词隔离标注**：caption 只写画面内容，风格词统一挂触发词，避免风格被稀释到几十个 token。
- **LoRA 键名转换**：diffusers+peft 路线导出的权重是 `base_model.model.*`，需转成 `unet.*` 并补偿 alpha 缩放（Kohya_ss 输出为标准格式，无需此步）。
- **数据规模如实**：mini demo 为 9 张图概念验证，画质不作为验收标准；正式画质依赖 4090 上的 SDXL 生产训练。

## 3D 资产

`primal_warrior.glb`（预览）、`primal_warrior.fbx`（引擎导入）、`primal_warrior_obj.zip`（OBJ/MTL/贴图）为 text-to-3D 风格验证原型。进入量产仍需人工拓扑、UV、绑骨与 LOD。
