# primalclash_style — 风格 LoRA 训练方法论实验

把「chunky organic cartoon + saturated strategy-game palette + bold silhouette」这类游戏风格（完整定义见 [项目总纲](01-策划案/项目总纲.md)）训成可复现的风格 LoRA，并用可控实验回答一个问题：**风格 LoRA 的容量、注入范围、变体怎么选，才能既立住风格、又不吞掉提示词。**

> **10 秒结论**：9 张图、rank 4–8 就能立住风格；**rank 升到 16/32 或注入 FFN 后风格更强，但在"反风格"提示词上更容易吞掉用户意图——秩过高的代价是可控性，不是画质。** 3 种子重复采样表明这是概率与基线复杂度的抬升，不是"rank>8 必然吞 prompt"的开关。rsLoRA / DoRA 在此规模下没有兑现收益。

定位：这是一个**训练方法论与验证设计**的作品（数据→训练→科学评测→迭代决策的完整闭环），不是生产级风格资产。9 张 512px 图训出的画质天花板有限，且训练图本身由生成器产出——这个 LoRA 本质是把生成器的风格蒸馏进 SD1.5，上限受生成器约束（见边界声明）。生产画质依赖 4090 上的 SDXL 训练；本仓库先把"该怎么训、怎么评、坑在哪"验证清楚。

## 证据，两行图

**风格立住了**（同 prompt 同 seed，裸模型 vs rank8 基线 LoRA）：

| 裸 SD1.5 | + primalclash_style |
|---|---|
| ![base](05-mini-demo/output/compare_base.png) | ![lora](05-mini-demo/output/compare_lora.png) |

**但容量会吞提示词**——反风格哨兵场景 prompt 要求 `flat vector app icon, simple shapes`（扁平矢量、简单形状）。同一种子下，裸模型保持扁平（听得懂），rank32 风格很强但画成厚涂头像（prompt 被吞）：

| 裸 SD1.5 | rank32 |
|---|---|
| ![base-flat](05-mini-demo/experiments/compare/base/new_medium.png) | ![r32](05-mini-demo/experiments/compare/E1_rank32/new_medium.png) |

> 注意：哨兵场景同时受采样种子支配（3 种子中有一个连裸模型都画成复杂肖像）。rank 的真实作用是**抬高复杂化基线和丢响应的概率**——这正是必须做种子重复采样的原因，8 组 × 3 种子整表核对见[结论第四节](04-验证记录/变体对照实验结论-20261209.md)。全部 8 组 × 4 场景可看 [实验画廊](05-mini-demo/experiments_report.html)。

## 实验矩阵与发现

7 组单变量对照（秩 4/8/16/32 · attn vs attn+FFN · rsLoRA · DoRA），统一 150 步 / lr 1e-4 / 同训练种子；评测为 **4 个未见场景 × 3 种子重复采样（96 张）**，指标三轨并行：自研像素指纹 + CLIP 风格相似度 + VGG Gram 风格距离，并与 32 张匿名图的人工盲评做秩相关校验。

| 发现 | 依据 |
|---|---|
| rank 4–8 是小样本甜点：造型成立且保住提示词响应 | 3 种子 mean±std + 盲评"提示词响应"维度 |
| rank16/32 与 FFN 注入抬高哨兵场景的复杂化基线、更易丢提示词响应 | 哨兵场景人工响应分明显掉档，而像素差反而虚高——单指标会误判；3 种子整表显示种子交互同样致命，rank 是概率不是开关 |
| rsLoRA / DoRA 与基线的差距在种子噪声范围内 | mean±std 重叠；样本量不支持假设检验，故不说"统计显著" |
| 自研像素指标只配当"明显异常筛选器" | 32 张匿名图人工盲评 × 三轨指标的秩相关（n=32）：像素差与人工风格分 **-0.56**（反向）、Gram 距离 **-0.53**（最准）、CLIP 风格相似度 **+0.05（失效）**。详见[第八节](04-验证记录/变体对照实验结论-20261209.md) |

完整数字、看图核对记录与对 4090 生产配置的修订：**[变体对照实验结论](04-验证记录/变体对照实验结论-20261209.md)**。

## 已验证的方法要点

- **反风格哨兵场景**：用 `flat vector icon` 这种与目标风格冲突的 prompt 测提示词响应——比"换个角色也能出图"的泛化测试更能暴露过拟合。
- **触发词隔离标注**：caption 只写画面内容，风格压到单一触发词 `primalclash_style`，防止风格被稀释到几十个 token。
- **双层稳定性验证**：6 未见主体 + 5 种子，核心判据变异系数 < 0.15。
- **踩坑记录**（比结论更有复用价值）：把 16GB 机器的 swap 风暴误判成 "DoRA 天生慢 9 倍"——变体成本必须在无内存压力下测，修好后是 12 倍提速；全图饱和度曾被背景色拉开 3 倍假差距——量化指标必须配人工看图。

## 项目结构

```
01-策划案/     项目总纲、风格定义与提示词大纲、4090 与本机训练流程对比
02-资产/       3D 风格验证原型（附录性质，见文末）
03-训练配置/   4090 生产训练参数表、全流程逻辑梳理
04-验证记录/   训练验证、稳定性结论、变体对照实验结论、复现记录
05-mini-demo/  本机 M1/MPS 训练闭环：数据、脚本、权重、评测、画廊
```

## Mini demo 复现

环境：Python **3.12**（3.13 无 torch 预编译包）+ Apple Silicon MPS（或 CUDA）。依赖已锁定 [requirements.txt](requirements.txt)。

```bash
cd 05-mini-demo
/opt/homebrew/bin/python3.12 -m venv .venv && source .venv/bin/activate
pip install -r ../requirements.txt
python scripts/download_model.py   # 默认 hf-mirror（国内）；海外先 export HF_ENDPOINT=https://huggingface.co
python scripts/prepare_data.py
python scripts/train_lora.py --steps 300 --rank 8 --lr 1e-4 --save_every 100
python scripts/run_experiments.py --stage train --batch A   # 复现实验矩阵
python scripts/eval_experiments.py                           # 3 种子 × 4 场景横向评测
python scripts/deep_metrics.py && python scripts/blind_prepare.py  # CLIP/Gram 指标 + 盲评集
```

打开 `05-mini-demo/mini_demo.html`（训练闭环展示）与 `05-mini-demo/experiments_report.html`（变体实验画廊）。

## 关键结论

1. **风格迁移成立**：裸模型写实厚涂 → 高饱和橙棕平涂卡通、粗描边、大头粗肢（像素差 64.7/255，人工确认）。
2. **泛化有效**：4 个未见场景均呈现目标风格且内容响应正确，排除"背训练图"。
3. **稳定性成立**：6 未见主体 + 5 种子双层验证，暖色占比 CV 0.083 / 0.036（< 0.15）。
4. **容量-可控性权衡**（本仓库核心发现）：见 10 秒结论。
5. **权重建议**：推理用 0.7–1.0；0.4 为中间态。

## 边界与诚实声明

- 9 张图是概念验证规模，画质不作验收标准；训练图由生成器产出，风格天花板受生成器约束，不是从零定义的风格。
- 暖色比 / 饱和比 / 边缘密度 / 像素差是低阶像素统计，度量不了造型夸张度、平涂感、剪影可读性；它们只用于筛明显异常，风格判断以人工为准（指标与人工的相关性校验见 `correlation.json`）。
- 对外描述一律使用风格词；具体美术参考只保留在内部分析文档做溯源。训练数据全部自生成，不含任何 IP 素材。

## 附录：3D 支线（概念验证，不是资产）

`02-资产/` 的 text-to-3D 原型只回答"这个风格转 3D 后像不像"。离可用资产隔着拓扑、UV、绑骨、LOD、PBR 整条工序；LoRA(2D) 与 3D 资产之间也没有真实接口——风格一致性目前只靠"看起来像"。高 ROI 补全实验（待办）：同一角色四视图转面一致性验证。
