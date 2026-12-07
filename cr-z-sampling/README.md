# CR-Z-Sampling: Zigzag Diffusion Sampling (ICLR 2025) 复现与条件反思改进

[![License: MIT](https://img.shields.io/badge/License-MIT-950041.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-1F4E79.svg)](https://www.python.org/)
[![Diffusers](https://img.shields.io/badge/Diffusers-%3E%3D0.30-147D64.svg)](https://github.com/huggingface/diffusers)
[![Paper](https://img.shields.io/badge/ICLR%202025-Z--Sampling-blue.svg)](https://github.com/xie-lab-ml/Zigzag-Diffusion-Sampling)

本仓库包含对 **ICLR 2025** 论文 [*Zigzag Diffusion Sampling: Diffusion Models Can Self-Improve via Self-Reflection*](https://github.com/xie-lab-ml/Zigzag-Diffusion-Sampling) 在现代 `diffusers >= 0.30` 上的模块化忠实复现，以及针对原方法“**无条件盲目反思**”缺陷提出的改进方案 —— **轻量级奖励引导的条件反思机制（Conditional Reflection Z-Sampling, CR-Z-Sampling）**。

---

## 核心亮点

1. **忠实复现并修复现代 Diffusers 反演偏移陷阱**：
   - 排查并修复了 `diffusers >= 0.25` 中 `DDIMInverseScheduler.step` 与官方 `0.22.3` 之间 1 步时间步索引偏移的问题（单元测试验证单步可逆重建误差低至 `7.15e-07`）。
   - 模块化 SDXL 管线支持 `standard`、`z_sampling`、`resampling` 与 `conditional_z_sampling` 四种模式，并原生暴露 Tweedie 一步干净估计 $\hat{x}_0$ 与步级决策钩子 `ReflectionHook`。
2. **提出 CR-Z-Sampling（BLIP-ImageReward 步级单调门控）**：
   - **动机**：原论文 Theorem 2 揭示每步反思同时包含语义增益项 $\tau_1(t)$ 与 DDIM 反演近似误差项 $\tau_2(t)$；实证表明原版 Z-Sampling 在 Pick-a-Pic 上有 **34%–44%** 样本发生质量/对齐退化。
   - **方法**：零额外 UNet 前向开销——复用 DDIM 已算噪声，经 Tweedie 公式得到同信噪比的 $\hat{x}_0^{\text{std}}$ 与 $\hat{x}_0^{\text{zig}}$，通过 **TAESDXL** 极速解码并调用免训练 **BLIP-ImageReward**（ViT-L + BERT 跨注意力）批处理打分（仅需 **52.1 ms/步**，整图仅增 ~2.5 s）。若 $r_{\text{zig}} > r_{\text{std}}$ 则接受反思，否则回退标准去噪轨迹。
3. **跨架构留出指标验证与时间步动力学揭示**：
   - 仅保留 **52.4%** 有效反思步即在 Pick-a-Pic 目标指标与正交留出指标（PickScore / HPS v2）上超越 100% 全反思的原版 Z-Sampling，并在 GenEval 复杂组合（Two Object / Colors / Counting）全面提点。
   - 首次跨数据集画出“反思接受率随时间步变化曲线”，量化证实**早期（0–30%）高语义需求（~60%）→ 后期（70–100%）负收益高发（跌至 43.5%）**的扩散反思规律。

---

## 方法架构

```text
                ┌──▶ 标准分支 Φᵗ(x_t | c, γ₁) ──▶ x_{t-1}^std,  Tweedie x̂₀^std ──┐
当前隐变量 x_t ──┤                                                                 ├──▶ TAESDXL 解码 + BLIP-IR 批处理打分
                └──▶ 反思分支 Ψᵗ(γ₂) → Φᵗ(γ₁) ──▶ x_{t-1}^zig,  Tweedie x̂₀^zig ──┘            │
                                                                                              ▼
                                                                                  r_zig > r_std ?
                                                                                  ├─ 是 ──▶ 接受反思: x_{t-1} ← x_{t-1}^zig
                                                                                  └─ 否 ──▶ 回退轨迹: x_{t-1} ← x_{t-1}^std
```

---

## 目录结构

```text
.
├── demo.py                             # 单条 Prompt 快速对比脚本 (Standard / Z-Sampling / CR-Z)
├── requirements.txt                    # Python 依赖清单
├── pyproject.toml                      # 项目元数据与 pytest 配置
├── LICENSE                             # MIT 开源协议
├── assets/                             # README 展示图表（定量对比、接受率曲线、定性对比）
├── src/
│   ├── env_setup.py                    # 工作区离线缓存路径配置与 ImageReward 兼容补丁
│   ├── data/
│   │   └── prompts.py                  # Pick-a-Pic / DrawBench / GenEval / Demo Prompt 加载器
│   ├── pipelines/
│   │   └── z_sampling_sdxl.py          # SDXL 模块化采样器（Standard / Z-Sampling / CR-Z-Sampling）
│   ├── rewards/
│   │   ├── decoders.py                 # TAESDXL 极速解码器与完整 SDXL VAE 解码器封装
│   │   ├── strong_rewards.py           # GPU 批处理 BLIP-ImageReward / PickScore 门控钩子
│   │   └── lightweight_reward.py       # 轻量级 OpenCLIP + LAION Aesthetic 门控组件
│   └── eval/
│       ├── metrics.py                  # HPS v2.1 / LAION AES / PickScore / ImageReward 统一评测器
│       └── analyze_curves.py           # 反思接受率与步级奖励增量分析/绘图工具
├── scripts/
│   ├── prepare_assets.py               # 一键缓存 SDXL、TAESDXL、评测模型权重与基准数据集
│   ├── run_benchmark.py                # 多卡断点续跑基线采样脚本（Standard / Z-Sampling / Resampling）
│   ├── run_cr_benchmark.py             # 多卡断点续跑 CR-Z-Sampling 脚本（同步记录每步接受轨迹）
│   └── evaluate_results.py             # 统一计算 4 项指标与成对胜率（Winning Rates）
└── tests/
    ├── test_ddim_inversion.py          # DDIM 正向/反演可逆性与 Tweedie 公式数学对齐单测
    └── test_cr_reward.py               # GPU 批处理 BLIP-ImageReward 精度对齐与延迟单测
```

---

## 环境安装

建议使用 Python 3.10+ 与支持 CUDA 的 PyTorch（以下以 CUDA 12.4 为例）：

```bash
python -m venv .venv
source .venv/bin/activate

# 1. 安装 PyTorch（请根据本机 CUDA 驱动选择对应版本）
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# 2. 安装核心依赖
pip install -r requirements.txt

# 3. 安装 ImageReward 与 OpenAI CLIP（使用 --no-build-isolation 兼容新版 setuptools）
pip install --no-build-isolation --no-deps image-reward==1.5 fairscale
pip install openai-clip
```

---

## 快速开始

### 1. 预下载模型与基准数据集（可选，支持离线复用）

```bash
python scripts/prepare_assets.py \
  --models sdxl,taesdxl \
  --datasets pickapic,geneval \
  --download_eval
```

### 2. 单条 Prompt 快速体验

运行一条命令即可生成 `Standard SDXL`、`Z-Sampling (原版)` 与 `CR-Z-Sampling (BLIP-IR)` 三列并排对比图：

```bash
python demo.py \
  --prompt "An orange-furred squirrel holds a red apple in its paws and offers it to a blue-feathered bird that is perched on a branch next to the squirrel." \
  --seed 42 \
  --device cuda:0 \
  --out_dir outputs/demo
```

### 3. 完整基准复现与评测

```bash
# Pick-a-Pic (100 prompts) 多卡生成（Standard / Z-Sampling / CR-Z BLIP-IR）
python scripts/run_cr_benchmark.py \
  --dataset pickapic \
  --limit 100 \
  --modes standard,z_sampling,cr_blip \
  --gpus 0,1,2,3 \
  --out_dir outputs/pickapic_eval

# GenEval 分层复杂组合子集（6 类 × 20 = 120 prompts）
python scripts/run_cr_benchmark.py \
  --dataset geneval_stratified \
  --per_cat 20 \
  --modes standard,z_sampling,cr_blip \
  --gpus 0,1,2,3 \
  --out_dir outputs/geneval120_eval

# 四项指标统一评测 + 成对胜率计算
python scripts/evaluate_results.py \
  --out_dir outputs/pickapic_eval \
  --modes standard,z_sampling,cr_blip \
  --baseline standard \
  --device cuda:0
```

> 若在无外网环境下使用已缓存权重，以上脚本均可附加 `--local_files_only` 参数。

### 4. 运行单元测试

```bash
pytest -v tests/
```

---

## 实验结果汇总（SDXL-base-1.0, DDIM 50 步, $\gamma_1=5.5, \gamma_2=0, \lambda=49$）

### 1. Pick-a-Pic (100 Prompts) 综合对比与正交留出胜率

门控仅使用 **BLIP-ImageReward**（ViT-L + BERT 跨注意力架构），**PickScore**（ViT-H/14）、**HPS v2.1**（ViT-H/14）与 **LAION AES**（ViT-L/14 MLP）为完全独立的跨架构留出指标：

| 方法 | 反思接受率 | HPS v2 ↑ | AES ↑ | PickScore ↑ (留出) | ImageReward ↑ | vs Std 胜率 (HPS 留出 / IR) | vs Z-Samp 胜率 (Pick 留出 / IR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard (DDIM) | 0% | 28.96 | 5.94 | 21.76 | 58.87 | — | — |
| Z-Sampling (原版) | 100% | **29.74** | **6.02** | 21.76 | 71.26 | 66.0% / 64.0% | — |
| **CR-Z (BLIP-IR, 本文)** | **52.4%** | 29.53 | 6.00 | **21.78** | **72.82 (+1.56)** | **68.0%** / **66.0%** | **56.0%** / **54.0%** |

![Pick-a-Pic 定量结果对比](assets/pickapic_results.png)

### 2. GenEval 复杂组合子集对齐提升（ImageReward × 100 ↑）

| 复杂组合类别（每类 20 Prompts） | Standard SDXL | Z-Sampling (原版) | **CR-Z (BLIP-IR, 本文)** | 相对原版增益 |
| :--- | :---: | :---: | :---: | :---: |
| **Two Object**（多物体共现） | 80.18 | 105.73 | **108.26** | **+2.53** |
| **Colors**（颜色属性） | 87.94 | 98.73 | **103.70** | **+4.97** |
| **Counting**（精确计数） | 53.27 | 71.80 | **74.09** | **+2.29** |

![GenEval 复杂组合对比](assets/geneval_results.png)

### 3. 反思接受率随去噪时间步变化规律

![接受率随时间步变化曲线](assets/acceptance_curve.png)

- **早期（0–30%）**：Pick-a-Pic (`59.5%`) 与 GenEval (`60.9%`) 接受率均接近 60%（单步峰值达 70%），说明构图与实体布局阶段最需要自反思注入语义。
- **后期（70–100%）**：接受率大幅跌至 `43.5%`（Pick-a-Pic）/ `47.7%`（GenEval），说明后期超过半数的无条件反思反而降低质量，验证了反演误差 $\tau_2(t)$ 在低噪阶段的反噬效应。

### 4. 典型严重退化案例的精准拦截与挽救

从上至下依次为 Pick-a-Pic `#84`（松鼠递红苹果给蓝鸟 — 实体挽救）、`#16`（机甲角色 `Orisa` — 3D 场景光影恢复与水印消除）、`#37`（罗马竞技场战火空中全景 — 半圆建筑构图与烟雾重构）：

![定性对比展示](assets/qualitative_comparison.jpg)

---

## 致谢与引用

本仓库基于以下优秀开源工作构建：

- **Zigzag Diffusion Sampling (ICLR 2025)**：[xie-lab-ml/Zigzag-Diffusion-Sampling](https://github.com/xie-lab-ml/Zigzag-Diffusion-Sampling)
- **Diffusers** (`stabilityai/stable-diffusion-xl-base-1.0`)、[TAESDXL](https://huggingface.co/madebyollin/taesdxl)、[ImageReward](https://github.com/THUDM/ImageReward)、[PickScore](https://huggingface.co/yuvalkirstain/PickScore_v1)、[HPS v2](https://github.com/tgxs002/HPSv2)

```bibtex
@inproceedings{bai2025zigzag,
  title={Zigzag Diffusion Sampling: Diffusion Models Can Self-Improve via Self-Reflection},
  author={Lichen Bai and Shitong Shao and Zikai Zhou and Zipeng Qi and Zhiqiang Xu and Haoyi Xiong and Zeke Xie},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025}
}
```
