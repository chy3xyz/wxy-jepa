<div align="center">

# WXY-JEPA

### 三源合恰世界模型 · 物 → 象 → 义

**物层给观测 · 象层守恒商集不变量 · 义层驱动预测、规划与可失败拒答**

[![CI](https://github.com/chy3xyz/wxy-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/chy3xyz/wxy-jepa/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![CPU & Apple MPS](https://img.shields.io/badge/Runs%20on-CPU%20%7C%20Apple%20MPS-success.svg)](#快速开始)
[![GitHub stars](https://img.shields.io/github/stars/chy3xyz/wxy-jepa?style=social)](https://github.com/chy3xyz/wxy-jepa)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

[English](README.md) · [简体中文](README_zh.md) · [架构](docs/architecture.md) · [理论](docs/zh/theory_zh.md) · [实验](docs/experiments.md) · [复现](docs/reproduction.md) · [路线图](docs/roadmap.md)

</div>

---

> **🔥 v1.5.3 核心进展（2026-12）**
> - **96×96 PushT 零特权纯三源闭环突破（`--no_priv_state --causal_self`）**：在**零真值物理状态标签**、**零脚本专家意图头**的纯三源条件下，单步排序 `ρ_wxy` 从 `−0.037 → +0.506`（追平特权版 `+0.518`），义泄漏 `κ_leak` 从 `0.599 → 0.388`，象层入回路 `guarded_sigma` 跃升 **3.9×**（`0.156 → 0.606`，独立 seed-456 评测 **`0.680`**），3/3 种子全部反超 `greedy_wxy`。
> - **义可失败与物的抵抗（`--ens 3 --eval_failure`）**：3 成员 bootstrap 集成预测器 + 物/象残差实现正常局 Risk-Coverage 单调上升（PushT `0.92 → 0.97`，`fail_AUROC = 0.75`），在 25% 遮挡噪声与不可行目标上实现 **100% 自动拒答（`AUROC = 1.00`）**。
> - **诚实证伪与负面结果公开**：完整公开打乱 `do` 标签消融（`guarded: 0.667 → 0.383`）、held-out 种子 3–5（`0.494–0.506`）、高 K 假合恰反例（`K=0.888` 却 `ρ_wxy≈0`），并提供一键聚合脚本 [`scripts/aggregate_results.py`](scripts/aggregate_results.py)。

![WXY-JEPA v1.5.3 三源合恰核心实验结果](docs/assets/tri_source_results.png)

---

## 为什么做这个项目？

生成式世界模型试图重建每一个像素，最终不可避免地拟合噪声（“执物求全”）；而只去掉解码器的 JEPA 本身也并不自动带来智能。**WXY-JEPA** 是一个可在普通笔记本 CPU（或 Apple Silicon MPS）上几分钟跑通的最小可证伪研究原型，将世界模型显式拆解为三个可独立测量、可证伪的来源：

| 来源 | 角色定位 | 代码实现 |
|---|---|---|
| **物 Matter** | 原始、带噪、瞬时的观测与动力学预测 | `Encoder`、`Decoder`（仅作验证器）、`Predictor` / `pred_ens` |
| **象 Form** | 商集不变量：剥离表层差异后仍守恒的结构 | `FSQ`（16 维 × 16 级码本）、`SymbolicDynamics` Σ、`Lift`、`IDM`、`EdgeHead` |
| **义 Meaning** | 目标条件下的价值度量、决策与可失败拒答 | `MeaningSpace`（8 个义原子 + 拉回度量 `d_g`）、`IntentActor` `G_η`、`sadl_bridge`、三源规划器 |

所有实验强制使用**三元组评测**：**合恰度 `K` · 单步排序 `ρ` · 闭环成功率**（外加 `κ_leak` 与不确定性拒答），因为任何单一指标都可以被捷径“刷高”。

---

## 系统架构

![WXY-JEPA 架构图](docs/assets/architecture.svg)

```
物 Matter  o_t ──► Encoder E ──► s_t ∈ R^64 ──► Predictor P(s_t, a_t) ──► ŝ_{t+1}
                                  │                                          ▲
                                  ├─► FSQ (16×16) ─► z_t ─► Σ(z_t, do) ─► ẑ ─► Lift L
                                  │
象 Form                           └─► 辅助：IDM / EdgeHead / ContactHead
义 Meaning d_g(s, ŝ; g) + 象层候选池 guarded_sigma / 意图头 G_η + SADL + 不确定性弃权 ──► 闭环规划
```

完整张量契约与验收判据见 [`SPEC.md`](SPEC.md)，详细架构导览见 [`docs/architecture.md`](docs/architecture.md)，理论 v2.0 见 [`docs/zh/theory_zh.md`](docs/zh/theory_zh.md)。

---

## 核心实验总览

所有原始单-seed JSON 均保存在 [`results/`](results/)，可通过 `python scripts/aggregate_results.py` 一键重生成。完整实验报告与消融表见 [`docs/experiments.md`](docs/experiments.md)。

### 1. 96×96 PushT 纯三源自监督突破（3 种子，零真值状态监督 + 零脚本意图头）

| 配置（3 种子 mean ± SD） | 真值状态监督 | 脚本意图头 | `K` | `κ_leak` ↓ | `ρ_wxy` ↑ | `ρ_euc` | `greedy_wxy` | `guarded_sigma`（Σ入回路） | 独立测试集（seed 456） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pusht_pure_tri`（基线） | 无 | 无 | 0.888±0.006 | 0.599±0.088 | −0.037±0.074 | −0.379 | 0.150±0.027 | 0.156±0.028 | 0.172±0.021 |
| **`pusht_pure_tri_causal`** | **无** | **无** | 0.759±0.069 | **0.388±0.077** | **+0.506±0.086** | −0.151 | **0.544±0.116** | **0.606±0.091** | **0.680±0.095** |
| **`v16_pusht_pure_s4stable_gauge`**（零特权多步+规范不变） | **无** | **无** | **0.770±0.035** | 0.440±0.150 | +0.485±0.124 | −0.068 | 0.461±0.204 | **`gs_roll = 0.483`** (`κ2=0.111`) | s1 `c_sig = 0.783` (`learned` `0.850`) |
| `pusht_goal_sadl`（特权参考） | 有 | 有 | 0.863±0.015 | 0.662 (s0) | +0.518±0.096 | −0.588 | 0.678±0.140 | **0.744±0.116** | 0.92 (s0) |
| **`v16_pusht_ms_cont`（v1.6 多步义尺度 + 连续头）** | 有 | 连续头 | **0.868±0.019** | 0.588±0.096 | **+0.592±0.090** | −0.443 | 0.778±0.244 | **`gs_roll = 0.822`** / **`c_grd_roll = 0.772`** | s0 `c_sig = 0.983` |

### 2. 32×32 Push 主线与诚实证伪审计（3–6 种子）

| 配置 | 种子 | `K` | `ρ_wxy` | `ρ_euc` | `greedy_wxy` | `guarded (k=8, H=1)` | `guarded_sigma` |
|---|---|---:|---:|---:|---:|---:|---:|
| Base（v1.2） | 0–2 | 0.839±0.004 | 0.634±0.003 | 0.355 | 0.461±0.106 | — | — |
| Goal + SADL（调参种子） | 0–2 | 0.843±0.012 | 0.569±0.043 | 0.562 | 0.494±0.035 | **0.667±0.088** | — |
| Goal + SADL（held-out 种子） | 3–5 | 0.834±0.031 | 0.542±0.033 | 0.607 | 0.378±0.048 | 0.494±0.052 | 0.389±0.057 |
| Goal + SADL + `--no_priv_goal` | 3–5 | 0.832±0.033 | 0.530±0.028 | 0.608 | 0.367±0.072 | 0.506±0.083 | 0.311±0.048 |
| Goal + SADL + `--shuffle_intent_do` | 0–2 | 0.840±0.005 | 0.615±0.020 | 0.344 | 0.467±0.121 | **0.383±0.059** | 0.428±0.134 |

### 3. 义可失败与物的抵抗（`--ens 3 --eval_failure`，seed 0）

| 模型 | 规划模式 | 正常局成功率 | Risk-Coverage（100 / 85 / 70 / 50%） | 失败预测 AUROC | 25%遮挡+噪声 拒答率 / AUC | 不可行目标 拒答率 / AUC |
|---|---|---:|---|---:|---:|---:|
| `pusht_priv_ens_v2_s0` | `guarded_sigma` | 0.92 | 0.92 → 0.94 → 0.95 → **0.97** | **0.75**（集成 **0.78**） | **1.00 / 1.00** | **1.00 / 1.00** |
| `pusht_pure_tri_causal_s0` | `guarded_sigma` | 0.80 | 0.80 → 0.86 → 0.86 → **0.87** | **0.71** | **1.00 / 1.00** | **1.00 / 1.00** |
| `push_priv_ens_v2_s0` | `guarded_sigma` | 0.27 | 0.27 → 0.31 → 0.31 → **0.33** | 0.69 | **1.00 / 0.99**（抗噪保持 0.28） | 0.65 / **0.91** |

> **关键口径与未达标项透明披露**：
> - `K` 定义为加权指数聚合 `K = exp(-(0.2κ1 + 0.2κ2 + 0.3κ3 + 0.3κ4))`（不含纯物层重建基线 `κ1′`）。
> - 基线模型仍有三项补充指标未达 `SPEC.md` §4.1 阈值：`κ_coh = 0.566`（<0.30）、`κ5 = 0.431`（<0.35）、`κ_leak = 0.466`（<0.10；PushT `--causal_self` 降至 `0.388`）。
> - **值得保留的负面结论**：排序优势不自动等于控制优势；`--metric white` 可靠分布对齐骗过 `κ4` 却让排序崩到 `0.037`；`--contact` 惩罚单调伤闭环（0.533→0.117）；`--causal_self` 在 32×32 稠密前景小图上是负迁移，专治高分辨率稀疏前景域；曾撤回 3 条小样本早期说法（详见 `docs/experiments.md`）。

---

## 快速开始

```bash
# 1. 创建环境并安装依赖（支持纯 CPU 或 Apple Silicon MPS）
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy matplotlib pytest
pip install -e .

# 2. 运行全部单元测试（< 3 秒）
pytest -q tests && python scripts/test_roll.py && python scripts/test_intact_sadl.py

# 3. 跑 96×96 PushT 零特权纯三源闭环 + 义可失败评测（Apple Silicon 加 --device mps，~1 分钟）
python -m wxyjepa.train --env pusht --device mps --episodes 400 \
    --s1 1200 --s2 1000 --s3 500 --s4 150 \
    --sadl 0.01 --no_priv_state --causal_self --ens 3 --eval_failure \
    --seed 0 --out results/run_pusht_pure_tri_causal_s0.json

# 4. 一键聚合所有实验结果表 / 重新生成首页汇总图
python scripts/aggregate_results.py
python plot_tri_source.py
```

---

## 仓库结构

```text
wxyjepa/
  env.py          32×32 2D 推块域、渲染与粘着接触物理
  env_t.py        96×96 PushT 域变体
  domain.py       域适配注册表
  model.py        L0 物（Enc/Dec/Pred/pred_ens/act_idm）、L1 象（FSQ/Σ/Lift/IDM/Edge）、L2 义（MeaningSpace/不确定性）
  intent.py       INTACT 风格意图头 G_η（可选）
  sadl.py         SADL 供需容量匹配正则（可选）
  roll.py         Roll-JEPA 循环预测器与动作块头（诊断基线）
  train.py        S1–S4 四阶段课程、κ 指标、排序评测、三源规划器与 failure_eval
scripts/          aggregate_results.py、诊断/扫描脚本、自包含单测（test_roll / test_intact_sadl）
tests/            核心张量契约、持久化与去特权冒烟测试
results/          全部单-seed 原始实验 JSON
docs/             architecture / theory / experiments / reproduction / usage_scenarios / roadmap
SPEC.md           模块接口、张量契约、验收判据与实现边界
```

---

## 已知边界

本原型用于**结构验证与可控证伪**，不是大规模视觉基准：小型 CNN 而非 ViT、图结构退化为单接触边、33 符号离散动作字母表（≈11° 量化误差）、义原子为学习方向而非语义预设、粘着接触物理；默认配置包含特权状态 `readout` 监督（可用 `--no_priv_state` 关闭）。详见 [`SPEC.md`](SPEC.md) §5 与 [`docs/usage_scenarios.md`](docs/usage_scenarios.md)。

---

## 引用（Citation）

如果本项目对你的研究或工程有帮助，欢迎通过 [`CITATION.cff`](CITATION.cff) 或以下 BibTeX 引用：

```bibtex
@software{wxyjepa2026,
  title   = {WXY-JEPA: A Minimal Tri-Source (Matter-Form-Meaning) World Model on Joint Embedding Predictive Architectures},
  author  = {{WXY-JEPA Contributors}},
  year    = {2026},
  version = {1.5.3},
  url     = {https://github.com/chy3xyz/wxy-jepa},
  license = {MIT}
}
```

## 开源协议

[MIT](LICENSE) © 2026 WXY-JEPA Contributors。欢迎通过 [Issue](https://github.com/chy3xyz/wxy-jepa/issues) 或 [PR](CONTRIBUTING.md) 参与贡献。
