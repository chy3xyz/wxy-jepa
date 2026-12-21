<div align="center">

# WXY-JEPA

### 三源合恰世界模型 · 物 → 象 → 义

**物层给观测 · 象层守恒商集不变量 · 义层驱动预测与规划**

[![CI](https://github.com/chy3xyz/wxy-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/chy3xyz/wxy-jepa/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![CPU & Apple MPS](https://img.shields.io/badge/Runs%20on-CPU%20%7C%20Apple%20MPS-success.svg)](#快速开始)
[![GitHub stars](https://img.shields.io/github/stars/chy3xyz/wxy-jepa?style=social)](https://github.com/chy3xyz/wxy-jepa)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

[English](README.md) · [简体中文](README_zh.md) · [文档](docs/) · [理论](docs/zh/theory_zh.md) · [实验](docs/experiments.md) · [复现](docs/reproduction.md) · [使用场景](docs/usage_scenarios.md)

</div>

---

> **快速导航**：英文主页见 [README.md](README.md)；
> 架构说明见 [docs/architecture.md](docs/architecture.md)；
> 理论 v2.0 见 [docs/theory.md](docs/theory.md) 与 [docs/zh/theory_zh.md](docs/zh/theory_zh.md)；
> 使用场景见 [docs/usage_scenarios.md](docs/usage_scenarios.md)；
> 变更记录见 [CHANGELOG.md](CHANGELOG.md)，贡献指南见 [CONTRIBUTING.md](CONTRIBUTING.md)。

![WXY-JEPA 架构图](docs/assets/architecture.svg)

![WXY-JEPA v1.5.3 三源合恰核心实验结果](docs/assets/tri_source_results.png)

### 快速开始

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[plot]"

# 推荐操作点：INTACT goal 意图头 + SADL，部署用 guarded（k=8, H=1）
python -m wxyjepa.train --episodes 400 --s1 1200 --s2 1000 --s3 500 --s4 150 \
    --intent_goal 0.05 --sadl 0.01 --seed 0 --out results/run_goal_sadl.json
```

### 核心结论（3 种子，详见 [docs/experiments.md](docs/experiments.md)）

- **推荐操作点**：`--intent_goal 0.05 --sadl 0.01` + guarded(k=8, H=1)，闭环 **0.667±0.088**（base CEM 0.283±0.044）。
- **排序 ≠ 控制**：义尺度单步排序 ρ 0.637 vs 潜欧氏 0.355，但贪心闭环 0.517 vs 0.483（统计等价），误差相干偏置在重规划中累积。
- **候选池 × 判别力**：guarded k=2/4/8/16/33 → 0.250/0.478/**0.667**/0.550/0.494，k=8 是真峰。
- **κ4 是一步契约**：任何 ≥2 步前瞻都伤害闭环（H=2→0.350，H=3→0.195，H=8 CEM→0.00）。
- **负结果也要报**：`--metric white` 会让排序崩到 0.037 却让 κ4 变好看；Roll 动作头、local 意图分支均不推荐部署。

---

# WXY-JEPA 最小原型

三源合恰世界模型（物 / 象 / 义）的可运行实现。域：2D 推块（32×32 观测，连续位移动作）。
纯 CPU，4 核约 2.5 分钟跑完「采集 → S1 物层 → S2 象层 → S3 义层 → S4 联合 → 指标 → 规划」。

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
cd wxy-jepa
python3 -m wxyjepa.train --episodes 400 --s1 1200 --s2 800 --s3 500 --s4 150 --out results/run_main.json
python3 plot_results.py        # 生成 results/wxy_jepa_results.png
```

## 目录

```
wxyjepa/
  env.py     2D 推块域 + 渲染 + 数据采集 + 粘着接触物理
  model.py   L0 编码/预测/解码/读出，L1 FSQ/Σ/Lift/IDM/Edge，L2 义原子/度量
  train.py   S1–S4 课程、κ 指标、一步排序评测、三源 MPC
scripts/
  diag.py    预测器/度量诊断（预测误差、动作敏感度、λ 谱、读出精度）
  sweep.py   规划超参扫描（象先验幅度 × 视界）
plot_results.py
SPEC.md      模块接口 / 张量契约 / 验收判据 / 实现边界
```

## 实测（本机 CPU，seed=0，400 episodes / 1.6 万转移）

| 指标 | 值 | 读法 |
|---|---|---|
| κ1 物—象往返 | 0.500 | 经 FSQ 码本绕一圈还能还原图像的程度 |
| κ1′ 物层重建 | 0.462 | 不含码本，纯 L0 自编码 |
| κ2 义读出保持 | 0.093 | 抽象磨掉义维度的程度 |
| κ3 抽象—动力交换 | 0.107 | 函子条件偏差 |
| κ4 预测—代价一致 | 0.067 | 度量与任务代价的偏差 |
| **K 合恰度** | **0.843** | 加权指数 $\exp(-(0.2\kappa_1+0.2\kappa_2+0.3\kappa_3+0.3\kappa_4))$（不含 κ1′） |
| 排序 ρ（WXY / 欧氏 / oracle） | 0.637 / 0.355 / 0.662 | 一步动作代价排序的 Spearman（注：goal+sadl 下为 0.569 vs 0.562） |
| top-1 遗憾（同上） | 0.132 / 0.358 / 0.063 | 选错动作的代价 |
| 闭环·贪心（300 局）| 0.517 / 0.483 / 0.703 | WXY / 欧氏 / oracle（SE≈0.029） |
| 闭环·CEM H=3（60 局）| 0.22 / 0.38 / 0.00 / 0.63 | WXY / 欧氏 / 欧氏H=8 / oracle |
| **未达标补充项**：κ_coh / κ5 / κ_leak | **0.566 / 0.431 / 0.466** | 验收阈值分别为 `<0.30` / `<0.35` / `<0.10`（均未达标，见 `SPEC.md` §4.1） |

## 四个结论（含两个负面结论）

1. **义尺度在「单步排序」上显著优于潜欧氏**：ρ 0.637 vs 0.355，top-1 命中 0.953 vs 0.720，已接近用物理读数当度量的 oracle（0.662 / 0.980）。这复现了 AnisoWM 的度量错位发现。
2. **义尺度在「闭环」中与欧氏统计等价**：贪心 300 局 0.517 vs 0.483（差 0.034 < 1 SE≈0.041，逐种子 0.52/0.54、0.60/0.52、0.43/0.39）。**排序优势没有转化成控制优势**——这是本轮最重要的负面结果。接 2 步 CEM 后反而落后（0.22 vs 0.38），长视界 CEM（H=8）因模型误差累积归零（0.00）。
3. **误差结构比误差大小更致命**：有符号角误差 WXY 均值 −20.9°、std 42°（|均值|/std=0.50，**相干**）；欧氏 −12.5°、std 66°（0.19，**散乱**）。相干偏置在滚动重规划中同向累积成漂移，散乱噪声在重规划中被平均掉——这解释了"单步更准、闭环不更优"。
4. **义坍缩可被诱发且有害**：`--sparse 0.5` 使谱熵 0.47→0.15、遗憾 0.143→0.301、top-1 命中 0.927→0.807。约束有效秩是必要护栏，不是修辞。

已撤回的三条说法（都曾由小样本或错误检查点得出）：①"48 局贪心转正 0.40 vs 0.37"（同检查点 300 局为 0.517 vs 0.483，等价）；②"量化分辨率是象层失效主因"（码格 0.25 ≪ 单步位移 2.05）；③"象层先验作 CEM 初值能改善闭环"（六组扫描全部 0.15–0.20）。

## 已知边界

见 `SPEC.md` §5：小型 CNN 而非 ViT、图结构退化为 1 条边、动作字母表为 16 方向 × 2 幅度 + 驻留 = 33 符号（≈11° 量化误差）、义原子为学习方向而非语义预设、粘着接触物理，且当前原型在 `readout`/`suff`/`factor` 与默认 `goal_feat` 中使用了特权真值状态监督（非纯自监督；可用 `--no_priv_goal` 消融）。这些是为了让整套闭环在 CPU 上可验证结构，而不是可比的 benchmark 结果。

---

## v1.3 增补：INTACT 意图头 + SADL 供需正则（写在代码里）

新增两个模块（均默认关闭，v1.2 基线与旧 checkpoint 完全兼容）：

- `wxyjepa/intent.py :: IntentActor` —— INTACT 意图头 `G_η`，four-slot 特征语法
  `[z_t, m_t, z_t ⊙ m_t, A(a_{t-1})]`，local / goal 两次调用共享同一参数：
  `m_local = s_{t+1} − s_t`（在线编码器，保留梯度）、`m_goal = sg(s_tgt(o_g)) − s_t`
  （EMA 目标编码器 + detach）。33 维离散 do 字母表 → 用 categorical NLL（CE）作 masked Gaussian NLL 的类比。
  开关：`--intent_local 0.1 --intent_goal 0.05`（官方 `config/train/intact_goal.yaml` 的 local/goal 权重）。
  部署：`plan_episode` 新增 `direct`（G_η 众数，一步一 do，零搜索）与 `guarded`（direct 的 top-8 候选用义尺度 d_g 验证）。
- `wxyjepa/sadl.py :: sadl_bridge` —— SADL 供需正则（`CanonicalCapacityMatching` 的
  `reference_excitation_free_energy` 模式，与官方 `zju3dv/SADL` helper 逐式一致，单测见 `scripts/test_intact_sadl.py`）。
  映射：`H = enc` 投影前 128 维隐特征（`Encoder.forward_with_feat`），`Z = s`（64 维物层潜状态），
  `D(Z) = vicreg(s)`（基座已有需求正则）。`q = sqrt(q_reg·q_exc)`，`k = min(F_exc(H), F_tr(H, sg Z))`，
  `S = [log(q+eps) − log(k+eps)]_+²`，`k ≥ q` 时严格为 0。官方超参 `snr=9, ridge=1e-3, eps=1e-6, α=0.5`。
  开关：`--sadl 0.01`（λ_S，官方默认量级）。训练时加在 S1 与 S4（编码器可训的两个阶段）。
- `evaluate()` 现在总是输出 `sadl` 诊断（`h_cef/z_cef/k_exc/k_tr/q/k/kappa_SD`）与（若建了头）`intent_*` 指标。
- 单测：`PYTHONPATH=. python3 scripts/test_intact_sadl.py`（需 `/tmp/ref/SADL` 官方克隆做对照）。

### v1.3 实测推荐配置（3 种子，push 域）

```bash
# 最优操作点：只开 goal 意图头 + SADL，部署用 guarded（G_η 众数做候选池、义尺度 d_g 复核）
python3 -m wxyjepa.train --episodes 400 --s1 1200 --s2 1000 --s3 500 --s4 150 \
    --intent_goal 0.05 --sadl 0.01 --seed 0 --out results/run_goal_sadl.json
```

3 种子均值：guarded 闭环 0.667±0.088（base CEM-wxy 0.283±0.044；goal-only 0.594±0.067），
直接 Direct 只有 0.10±0.02（必须配义尺度复核）；wxy CEM 本身不被意图头改善（0.278±0.063）。
local 分支是负结果（--intent_local 单独开把 CEM-wxy 拉到 0.10、排序 regret 0.129→0.199），不要开。

---

## v1.4 增补：借鉴 Roll-JEPA（时间分解循环预测器 + 双端共享动作块头）

来源：`https://github.com/teee000/Roll-JEPA`（2026-12 开源，LIBERO 40 任务联合训练 96.70%，无 arXiv）。
按本原型（64 维潜状态、2 维连续动作、33 符号离散 do 字母表）做了最小忠实移植，默认关闭、旧 ckpt 兼容：

- `wxyjepa/roll.py :: RolloutPredictor` —— **时间分解**：共享 step MLP
  `z_{k+1} = f(z_k, Proj(a_k·20))`，K=4 步 BPTT 只在终点与 `enc(o_{t+K})` 算 MSE（`--roll_w`）。
- `wxyjepa/roll.py :: RollActionPolicy` —— **双端共享动作头**：同一 MLP 在 `s_t`（预测当前 C 步动作块）
  与 `s_{t+K}`（预测下一段动作块）各谓一次，L1（动作除以 `U_MAX=0.08` 归一），
  输入 `[s, goal_feat]`（goal_feat 类比官方 task embedding），dropout 0.08（`--roll_policy_w`）。
- 两端编码均走**在线编码器**（无 EMA target / 无 stop-gradient），对应官方"无防坍缩项"。
  另有 `--roll_noreg`：预测目标也不 detach 且关掉 VICReg，用来复现官方"动作监督代替防坍缩"的主张。
- 新增规划模式（仅当模型带 roll/policy 时加入 `plan_eval`）：
  - `roll_wxy_h4 / roll_wxy_h8 / roll_euclid_h4 / roll_euclid_h8`：用 `roll.step` 做 CEM 的动力学（替代 `m.pred`）；
  - `roll_policy`：解耦部署——预测器整体移除，动作头只看 `(s_t, goal_feat)` 输出动作块，每步只取首动作再重规划；
  - `roll_policy_exec`：开环执行整段动作块再重规划（对应官方 `action_execution_horizon`）。
- `evaluate()` 输出 `roll` 诊断：`feat_rel_err`（K 步预测终点潜状态相对误差）、`persist_rel_err`（持久基线）、
  `policy_chunk_l1 / policy_first_l1 / policy_first_do_acc`（首动作落到 33 do 字母表最近邻的准确率）。
- 单测：`PYTHONPATH=. python3 scripts/test_roll.py`（形状、BPTT 每步梯度、动作敏感性、旧 ckpt 兼容）。
- 线程提示：多进程并行时设 `WXY_THREADS=1/2`（`torch.set_num_threads` 现在读该环境变量；
  实测 3 进程 × 4 线程超订在小批量 MLP 上会慢 ~50×）。

### v1.4 实测（3 种子，push 域，400 ep / plan n=60）

| 配置 | K | 排序 ρ(wxy) | wxy CEM | roll_wxy_h4 | roll_policy | roll_policy_exec | guarded | greedy_wxy | feat_rel_err | policy_do_acc |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.839±0.004 | 0.634±0.003 | 0.283±0.044 | – | – | – | – | 0.461±0.106 | – | – |
| **goal+sadl**（v1.3 最佳） | 0.843±0.012 | 0.569±0.043 | 0.278±0.063 | – | – | – | **0.667±0.088** | 0.494±0.035 | – | – |
| roll-only | 0.845±0.007 | 0.596±0.063 | 0.189±0.125 | 0.133±0.033 | 0.122±0.026 | 0.194±0.042 | – | 0.283±0.100 | **0.139±0.007**（持久 0.394） | 0.400±0.015 |
| roll-noreg | 0.764±0.024 | 0.634±0.035 | **0.539±0.054** | 0.289±0.144 | 0.100±0.029 | 0.117±0.033 | – | 0.500±0.159 | 0.359±0.012 | 0.410±0.014 |
| goal+sadl+roll | **0.855±0.013** | 0.571±0.033 | 0.189±0.026 | 0.150±0.050 | 0.144±0.079 | 0.200±0.017 | 0.611±0.107 | 0.333±0.044 | 0.140±0.003 | 0.415±0.027 |
| goal+sadl+roll-noreg | 0.791 (s0) | 0.531 | 0.350 | 0.233 | 0.150 | 0.233 | 0.500 | 0.433 | 0.375 | 0.414 |

### v1.4 结论（含负结果）

1. **时间分解预测器能学**：K=4 步循环预测把终点潜状态相对误差从持久基线的 0.39 降到 **0.14**（三颗种子稳定）。
2. **但它的价值不在当规划器**：`roll_*` CEM（0.13–0.29）、`roll_policy`（0.10–0.14）、`roll_policy_exec`（0.12–0.20）
   都远低于 v1.3 的 `guarded`（0.667±0.088）；Roll-JEPA 解耦动作头在 33 符号离散控制上只做到首动作 ~41% 命中，不够。
3. **叠加到最佳配置是"合恰度↑、控制↓"**：goal+sadl+roll 的 K 最高（0.855±0.013），但 guarded 0.611±0.107（逐种子 0.73/0.53/0.57 vs 0.73/0.70/0.57），
   wxy CEM 0.189±0.026（vs 0.278±0.063）。**默认不推荐开启 `--roll_w/--roll_policy_w` 做部署。**
4. **无防坍缩（`--roll_noreg`）不是免费的**：谱熵 0.914 不降（无硬坍缩，但注意本原型的 readout 回归仍是对物理状态的监督），
   SADL 约束失活（κ_SD −0.47，桥损 0；`d/d0` 0.93 vs 0.12），K 掉到 0.764±0.024、k2/k3/k4 全面变差；
   **唯一亮点**是 wxy CEM 0.539±0.054（三颗种子 0.52/0.60/0.50）、greedy_wxy 0.50——即去掉 VICReg 后潜空间被 roll 损失重塑，
   义尺度下的局部搜索变强，但几何合恰度变差。这是"控制指标可以靠破坏几何一致性刷高"的反例，不能只看 CEM。
5. **副产物**：只要加 roll 损失，潜欧氏距离与真实动作代价反相关（ρ_euclid −0.37~−0.41 vs base +0.40 / goal+sadl +0.56）——
   表征发生了整体旋转，"不加度量直接用潜欧氏"完全失效。正好反证 v1.2 结论：义尺度度量是必须的。

### v1.4.1 增补：Roll 损失的作用机制被拆开（`--roll_sg`、guarded 模式族）

- `--roll_sg`：roll 损失对编码器 stop-gradient。用来隔离"表征被旋转"这一副作用。
  实测：`ρ_euclid` 从 −0.41 回到 +0.43（与 base 同号），K 保持 0.846–0.854，
  代价是预测器 `feat_rel_err` 0.14 → 0.23–0.26（在冻结表征上追本来就该更差）。
  **结论：表征旋转是梯度回传造成的，不是预测器本身。**
- `plan_episode` 新模式族（用于拆解 guarded）：
  - `guardedk<K>`：候选池宽度扫描。k=2/4/8/16/33 → 0.250/0.478/**0.667**/0.550/0.494（3 种子）。
    k=33 等于纯 d_g 全搜（= greedy_wxy），与训练期 greedy 数值逐位吻合。**k=8 是真峰。**
  - `guardedh<H>`：H 步 m.pred 复核。H=2 → 0.350，H=3 → 0.195（单调崩）。
  - `guardedb<w>`：一步/两步代价凸组合。w=0.1/0.2/0.3 → 0.594/0.511/0.489。
  - `guarded_roll`：G_η top-8 + Roll 预测器 4 步推演 + d_g 复核 → 0.306。
  - **结论：κ4 是一步契约，任何 ≥2 步前瞻都伤害闭环。**
- 新脚本：
  - `scripts/diag_rotation.py`：CKA / 逐维 |corr| / 正交 Procrustes R²，量化"潜空间是否还能直接当度量"。
    实测 goal+sadl vs roll-only：CKA 0.875、R²(允许旋转) 0.698、R²(不许旋转) −0.468 —— 坐标系被转走 + 缩 33%；
    roll-noreg：‖Z‖ 10.08 → 1.21（幅度塌 88%）、CKA 0.16，而谱熵 0.914 完全看不见（**谱熵测不出幅度与方向**）。
  - `scripts/eval_modes.py`：对已有 ckpt 做后验规划评估，模式扫描成本从 ~4 min 降到 ~1 min。

### v1.5 增补：按三源理论 v2.0 审计后的代码调整（含两个负结果）

- **`evaluate()` 新增象层幅度诊断**：`z_norm / z_std / z_mean_norm`（此前只有 `spec_entropy`，
  测不出幅度塌缩：`roll_noreg` 范数 10.08→1.21 时谱熵仍 0.914）。
- **`--metric white`（负结果，勿用于部署）**：义尺度定义在白化规范坐标 \(z\mapsto(z-\mu)\Sigma^{-1/2}\) 上。
  goal+sadl 的 wxy 排序 ρ 0.606→0.037、guarded 0.733→0.100；roll 版 ρ −0.145。
  唯一收获：白化欧氏把 roll_only 的 `ρ_euclid` 从 −0.491 修到 −0.124（旋转只解释一半，另一半是非线性重排）。
  结论：无监督全局白化会放大非任务方向，规范不变度量必须任务监督地学。
- **`--intent_local_detach`（半正，仍不建议开 local）**：local 分支 \(s_{t+1}\).detach() 只训 \(G_\eta\)。
  local-only 的 wxy CEM 0.100→0.283、greedy 0.133→0.300、K 0.8495→0.8345——治好"义伤象"，但 local 仍无增益。
- **诊断口径修正**：`kappa4` 单项可被"分布量级对齐"骗过（white 模型 κ4 0.091 优于 base 0.074，但 ρ_wxy 仅 0.037）；
  强制与 Spearman ρ 并报；`ranking_eval` 默认加 `euclid_white` 对照。

### v1.5.1–v1.5.3 增补：三源“合恰”审计修复、象层入回路、义可失败与纯三源 PushT 突破

- **文档/代码/CI 一致性收口**：修正 `K` 公式说明、同步 `SPEC.md` 至 v1.5、持久化规划属性到 ckpt、自包含 `test_intact_sadl.py` 参考校验并纳入 CI、新增 `scripts/aggregate_results.py` 聚合器与 `evaluate()` 内建 `fsq_perplexity` / `fsq_equiv_cost_ratio` / `kappa_leak`。
- **三条可证伪审计实验（`push` 域）**：打乱 `do` 标签使 `guarded` 跌至 `0.383±0.059`（证实 `push` 域增益来自脚本监督）；held-out 种子 3–5 上 `guarded` 回落至 `0.494–0.506`（原 s0–s2 存在选择偏差）。
- **象层 `Σ` 入回路与 96×96 PushT 3-seed**：新增 `guarded_sigma` / `guarded_hybrid`；在带特权 PushT 上三颗种子全部反超 `guarded`（`0.744` / `0.761` vs `0.678`）。
- **义可失败与物的抵抗（`--ens 3 --eval_failure`）**：引入 3-member 集成预测器 + 物层当前/目标帧残差 + 象层对易子分歧，实现正常局 Risk-Coverage 单调上升（PushT `0.92→0.97`，`fail_AUC=0.75`）与 25% 遮挡噪声 / 不可行目标 **`90%–100%` 自动拒答（AUROC 0.90–1.00）**。
- **纯三源自监督闭环突破（`--no_priv_state --causal_self`，零真值状态 + 零意图头）**：在 96×96 PushT 上把 `ρ_wxy` 从 `−0.037` 拉升至 **`+0.506±0.086`**、`κ_leak` 从 `0.599` 压至 **`0.388±0.077`**、`guarded_sigma` 从 `0.156` 跃升 **3.9×** 至 **`0.606±0.091`**（独立测试集 **`0.680±0.095`**，3/3 种子反超 `greedy_wxy`）且保持 100% OOD/不可行拒答（详见 [docs/experiments.md](docs/experiments.md) §7–§9）。
