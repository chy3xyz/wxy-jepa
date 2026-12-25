<div align="center">

# WXY-JEPA

### A Tri-Source World Model · 物 → 象 → 义

**Matter (物) gives observation · Form (象) keeps quotient invariants · Meaning (义) drives prediction and planning**

[![CI](https://github.com/chy3xyz/wxy-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/chy3xyz/wxy-jepa/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![CPU & Apple MPS](https://img.shields.io/badge/Runs%20on-CPU%20%7C%20Apple%20MPS-success.svg)](#quickstart)
[![GitHub stars](https://img.shields.io/github/stars/chy3xyz/wxy-jepa?style=social)](https://github.com/chy3xyz/wxy-jepa)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

[English](README.md) · [简体中文](README_zh.md) · [Docs](docs/) · [Theory](docs/theory.md) · [Experiments](docs/experiments.md) · [Roadmap](docs/roadmap.md)

</div>

---

> **🔥 What's New in v2.1 / v4–v9.1 (Dec 2026 — External Robotics Benchmarks, Online Adaptation & DINOv2)**
> - **Official `gym_pusht/PushT-v0` (206 human demos, 3-seed, `8.14M` from scratch, zero pretraining)**: With `chunk=8, exec=4` + `ResNetSpatialBackbone` + `TemporalFlowActionHead` (1D U-Net + Heun-5) + 3-member pessimistic WXY guard, **`flow_direct` reaches `0.967 ± 0.003` reward** (`90.0% ± 2.0%` `Succ≥0.95`, `145 Hz` CPU), **`wxy_flow_guarded` sets the highest 3-seed success rate at `91.3% ± 7.0%`** (`98% / 84% / 92%`, `86 Hz` CPU), and **`wxy_gmm_guarded` hits `0.938 ± 0.021` / `86.7% ± 3.1%`** (`+4.7%` over `gmm_direct`, 3/3 seeds ≥, `267 Hz` CPU). Full 4-way Leave-One-Out ablation in [`docs/experiments.md`](docs/experiments.md) §14.
> - **Official 3D MuJoCo 14-DoF `gym_aloha/AlohaTransferCube-v0` (50 human demos)**:
>   - **v6 ImageNet-1K pretrained `PretrainedResNetSpatialBackbone`** (`resnet18_spatial`, `160×216`, **`18.80M` deploy params**, 3-seed): **`flow_e24 = 62.0% ± 4.0%`** (`66%/62%/58%`, `68 Hz` CPU, exceeding published 50-demo human ACT `50%` at 4.3× fewer params), **`wxy_flow_e24 = 60.0% ± 2.0%`** (`86.7%` Lift), and **`wxy_gmm_te (p≥0.25) = 47.3% ± 1.2%`** (`90.7%` Lift, 3/3 seeds ≥, `138 Hz` CPU).
>   - **v7 3D Form Layer (`ContinuousFormLayer`) + Multi-Step Latent MPC + OOD Suite**: `96.68%` self-supervised 5-phase contact accuracy (`16,053` FSQ codes); unseen holdout `74–76%` Succ / `96%` Lift; **`+6%`** rescue under `20% action_drop` (`52% → 58%`); automatic OOD detection **`AUROC = 0.9239`** (`25% occlusion`) and **`0.9119`** (`sensor_noise`).
>   - **v8 Online Self-Supervised World-Model Adaptation (`OnlineWorldModelAdapter` + `OnlineInputStatAligner`)**: Zero expert labels, zero external rewards, frozen encoder (`5.5–13.6 s` MPS/round, 50/50 offline replay + L2 anchor + safety-gate). Cuts online latent `predMSE` monotonically by **`-37.8%` to `-45.9%`** with zero Clean forgetting, and recovers closed-loop success under warm-dim noisy lighting from **`46.7% → 66.7%` (`+20.0%`)** (`flow_direct` stays at `50.0%`).
>   - **v9 / v9.1 Unified Frozen DINOv2-Small-reg4 Spatial Backbone (`dinov2_s_spatial`, `28.59M` deploy, `51–54 Hz` CPU)**: Frozen `vit_small_patch14_reg4_dinov2` + `0.55M` 3×3 SpatialSoftmax decoder trained with generic 3-view hue/noise augmentation + cross-view latent invariance (`L_inv`). Unifies **Clean Holdout (`76.7%` WXY)**, **unseen purple-blue cube (`63.3–70.0%`, `90%` Lift)**, **unseen emerald-green cube (`60.0–66.7%`)**, and **noisy warm-dim lighting (`70.0%` Flow / `63.3% → 66.7%` after `9.1 s` Online-R1, `predMSE = 0.0158`, Clean Ret `60.0%`)** inside one model.
> - **Unified Cross-Domain Replanning Window**: PushT (`10 Hz`, `exec=4` = `0.40 s`) and ALOHA (`50 Hz`, `exec=24` = `0.48 s`) independently converge to the same **`0.40–0.48 s`** physical execution horizon.
> - **Core Library (`25/25 pytest` passing)**: Pluggable `ResNetSpatialBackbone`, `PretrainedResNetSpatialBackbone`, `FrozenDINOv2SpatialBackbone`, `ContinuousFormLayer`, `MultiStepLatentMPC`, `OnlineWorldModelAdapter`, `OnlineInputStatAligner`, `TemporalFlowActionHead`, and `filter_in_manifold`.

<details>
<summary>Previous release highlights (v1.5.3)</summary>

> - **Zero-Privilege Pure Tri-Source Breakthrough on PushT 96×96 (`--no_priv_state --causal_self`)**: With **zero ground-truth state labels** and **zero scripted-expert intent BC**, `ρ_wxy` jumps from `−0.037 → +0.506`, `κ_leak` drops from `0.599 → 0.388`, and Form-in-the-loop `guarded_sigma` jumps **3.9×** (`0.156 → 0.606`, independent seed-456 eval **`0.680`**), beating `greedy_wxy` on all 3 seeds.
> - **Fallible Meaning & Matter Resistance (`--ens 3 --eval_failure`)**: 3-member bootstrap ensemble + Matter/Form residuals achieve monotonic Risk-Coverage (`0.92 → 0.97`, `fail_AUROC = 0.75`) and **100% automatic abstention (`AUROC = 1.00`)** on 25% occluded/noisy observations and physically infeasible goals.
> - **Honest Falsification Audit**: Published shuffled-`do` ablation (`guarded: 0.667 → 0.383`), held-out seeds 3–5 (`0.494–0.506`), FSQ codebook perplexity/equivalence metrics, and a one-command [`scripts/aggregate_results.py`](scripts/aggregate_results.py) aggregator.

</details>

![WXY-JEPA v1.5.3 Tri-Source Results](docs/assets/tri_source_results.png)

WXY-JEPA is a **minimal, CPU-runnable research prototype** of a JEPA-style world
model organized around a three-source ontology. It is small enough to train on a
laptop in ~100 seconds and structured enough to ask sharp questions:

> Does the quotient code **conserve** what matters? Does the learned meaning
> metric **rank** actions correctly? Does one-step ranking **transfer** to
> closed-loop control?

The answer is often "not automatically" — and the prototype is built to make
those failures measurable. It is **not** a benchmark leaderboard entry, and it
does not use pixel reconstruction as a training objective.

## Why this project?

Generative world models try to reconstruct every pixel and end up fitting noise.
JEPA-style models drop the decoder, but dropping the decoder alone is not
intelligence. WXY-JEPA makes the three ingredients explicit and testable:

| Source | Role | In this repo |
|---|---|---|
| **物 Matter** | raw, noisy, momentary observation | `Encoder`, `Decoder` (verifier only), `Predictor` |
| **象 Form** | quotient invariants: what survives surface variation | `FSQ` 16×16 codebook, `SymbolicDynamics` Σ, `Lift`, `IDM` |
| **义 Meaning** | goal-conditioned valuation and dynamics | `MeaningSpace` metric `d_g`, INTACT intent head `G_η`, SADL regularizer, three-source MPC |

The core evaluation is a triple — **compatibility K · ranking ρ · closed-loop
success** — because each one alone can be gamed (see below).

## Highlights

- **Runs on CPU, no GPU needed.** Full 400-episode run: ~100 s on 4 vCPU.
- **Three-layer model, not a black box.** 64-d latent state, FSQ 16×16 quotient
  codebook, 8-atom goal-conditioned meaning metric, symbolic dynamics over 33
  `do` symbols.
- **Built-in falsification.** κ1–κ4 compatibility metrics, Spearman ranking
  against a physical oracle, guarded/CEM/greedy closed-loop planning.
- **Honest negative results.** Ranking advantage did **not** translate to
  control advantage; whitening can fake κ4; Roll-JEPA action heads underperform
  guarded one-step planning. All documented in [`docs/experiments.md`](docs/experiments.md).
- **Extensible modules.** INTACT-style intent head, SADL supply-demand
  regularizer and Roll-JEPA rollout predictors are separate modules, off by
  default and compatible with older checkpoints.
- **Bilingual docs + reproducible JSONs.** Every number in the tables maps to a
  seed-level file under [`results/`](results/).

## Architecture

![WXY-JEPA architecture](docs/assets/architecture.svg)

The full tensor contract lives in [`SPEC.md`](SPEC.md); a readable tour is in
[`docs/architecture.md`](docs/architecture.md).

```
Matter  o_t ──► Encoder E ──► s_t ∈ R^64 ──► Predictor P(s_t, a_t) ──► ŝ_{t+1}
                                │                                           ▲
                                ├─► FSQ (16×16) ─► z_t ─► Σ(z_t, do) ─► ẑ ─► Lift L
                                │
Form                            └─► aux: IDM, EdgeHead
Meaning d_g(s, ŝ; g)  +  INTACT G_η(do | z, g)  +  SADL  +  Roll-JEPA  ──►  planning
```

## Results at a glance

### External Robotics Benchmarks (Official Gymnasium / MuJoCo, CPU inference)

Full protocols, 4-way Leave-One-Out ablations, and seed-level JSONs: [`docs/experiments.md`](docs/experiments.md) §14–15 & [`results/`](results/).

| Benchmark (Online Eval: 50 eps/seed) | Backbone / Deploy Params | Policy | Primary Metric ↑ | Success Rate ↑ | CPU P50 (ms / Hz) | Script |
|---|---|---|---:|---:|---:|---|
| **`gym_pusht/PushT-v0`** (206 demos, 3-seed, `8/4`) | `resnet_spatial` (`8.14M`, scratch) | `flow_direct` (1D U-Net + Heun-5) | **`0.967 ± 0.003`** R | `90.0% ± 2.0%` (`≥0.95`) | `6.89 ms` (`145 Hz`) | [`bench_gym_pusht_v4.py`](scripts/bench_gym_pusht_v4.py) |
| **`gym_pusht/PushT-v0`** (206 demos, 3-seed, `8/4`) | `resnet_spatial` (`8.14M`, scratch) | **`wxy_flow_guarded`** (k-NN + 3-ens) | `0.957 ± 0.039` R | **`91.3% ± 7.0%`** (`98%/84%/92%`) | `11.70 ms` (`86 Hz`) | [`bench_gym_pusht_v4.py`](scripts/bench_gym_pusht_v4.py) |
| **`gym_pusht/PushT-v0`** (206 demos, 3-seed, `8/4`) | `resnet_spatial` (`8.14M`, scratch) | `wxy_gmm_guarded` (3-ens WXY) | `0.938 ± 0.021` R | `86.7% ± 3.1%` (3/3 ≥ direct) | `3.74 ms` (`267 Hz`) | [`bench_gym_pusht_v4.py`](scripts/bench_gym_pusht_v4.py) |
| **`gym_aloha/AlohaTransferCube-v0`** (50 demos, 3-seed, `88×120`) | `resnet_spatial` (`11.79M`, scratch) | `wxy_flow_e24` / `flow_e24` | `2.85` MaxR (`88.0%` Lift) | `50.7% ± 12.1%` (`r≥4`) | `8.7–20.8 ms` (`48–115 Hz`) | [`bench_gym_aloha_v4.py`](scripts/bench_gym_aloha_v4.py) |
| **`gym_aloha/AlohaTransferCube-v0`** (50 demos, seed 0, `160×216`) | `resnet_spatial` (`13.3M`, scratch) | `flow_e24` / `wxy_flow_e24` | `1.94–2.00` MaxR (`64%` Lift) | `30.0%` / `32.0%` (overfit boundary) | `14.2–33.7 ms` (`30–71 Hz`) | [`bench_gym_aloha_v5.py`](scripts/bench_gym_aloha_v5.py) |
| **`gym_aloha/AlohaTransferCube-v0`** (50 demos, **3-seed**, `160×216`) | **`resnet18_spatial`** (**`18.80M`** deploy, ImageNet) | **`flow_e24`** (`exec=24`, Heun-5) | **`3.10 ± 0.07`** MaxR (`86.0%` Lift) | **`62.0% ± 4.0%`** (`66%/62%/58%`) | **`14.88 ms` (`68 Hz`)** | [`bench_gym_aloha_v6_pretrained.py`](scripts/bench_gym_aloha_v6_pretrained.py) |
| **`gym_aloha/AlohaTransferCube-v0`** (50 demos, **3-seed**, `160×216`) | **`resnet18_spatial`** (**`18.80M`** deploy, ImageNet) | **`wxy_gmm_te`** (`p≥0.25` + TE) | `2.83 ± 0.02` MaxR (**`90.7%` Lift**) | `47.3% ± 1.2%` (3/3 ≥ `gmm_te`) | **`7.28 ms` (`138 Hz`)** | [`bench_gym_aloha_v6_pretrained.py`](scripts/bench_gym_aloha_v6_pretrained.py) |
| **`gym_aloha/AlohaTransferCube-v0`** (v8 Online Adapt, `new_lighting`) | `resnet18_spatial` (`18.80M`, frozen enc) | **`wxy_guard` + Online-R1** (`0` labels) | `3.27` MaxR (`93.3%` Lift, `-38%` MSE) | **`66.7%`** (`+20%` vs R0 `46.7%`) | `31 Hz` (`13 s` MPS/rd) | [`bench_gym_aloha_v8_online_adapt.py`](scripts/bench_gym_aloha_v8_online_adapt.py) |
| **`gym_aloha/AlohaTransferCube-v0`** (v9.1 Unified Cross-Domain) | **`dinov2_s_spatial`** (**`28.59M`** deploy, frozen DINOv2) | **`wxy_flow_e24` / `flow_e24`** (`L_inv`) | Holdout **`76.7%`** / NewObj **`63.3%`** | NoisyLight **`70.0%`** / **`66.7%`** (R1) | **`18.8–32 ms` (`31–54 Hz`)** | [`bench_gym_aloha_v9_dinov2.py`](scripts/bench_gym_aloha_v9_dinov2.py) |

### Built-in 32×32 Pushing Domain (CPU, 3-seed mean ± SD)

All numbers are 3-seed mean ± SD on the 32×32 2D pushing domain (CPU), unless
noted. Raw files: [`results/`](results/); protocol: [`docs/experiments.md`](docs/experiments.md).

### Main ablation

| Configuration | Compatibility K ↑ | Ranking ρ_wxy ↑ | Greedy wxy | Closed-loop CEM | Guarded (k=8, H=1) |
|---|---:|---:|---:|---:|---:|
| Base (v1.2) | 0.8385 ± 0.0042 | 0.6336 ± 0.0027 | 0.4611 ± 0.1058 | 0.2833 ± 0.0441 | — |
| **Goal + SADL (recommended)** | 0.8432 ± 0.0120 | 0.569 ± 0.043 | 0.4944 ± 0.0347 | 0.278 ± 0.063 | **0.6667 ± 0.0882** |
| Goal + SADL + Roll | **0.8552 ± 0.0127** | 0.571 ± 0.033 | 0.333 ± 0.044 | 0.189 ± 0.026 | 0.6111 ± 0.1072 |
| Roll-only | 0.8453 ± 0.0074 | 0.596 ± 0.063 | 0.283 ± 0.100 | 0.189 ± 0.125 | — |

**Read this like a researcher:**

1. **One-step ranking ≠ control.** The learned metric beats latent Euclidean at
   ranking (ρ 0.637 vs 0.355), yet greedy closed-loop is 0.517 vs 0.483
   (within 1 SE) because the error is *coherently biased* (−20.9° mean) and
   accumulates under replanning.
2. **Guarded planning is the strong operating point.** 0.667 ± 0.088 with
   INTACT goal intent + SADL, versus 0.283 ± 0.044 for CEM. The candidate-pool
   sweep peaks at k = 8 (2/4/8/16/33 → 0.250/0.478/0.667/0.550/0.494).
3. **κ4 is a one-step contract.** Any ≥ 2-step lookahead hurts closed-loop
   (H=2 → 0.350, H=3 → 0.195; H=8 CEM → 0.00). Always report κ4 together with ρ.
4. **Quotients do not conserve by themselves.** `--sparse 0.5` induces meaning
   collapse: spectral entropy 0.47 → 0.15, top-1 hit 0.927 → 0.807.
5. **Gauge matters.** Training with rollout gradients rotates the encoder
   (CKA 0.875, rotation R² 0.698 vs identity R² −0.468); `--roll_sg` restores
   `ρ_euclid` from −0.391 to +0.431 but does not rescue planning.

### v1.6 / v1.6.1: multi-step meaning, continuous action head, gauge-invariant Form

3-seed mean ± SD. Full protocol and negative results: [`docs/experiments.md`](docs/experiments.md) §10–11.

**96×96 PushT, zero state labels and zero intent head (`--no_priv_state --causal_self`):**

| Configuration | K ↑ | κ2 ↓ | ρ_wxy ↑ | greedy_wxy ↑ | guarded_sigma ↑ | guarded_sigma_roll (H=4) ↑ | roll_wxy_h4 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1.5.3 `pusht_pure_tri_causal` (no rollout) | 0.759 ± 0.069 | — | 0.506 ± 0.086 | 0.544 ± 0.116 | 0.606 ± 0.091 | — | — |
| + `--roll_w 1.0 --roll_sg --multistep_dg 0.3` | 0.699 ± 0.099 | 0.487 ± 0.273 | 0.355 ± 0.070 | 0.261 ± 0.083 | 0.311 ± 0.106 | 0.200 ± 0.152 | 0.072 ± 0.056 |
| + `--s4_stable` | 0.737 ± 0.058 | 0.180 ± 0.052 | 0.502 ± 0.149 | 0.367 ± 0.198 | 0.422 ± 0.224 | 0.394 ± 0.152 | 0.361 ± 0.102 |
| **+ `--s4_stable --metric gauge`** | **0.770 ± 0.035** | **0.111 ± 0.017** | 0.485 ± 0.124 | 0.461 ± 0.204 | 0.461 ± 0.217 | **0.483 ± 0.157** | 0.356 ± 0.067 |

**96×96 PushT, privileged reference with multi-step rollout and continuous head (`v16_pusht_ms_cont`):**
`guarded_sigma_roll (H=4) = 0.822 ± 0.193` (beats 1-step `guarded_sigma = 0.772` and `greedy_wxy = 0.778` on 3/3 seeds),
`roll_wxy_h4 = 0.700 ± 0.116` (vs `roll_euclid_h4 = 0.028`), `cont_guarded_roll = 0.772 ± 0.086`.

**32×32 `push`:**

| Configuration | K ↑ | ρ_euclid_gauge ↑ | guarded ↑ | guarded_form_gauge ↑ |
|---|---:|---:|---:|---:|
| v1.5.0 hard whitening (`--metric white`) | 0.847 | ρ_wxy 0.037 | 0.100 | — |
| `--metric gauge --s4_stable` | 0.848 ± 0.004 | 0.588 ± 0.038 | 0.461 ± 0.016 | 0.383 ± 0.049 |

- **Continuous head:** on 32×32 `push`, `cont_guarded_roll = 0.400 ± 0.062` vs discrete `guarded_roll = 0.128 ± 0.028` on the same `m.roll`.
- **Gauge invariance:** the Tikhonov-damped gauge distance is invariant under `Sim(d)` to numerical precision (`gauge_invariance_err ≈ 2×10⁻⁶`) and cures the hard-whitening collapse without amplifying noise directions.
- **Honest boundary:** zero-privilege multi-step planning is still unstable across seeds (`guarded_sigma_roll` SD ≈ 0.16), and the unanchored encoder can still fold (`ρ_euclid < 0` on seeds 0 and 2).

### Diagnostic baselines (negative results, do not deploy)

| Run | K | ρ_wxy | Guarded |
|---|---:|---:|---:|
| Goal + SADL + `--metric white` | 0.8473 | 0.037 | 0.100 |
| Goal + SADL + Roll + `--metric white` | 0.8615 | −0.122 | 0.050 |
| Local-only `--intent_local_detach` | 0.8345 | wxy ranking 0.283 | greedy 0.300 |

A whitened model can beat the base on absolute κ4 (0.091 vs 0.074) while rank
correlation collapses — **distribution alignment can fake κ4**.

## Quickstart

```bash
git clone <your-fork-url> wxy-jepa && cd wxy-jepa
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[plot]"

# smoke run (~25 s)
python -m wxyjepa.train --episodes 60 --s1 200 --s2 150 --s3 100 --s4 40 \
  --out results/smoke.json

# full run (~100 s on 4 CPU cores)
python -m wxyjepa.train --episodes 400 --s1 1200 --s2 1000 --s3 500 --s4 150 \
  --out results/run_main.json

# recommended operating point (INTACT goal intent + SADL, guarded deployment)
python -m wxyjepa.train --episodes 400 --s1 1200 --s2 1000 --s3 500 --s4 150 \
  --intent_goal 0.05 --sadl 0.01 --seed 0 --out results/run_goal_sadl.json
```

Run the tests:

```bash
python scripts/test_roll.py
python scripts/test_intact_sadl.py   # add --official /path/to/SADL for reference comparison
pytest -q tests
```

> **Threading tip:** when running jobs in parallel, set
> `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WXY_THREADS=2` and run at most two jobs
> on 4 vCPU. Oversubscription is dramatically slower on small MLPs.

### Common CLI flags

| Flag | Default | Description |
|---|---|---|
| `--env {push,pusht}` | `push` | 32×32 pushing or 96×96 PushT |
| `--episodes / --s1 / --s2 / --s3 / --s4` | 300 / 400 / 300 / 300 / 150 | data collection and curriculum lengths |
| `--clip {0,1}` | `1` | anti-collapse eigenvalue clipping |
| `--sparse` | `0.0` | sparsity pressure on meaning atoms (induces collapse) |
| `--intent_local` / `--intent_goal` | `0.0` | INTACT intent losses (local branch is a negative result) |
| `--sadl` | `0.0` | SADL supply-demand regularizer weight |
| `--roll_w` / `--roll_policy_w` | `0.0` | Roll-JEPA rollout predictor / action policy weights |
| `--roll_sg` | off | stop-gradient from rollout loss into encoder (diagnostic) |
| `--metric {learned,white}` | `learned` | meaning metric space (`white` is a diagnostic baseline) |
| `--intent_local_detach` | off | detach local-branch target (half-positive diagnostic) |
| `--seed` / `--device {cpu,mps}` / `--out` | 0 / cpu / results/run.json | run control |

## Reproducing the paper numbers

See [`docs/reproduction.md`](docs/reproduction.md) for every command, expected
seed variance, diagnostic scripts (`diag_rotation.py`, `eval_modes.py`) and
plotting scripts.

## Repository structure

```
wxy-jepa/
├── wxyjepa/               # core package (env, model, train, intent, sadl, roll)
├── scripts/               # diagnostics, sweeps, unit tests, mode evaluation
├── results/               # seed-level JSON metrics and figures (no *.pt)
├── tests/                 # smoke tests
├── docs/
│   ├── architecture.md    # layer-by-layer tour + tensor flow
│   ├── theory.md          # tri-source JEPA theory v2.0 (four propositions)
│   ├── experiments.md     # all results, including negative results
│   ├── reproduction.md    # commands, seeds, timings, troubleshooting
│   ├── usage_scenarios.md # when to use / not use WXY-JEPA
│   ├── roadmap.md
│   ├── assets/architecture.svg
│   └── zh/theory_zh.md    # Chinese theory summary
├── SPEC.md                # module interfaces / tensor contracts / boundaries
├── README.md / README_zh.md
├── CITATION.cff / CHANGELOG.md / CONTRIBUTING.md
└── LICENSE (MIT)
```

## Documentation

| Document | What you will find |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Matter/Form/Meaning modules, information flow, evaluation triple |
| [docs/theory.md](docs/theory.md) | Tri-source JEPA theory v2.0: four falsifiable propositions, Knot3 mapping |
| [docs/experiments.md](docs/experiments.md) | Baseline, INTACT+SADL, Roll-JEPA, whitening, detach results |
| [docs/reproduction.md](docs/reproduction.md) | Exact commands, seeds, diagnostics, plotting, CPU threading |
| [docs/usage_scenarios.md](docs/usage_scenarios.md) | A/B/C scenarios, entry conditions, decision checklist, 90-day plan (中文) |
| [docs/roadmap.md](docs/roadmap.md) | v1.6 and v2.x plans, non-goals |
| [SPEC.md](SPEC.md) | Module interfaces, tensor contracts, acceptance criteria, boundaries |
| [CHANGELOG.md](CHANGELOG.md) | Version history v1.2 → v1.5 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Dev setup, PR checklist, good first contributions |

## Design boundaries

WXY-JEPA is a structure-verification sandbox, not a general-purpose world model:

- Small CNN instead of ViT; 32×32 (and 96×96 PushT) synthetic observations.
- Graph relation degenerates to one contact edge.
- 33-symbol discrete action alphabet (≈11° quantization error).
- Meaning atoms are learned directions, not preset semantics.
- Sticky contact physics and a single domain family.
- Roll-JEPA action heads, whitened metric and local intent branch are
  **diagnostic** features with documented negative results.

See [`SPEC.md`](SPEC.md) §5 and [`docs/usage_scenarios.md`](docs/usage_scenarios.md)
for when *not* to use it.

## Roadmap

PushT 3-seed validation, multi-step meaning metric without representation
rotation, continuous action head, gauge-invariant Form distance, unified result
aggregator, larger encoder backend. Full list in [`docs/roadmap.md`](docs/roadmap.md).

## Citation

If you use WXY-JEPA in your research, please cite it using
[`CITATION.cff`](CITATION.cff):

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

## Acknowledgements

WXY-JEPA stands on ideas from the JEPA line of work (LeCun; I-JEPA, V-JEPA,
LeWM), INTACT-style intent inference, SADL supply-demand representation
learning, Roll-JEPA rollout prediction, and finite scalar quantization (FSQ).
It is part of the tri-source (Knot3) research programme. All errors and
negative results are ours.

## License

[MIT](LICENSE) © 2026 WXY-JEPA Contributors. See [CONTRIBUTING.md](CONTRIBUTING.md)
to get involved.