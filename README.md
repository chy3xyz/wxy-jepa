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

> **🔥 What's New in v1.5.3 (Dec 2026)**
> - **Zero-Privilege Pure Tri-Source Breakthrough on PushT 96×96 (`--no_priv_state --causal_self`)**: With **zero ground-truth state labels** and **zero scripted-expert intent BC**, `ρ_wxy` jumps from `−0.037 → +0.506`, `κ_leak` drops from `0.599 → 0.388`, and Form-in-the-loop `guarded_sigma` jumps **3.9×** (`0.156 → 0.606`, independent seed-456 eval **`0.680`**), beating `greedy_wxy` on all 3 seeds.
> - **Fallible Meaning & Matter Resistance (`--ens 3 --eval_failure`)**: 3-member bootstrap ensemble + Matter/Form residuals achieve monotonic Risk-Coverage (`0.92 → 0.97`, `fail_AUROC = 0.75`) and **100% automatic abstention (`AUROC = 1.00`)** on 25% occluded/noisy observations and physically infeasible goals.
> - **Honest Falsification Audit**: Published shuffled-`do` ablation (`guarded: 0.667 → 0.383`), held-out seeds 3–5 (`0.494–0.506`), FSQ codebook perplexity/equivalence metrics, and a one-command [`scripts/aggregate_results.py`](scripts/aggregate_results.py) aggregator.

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