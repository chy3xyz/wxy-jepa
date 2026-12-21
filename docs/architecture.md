# Architecture

> A one-page visual map lives at [`assets/architecture.svg`](assets/architecture.svg).
> The formal tensor contract and acceptance criteria live in [`../SPEC.md`](../SPEC.md).

WXY-JEPA is a deliberately small, CPU-runnable instantiation of a JEPA-style
world model organized by a three-source ontology:

| Source | Chinese | What it is | Where it lives in the code |
|---|---|---|---|
| **Matter** | 物 | Raw, noisy, momentary observation | `Encoder`, `Decoder`, `Predictor` |
| **Form** | 象 | Quotient invariants: what survives when superficial differences are divided out | `FSQ`, `SymbolicDynamics`, `Lift`, `IDM`, `EdgeHead` |
| **Meaning** | 义 | Learned, goal-conditioned valuation that turns structure into dynamics and decisions | `MeaningSpace`, `intent.py`, `sadl.py`, `roll.py`, three-source MPC |

The core claim under test is not "predict pixels better" but:

> A useful world model should keep **what is invariant** (Form) and learn
> **what it is for** (Meaning), rather than reconstructing every pixel of the
> past (Matter).

## 1. Information flow

```
o_t (32×32, 2 channels)
  │
  ├─ Encoder E ──────────────► s_t ∈ R^64  ──────────────┐
  │                              │                        │
  │                              ├─ FSQ (16×16) ─► z_t   │
  │                              │        │               │
  │                              │        ├─ Σ(z_t, do) ─► ẑ_{t+1} ─► Lift L ─► ŝ_{t+1}
  │                              │        └─ IDM, EdgeHead (auxiliary)
  │                              │
  │                              └─ Predictor P(s_t, a_t) ─► ŝ_{t+1}  (residual: s + 0.5·g(s, 20a))
  │
  ├─ EMA target encoder Ē ───► s̄_{t+1}  (stop-gradient prediction target)
  │
  └─ MeaningSpace d_g(s, s̄_{t+1}; g) ─► planning cost / ranking score
       ├─ 8 meaning atoms α (goal-conditioned simplex weights over orthogonal directions W)
       ├─ λ_k = α_k² β_k, eigenvalues clipped (anti-collapse guard)
       └─ INTACT intent head G_η(do | z, g) + SADL supply-demand regularizer + Roll-JEPA rollout
```

### Matter (物): observation, encoder, decoder

- **Observation** `o_t`: 2 channels (agent + block), 32×32. PushT uses 96×96.
- **Encoder** `E`: small CNN → 64-d latent state `s_t`.
- **Target encoder** `Ē`: EMA copy (`m = 0.995`), provides stop-gradient `s̄_{t+1}`.
- **Predictor** `P`: residual MLP `ŝ_{t+1} = s_t + 0.5 · g(s_t, 20·a_t)`.
- **Decoder** `Dec`: used **only as a verifier** for κ1 / κ1′. Pixel
  reconstruction is never the training objective.

This is the engineering meaning of "执物求全" (grasping at Matter): generative
models optimize full reconstruction and thereby fit noise and incidental state.
WXY-JEPA keeps the decoder as a probe, not as a learning signal.

### Form (象): quotient by FSQ and symbolic dynamics

- **FSQ** (`FSQ`): finite scalar quantization of `s_t` into `16 × 16` levels
  (`z_t ∈ [−1, 1]^{16}`). It implements a quotient: many latent observations map
  to the same discrete equivalence class.
- **Symbolic dynamics** `Σ`: transition `(z_t, do) → ẑ_{t+1}` over the
  discrete alphabet, with `intervene()` for `do`-style interventions.
- **Lift** `L`: maps discrete `z` back to continuous state space so the meaning
  metric can be evaluated.
- **IDM** `IDM`: inverse dynamics `(z_t, z_{t+1}) → do` to prevent slow-feature
  collapse.
- **EdgeHead**: relation head (in this toy domain the graph degenerates to a
  single contact edge).

Important nuance from the theory audit: **taking a quotient does not
automatically conserve invariance.** Entropy, rank, amplitude and
discriminability must be measured (spectral entropy, ‖Z‖, ranking ρ). See
[`theory.md`](theory.md) and [`experiments.md`](experiments.md).

### Meaning (义): metric, intent, regularizers, planning

- **MeaningSpace** `d_g`: 8 learned meaning atoms (directions in latent space)
  with goal-conditioned weights `α(s, g) ∈ Δ^7`. The metric is
  `d_g²(Δ) = Σ_k λ_k (w_kᵀ Δ)²`, with `λ_k = α_k² β_k`, clipped to avoid
  collapse. The `metric="white"` option whitens before the Euclidean baseline
  (a diagnostic baseline; see negative results).
- **INTACT-style intent head** (`G_η`, in `wxyjepa/intent.py`): 33-way
  classifier over `do` symbols from `(z, g)`; enabled by `--intent_local` or
  `--intent_goal` (default off).
- **SADL regularizer** (`wxyjepa/sadl.py`): supply-demand regularization that
  balances how intent representations are used; enabled by `--sadl` (default off).
- **Roll-JEPA borrowings** (`wxyjepa/roll.py`): `RolloutPredictor` (time-factorized
  multi-step prediction) and `RollActionPolicy`, enabled by `--roll_w`,
  `--roll_policy_w`. Rollout gradients can rotate the encoder; `--roll_sg`
  stop-gradients them (diagnostic flag).

## 2. Training curriculum

`python -m wxyjepa.train` runs a four-stage curriculum followed by evaluation:

| Stage | What is trained | CLI |
|---|---|---|
| S0 Collect | 400 episodes of 2D pushing (16k transitions) | `--episodes` |
| S1 Matter | encoder, predictor, decoder, readout | `--s1` |
| S2 Form | FSQ, symbolic dynamics, Lift, IDM, EdgeHead | `--s2` |
| S3 Meaning | MeaningSpace atoms, metric, sufficiency probe | `--s3` |
| S4 Joint | all modules jointly + optional INTACT / SADL / Roll terms | `--s4` |

## 3. Evaluation in one glance

- **Compatibility `K`**: weighted exponential aggregate
  `K = exp(-(0.2·κ1 + 0.2·κ2 + 0.3·κ3 + 0.3·κ4))` over the four clamped κ terms
  (κ1 Matter–Form round-trip, κ2 Meaning readout preservation, κ3
  abstraction–dynamics exchange, κ4 prediction–cost consistency). `κ1′`
  (pure Matter reconstruction) is reported alongside as a diagnostic baseline
  and is **not** included in `K`.
- **One-step ranking**: Spearman ρ and top-1 regret over 33 candidate actions,
  for `wxy` (learned metric), `euclid` (latent L2), `euclid_white` (whitened L2),
  and `oracle` (true physical cost).
- **Closed-loop planning**: greedy / guarded(`k`, `H`) / CEM planning success
  rate over 300 (greedy) or 60 (CEM) episodes.

Metrics are reported together on purpose: κ4 absolute error can look better
under distribution alignment while rank correlation collapses. Always read
**κ4 + Spearman ρ + closed-loop success** as a triple.

## 4. Repository map

```
wxyjepa/
  env.py       2D pushing domain, rendering, data collection, sticky contact physics
  env_t.py     PushT (96×96) domain variant
  domain.py    domain registry / adapter helpers
  model.py     L0 (encoder/predictor/decoder/readout), L1 (FSQ/Σ/Lift/IDM/Edge),
               L2 (meaning atoms / metric)
  train.py     S1–S4 curriculum, κ metrics, ranking eval, three-source MPC, CLI
  intent.py    INTACT-style intent head G_η
  sadl.py      SADL supply-demand regularizer
  roll.py      Roll-JEPA-style rollout predictor / action policy / helpers
scripts/       diagnostics, sweeps, unit tests, mode evaluation
results/       seed-level JSON runs and figures (checkpoints excluded)
tests/         smoke tests
docs/          architecture, theory, experiments, reproduction, scenarios, roadmap
SPEC.md        module interfaces / tensor contracts / acceptance criteria / limits
```

## 5. Design boundaries

The prototype is built to verify structure on a laptop CPU, not to benchmark
against large-scale world models. Known simplifications: small CNN instead of
ViT, a graph that degenerates to one edge, a 33-symbol action alphabet
(16 directions × 2 magnitudes + stay, ≈11° quantization error), learned rather
than semantically preset meaning atoms, sticky contact physics, and a single
2D pushing domain family. See `SPEC.md` §5.