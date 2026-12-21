# Theory: JEPA through the Tri-Source Lens (v2.0)

> This is the English, code-oriented summary of
> *《基于三源合恰世界观的 JEPA 模型深度解构与理论完善》v2.0*.
> The original Chinese manuscript was revised after the v1.5 code audit:
> it keeps the constructive part of the framework and turns the risky parts
> into falsifiable propositions. A Chinese summary is in [`zh/theory_zh.md`](zh/theory_zh.md).

## 1. Three sources

| Source | Name | Definition | JEPA counterpart |
|---|---|---|---|
| **Matter** | 物 | Raw, momentary, redundant physical observation; no persistent individual form | observation `o_t`, encoder input, decoder probe |
| **Form** | 象 | The quotient of observations by incidental variation; relations that survive | embedding `s_t`, FSQ code `z_t`, symbolic dynamics `Σ` |
| **Meaning** | 义 | Valuation that assigns which relations matter for which goal and how they evolve | predictor `P`, metric `d_g`, intent `G_η`, planning cost |

The generative-AI critique is that reconstruction ("执物求全") fits incidental
detail. The JEPA critique from our side is equally sharp: **dropping the
decoder is not yet intelligence** — you still need a conserved Form and a
Meaning that is anchored to the world.

## 2. From constructive claims to testable propositions

The v1.x manuscript made strong claims such as "the quotient automatically
conserves invariants". Running the code falsified or narrowed several of them.
v2.0 records four propositions that now drive the code and the evaluation.

### Proposition 1 — Quotients do not conserve by themselves

A quotient map `q: s ↦ z` is many-to-one. Nothing in its definition prevents
it from collapsing all inputs to one class, or from keeping only noise.

**Consequence for code.** FSQ is not trusted; we measure spectral entropy of
the meaning metric, latent amplitude (`z_norm`, `z_std`, `z_mean_norm`), and
ranking discriminability. `--sparse 0.5` shows induced collapse: spectral
entropy 0.47 → 0.15, top-1 hit 0.927 → 0.807, regret 0.143 → 0.301. The
eigenvalue clip is a necessary guardrail, not rhetoric.

### Proposition 2 — Latent coordinates are gauge-dependent; latent Euclidean is not an invariant baseline

A learned encoder defines coordinates only up to rotation and scale. The
Euclidean distance `‖s − s′‖₂` in those coordinates is therefore not a
principled "objective" distance; it is one arbitrary gauge.

**Evidence.** Roll-only training rotates the encoder relative to goal+SADL
(CKA 0.875, Procrustes R²(rot) 0.698 vs R²(identity) −0.468). Stop-gradient
on rollout loss (`--roll_sg`) changes `ρ_euclid` from −0.391 to +0.431 without
changing the data. Whitening (`--metric white`) is itself a gauge choice: it
can improve κ4 absolute alignment while destroying rank correlation
(ρ_wxy 0.606 → 0.037). Hence: never compare metrics across gauges; report
gauge-invariant quantities and rank correlation.

### Proposition 3 — κ4 is a one-step contract, not a long-horizon guarantee

κ4 measures agreement between predicted one-step cost change and true
one-step physical cost change. It does not certify multi-step rollout
validity. Long-horizon CEM (H = 8) success collapses to 0 because model error
accumulates; guarded planning with one-step lookahead and a bounded candidate
set is the strong operating point.

**Code contract.** `κ4` is always reported together with Spearman ρ and
closed-loop success; a lower κ4 alone is not evidence of a better world model.

### Proposition 4 — Planning quality is bounded by the product of candidate-pool size and discriminability

Let a planner score candidates `a ∈ C` with a learned cost and pick the
argmin. Success depends on two factors that trade off:

- **pool size** `|C|`: more candidates cover more of the action space;
- **discriminability** `D`: the metric must rank the right action above
  wrong ones despite estimation error.

Adding candidates increases coverage but also increases the chance of picking
a false positive. This predicts a non-monotone optimum in `|C|`, which is
exactly what the guarded decomposition shows:
`k = 2/4/8/16/33 → 0.250 / 0.478 / 0.667 / 0.550 / 0.494` (k = 33 is greedy).

This is the "合恰闭环" (compatibility loop) in operational form: Form supplies
structure, Meaning supplies ranking, planning selects, and the world closes
the loop.

## 3. What JEPA adds over neighboring paradigms

| Paradigm | Path | Failure mode |
|---|---|---|
| Generative (AE/VAE/diffusion) | Matter → compressed Matter → Matter | Fits incidental detail, poor global structure |
| Discriminative | Matter → Form → label | Static recognition, no dynamics or future |
| **WXY-JEPA** | Matter → **quotient Form** → **predictive Meaning** | Still limited by quotient collapse and gauge, which we now measure |

The tri-source slogan used in the project: **物丰** (Matter is abundant and
accepted), **象大** (Form is the quotient invariant), **义自在** (Meaning is
self-standing predictive structure).

## 4. Interfaces to Knot3

Knot3 is the digital-life protocol in which this work sits. The mapping we
use for agent design is:

| Knot3 agent layer | WXY-JEPA module |
|---|---|
| Perception (物) | observation intake, `Encoder` |
| Cognition (象) | FSQ quotient + symbolic relations (`Σ`, `Lift`) |
| Decision / rollout (义) | `Predictor`, `d_g`, intent `G_η`, planning |

This mapping is a design hypothesis, not a validated architecture; the
prototype exists to make its failure modes observable.

## 5. Open theoretical questions

1. Is there a gauge-invariant Form distance that is both cheap and predictive
   of planning success? (Whitening failed as an answer; a learned metric with
   cross-seed stability may be next.)
2. Can multi-step meaning metrics be learned without rotating the encoder
   representation? (`--roll_sg` isolates the problem but does not solve
   planning.)
3. What is the minimal action alphabet so that quantization error does not
   dominate planning? (33 symbols ≈ 11° error is already a confound.)
4. Does the guarded-pool optimum generalize beyond the 2D pushing toy domain?