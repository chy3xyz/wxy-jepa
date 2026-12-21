# Experiments & Findings

All numbers below were produced on CPU (4 vCPU, PyTorch 2.15.0+cpu) unless
noted. "3 seeds" means mean ± SD over seeds 0/1/2. Raw per-seed JSON files live
in [`../results/`](../results); exact commands are in
[`reproduction.md`](reproduction.md).

> **Reading rule.** Always read three numbers together: compatibility `K`,
> one-step ranking Spearman ρ, and closed-loop planning success. A lower κ4 or
> a higher K alone is not evidence of a better world model.

## 1. Baseline prototype (v1.2, seed 0, 400 episodes)

| Metric | Value | Meaning |
|---|---|---|
| κ1 Matter–Form round-trip | 0.500 | encode → FSQ code → decode, can it return to the image? |
| κ1′ Matter reconstruction | 0.462 | pure L0 autoencoder, no codebook |
| κ2 Meaning readout preservation | 0.093 | how much abstraction erodes the meaning subspace |
| κ3 abstraction–dynamics exchange | 0.107 | functoriality gap |
| κ4 prediction–cost consistency | 0.067 | deviation between learned metric and true one-step cost |
| **K compatibility** | **0.843** | geometric mean of the four κ terms |
| Ranking ρ (wxy / euclid / oracle) | 0.637 / 0.355 / 0.662 | Spearman over 33 candidate actions |
| Top-1 regret (wxy / euclid / oracle) | 0.132 / 0.358 / 0.063 | |
| Closed-loop greedy 300 eps (wxy / euclid / oracle) | 0.517 / 0.483 / 0.703 | SE ≈ 0.029 |
| Closed-loop CEM H=3 (wxy / euclid / euclid H=8 / oracle) | 0.22 / 0.38 / 0.00 / 0.63 | 60 eps |

**Four conclusions (two negative):**

1. The meaning metric clearly beats latent Euclidean on **one-step ranking**
   (ρ 0.637 vs 0.355; top-1 hit 0.953 vs 0.720), approaching the physical
   oracle (0.662 / 0.980).
2. The ranking advantage **does not translate to closed-loop control**:
   greedy 0.517 vs 0.483 (difference 0.034 < 1 SE ≈ 0.041). CEM at H=3 is
   worse, and long-horizon CEM (H=8) collapses to 0 due to compounding error.
3. **Error structure matters more than error magnitude.** Signed angular error:
   wxy mean −20.9°, std 42° (|mean|/std = 0.50, coherent bias); euclid mean
   −12.5°, std 66° (0.19, dispersed). Coherent bias accumulates in receding-
   horizon replanning; dispersed noise averages out.
4. **Meaning collapse is inducible and harmful.** `--sparse 0.5` drops
   spectral entropy 0.47 → 0.15, top-1 hit 0.927 → 0.807, regret
   0.143 → 0.301. Constraining effective rank is a necessary guardrail.

Three earlier claims were retracted after larger evaluation (see CHANGELOG /
README): the 48-episode greedy "win", "quantization resolution is the main
cause of Form failure", and "Form prior as CEM initialization helps".

## 2. Intent head + SADL (v1.3, 3 seeds)

Configuration: `--intent_goal 0.05 --sadl 0.01`, guarded planning `k=8, H=1`.

| Run | K | ρ_wxy | wxy CEM | greedy_wxy | guarded (k=8, H=1) |
|---|---|---|---|---|---|
| base (v1.2) | 0.8385 ± 0.0042 | 0.6336 ± 0.0027 | 0.2833 ± 0.0441 | 0.4611 ± 0.1058 | — |
| goal + SADL | 0.8432 ± 0.0120 | — | — | 0.4944 ± 0.0347 | **0.6667 ± 0.0882** |
| goal + SADL + Roll | 0.8552 ± 0.0127 | — | — | — | 0.6111 ± 0.1072 |

Guarded per-seed: 0.73 / 0.70 / 0.57. The `intent_local` branch was a
negative result and is not recommended.

Guarded decomposition (single run unless noted):

| Sweep | Values → success |
|---|---|
| candidate count k | 2 → 0.250, 4 → 0.478, **8 → 0.667**, 16 → 0.550, 33 (greedy) → 0.494 |
| horizon h | 2 → 0.350, 3 → 0.195 |
| blocked / variants | guardedb1 0.594, guardedb2 0.511, guardedb3 0.489 |
| guarded + roll | 0.306 |

## 3. Roll-JEPA borrowings (v1.4 / v1.4.1, 3 seeds)

| Run | K | key metric | planning |
|---|---|---|---|
| roll-only | 0.8453 ± 0.0074 | `feat_rel_err` 0.1387 ± 0.0066 (persistence 0.3941 ± 0.0476) | roll policy/exec 0.10–0.20; roll CEM 0.13–0.29 |
| roll-only | | `policy_first_do_acc` 0.3997 ± 0.0148 | |
| goal + SADL + Roll | 0.8552 ± 0.0127 | highest K | guarded 0.6111 ± 0.1072 |
| roll_noreg | 0.7635 ± 0.0240 | amplitude collapse (−88%) despite spectral entropy 0.914 | wxy CEM 0.5389 ± 0.0536 |
| goal + SADL + Roll + `--roll_sg` | 0.8536 ± 0.0162 | `ρ_euclid` +0.5694 | guarded 0.4389 ± 0.2097 |

The time-factorized predictor is genuinely good at latent prediction
(`feat_rel_err` 0.139 vs persistence 0.394), but the rollout action head is
**not** a deployment recommendation.

### Representation rotation diagnosis

Procrustes between goal+SADL and roll-only encoders: CKA = 0.875,
R²(rotation) = 0.698, R²(identity) = −0.468. Mean latent norm: goal+SADL
10.08, roll-only 6.75, roll_noreg 1.21, base 9.45.

Stop-gradient (`--roll_sg`) restores `ρ_euclid` from −0.391 to +0.431,
demonstrating that rotation comes from gradient flow through the rollout loss;
it does not rescue guarded planning.

## 4. Theory-audit experiments (v1.5)

### 4.1 Whitened Euclidean baseline (`--metric white`)

Single-run comparison (seed 0) so that whitened and unwhitened models share the
same training budget; the 3-seed goal+SADL row in §2 is the separate headline
estimate.

| Run | K | ρ_wxy | guarded |
|---|---|---|---|
| goal + SADL (learned metric) | 0.8432 | 0.606 | 0.733 |
| goal + SADL + white | 0.8473 | **0.037** | 0.100 |
| goal + SADL + Roll (learned) | 0.8552 | — | — |
| goal + SADL + Roll + white | 0.8615 | **−0.122** | 0.050 |

Also: a white-metric model can beat the base on absolute κ4 (0.091 vs 0.074)
while ρ_wxy is 0.037. **Distribution alignment can fake κ4.** Whitening is
kept as a diagnostic baseline only.

### 4.2 Local intent branch stop-gradient (`--intent_local_detach`)

| Run | K | wxy ranking | greedy |
|---|---|---|---|
| local-only (before) | — | 0.100 | 0.133 |
| local-only + detach | 0.8345 | 0.283 | 0.300 |

Half-positive: ranking improves, but there is no planning gain over base.

## 5. Negative results worth keeping

- Latent Euclidean ranking being worse than learned metric is partly a gauge
  artifact; whitening flips the story but breaks ranking.
- Roll-JEPA action head and rollout-for-planning underperform guarded
  one-step planning in this domain.
- `--sparse` (induced meaning collapse) hurts ranking and planning.
- Form prior as CEM initialization: six sweeps all landed at 0.15–0.20.
- Single-step ranking advantage does not equal control advantage.
- Absolute κ4 differences across whitened/unwhitened spaces are not comparable.