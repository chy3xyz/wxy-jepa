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
| **K compatibility** | **0.843** | weighted exponential `exp(-(0.2κ1+0.2κ2+0.3κ3+0.3κ4))` (excludes κ1′) |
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

## 5. Additional diagnostics & previously unarchived runs

All raw JSON files live in [`../results/`](../results):

- **Meaning leakage & factorization (`leak.json`, `factor.json`)**:
  - Baseline `main`: `κ_leak = 0.466` (threshold `< 0.10`, **not met**; two atoms have `p_a` share 0.858 / 0.935), `κ6 = 0.470`, `pa_energy_share = 0.585`.
  - Factorized `f1` (`--factor`): lowers `κ_leak` to `0.332` and `κ6` to `0.367` (`pa_energy_share = 0.556`), still above the `< 0.10` threshold.
- **Closed-loop coherence & contact (`kappa_coh.json`)**:
  - `main` (wxy / euclid / oracle): `κ_coh = 0.566 / 0.593 / 0.547` (threshold `< 0.30`, **not met**); `contact_ratio = 0.569 / 0.474 / 0.670` (i.e. `κ5 = 0.431`, threshold `< 0.35`, **not met**); success `0.533 / 0.458 / 0.642`.
  - `f1` (wxy / euclid / oracle): `κ_coh = 0.547 / 0.516 / 0.548`, success `0.483 / 0.500 / 0.583`.
  - `f2` (wxy / euclid / oracle): `κ_coh = 0.571 / 0.592 / 0.532`, success `0.533 / 0.450 / 0.675`.
- **Contact-cost weighting sweep (`contact_sweep.json`, negative result)**:
  - Weight `0.0 → 0.533` (contact `0.565`), `0.5 → 0.417`, `1.0 → 0.317`, `2.0 → 0.317`, `5.0 → 0.133`, `10.0 → 0.117`. Adding `ContactHead` penalty monotonically degrades both success and actual contact ratio.
- **Anisotropy bound `ρ` sweep (`rho_sweep.json`)**:
  - `ρ = 32 → 8 → 4 → 2 → 1`: spectral entropy `0.453 → 0.536 → 0.690 → 0.907 → 1.000`, ranking `ρ` `0.623 → 0.620 → 0.609 → 0.582 → 0.477`, coherent bias ratio `0.528 → 0.454 → 0.311 → 0.139 → 0.115`, greedy success peaks at `ρ = 2` (`0.396` vs `0.271` at `ρ = 32`).
- **Lateral misalignment blind spot (`blind_spot.json`)**:
  - Success by initial lateral offset bucket (wxy vs euclid): `[0, 0.02]` `0.391` vs `0.483` (n=87); `[0.02, 0.04]` `0.540` vs `0.492` (n=63); `[0.04, 0.07]` `0.404` vs `0.438` (n=89).

## 6. Negative results worth keeping

- **Contact-cost weighting (`contact_sweep.json`)**: adding `ContactHead` penalty to greedy planning monotonically degrades success from `0.533` (w=0) to `0.117` (w=10).
- Latent Euclidean ranking being worse than learned metric is partly a gauge
  artifact; whitening flips the story but breaks ranking.
- Roll-JEPA action head and rollout-for-planning underperform guarded
  one-step planning in this domain.
- `--sparse` (induced meaning collapse) hurts ranking and planning.
- Form prior as CEM initialization: six sweeps all landed at 0.15–0.20.
- Single-step ranking advantage does not equal control advantage.
- Absolute κ4 differences across whitened/unwhitened spaces are not comparable.

## 7. Audit falsification runs, Form-in-the-loop (`guarded_sigma`), and PushT 3-seed (v1.5.1)

All runs below use standard 400-episode training (`--s1 1200 --s2 1000 --s3 500 --s4 150 --intent_goal 0.05 --sadl 0.01`) trained on Apple Silicon MPS (`--device mps`) with CPU step-wise planning evaluation, and can be regenerated with `python scripts/aggregate_results.py`.

| Group | Env | Seeds | K | ρ_wxy | ρ_euc | greedy_wxy | guarded | g_sigma | g_hybrid | FSQ ppl (N=512) |
|---|---|---|---|---|---|---|---|---|---|---|
| `goal_sadl` (tuning seeds) | push | 0–2 | 0.843±0.012 | 0.569±0.043 | 0.562±0.038 | 0.494±0.035 | 0.667±0.088 | — | — | — |
| `goal_sadl` (held-out) | push | 3–5 | 0.834±0.031 | 0.542±0.033 | 0.607±0.036 | 0.378±0.048 | **0.494±0.052** | 0.389±0.057 | 0.356±0.031 | 85.4±7.5 |
| `goal_sadl_nopriv` (all 6) | push | 0–5 | 0.838±0.025 | 0.542±0.042 | 0.583±0.046 | 0.411±0.071 | 0.561±0.105 | 0.350±0.067 | 0.414±0.061 | 89.0±8.5 |
| `goal_sadl_nopriv` (held-out) | push | 3–5 | 0.832±0.033 | 0.530±0.028 | 0.608±0.035 | 0.367±0.072 | **0.506±0.083** | 0.311±0.048 | 0.356±0.016 | 89.2±7.4 |
| `goal_sadl_shuffle` (`--shuffle_intent_do`) | push | 0–2 | 0.840±0.005 | 0.615±0.020 | 0.344±0.034 | 0.467±0.121 | **0.383±0.059** | 0.428±0.134 | 0.450±0.024 | 89.8±10.2 |
| `pusht_goal_sadl` (96×96) | pusht | 0–2 | 0.863±0.015 | **0.518±0.096** | **−0.588±0.042** | 0.678±0.140 | 0.678±0.140 | **0.744±0.116** | **0.761±0.137** | **232.4±53.9** |

**Key findings from the three falsification tests:**

1. **Shuffled `do` labels (`--shuffle_intent_do`)**: `guarded` drops from `0.667` to **`0.383 ± 0.059`** (below pure `greedy_wxy` `0.467`), and `ρ_euc` reverts from `0.562` to `0.344`. This confirms that on 32×32 `push`, the `guarded` gain over `greedy_wxy` comes from scripted-expert action supervision on the intent head.
2. **Held-out seeds (3–5) & removing privileged `goal_feat` (`--no_priv_goal`)**: on held-out seeds 3–5, `guarded` drops to **`0.506 ± 0.083`** (`--no_priv_goal`) and **`0.494 ± 0.052`** (with privileged `goal_feat`), confirming the `≤ 0.55` prediction. Notably, replacing ground-truth `p_b` in `goal_feat` with `readout(s)` causes minimal drop on matched seeds (`0.561` vs `0.581` across seeds 0–5); the dominant gap is selection/seed variance between tuning seeds 0–2 and held-out seeds 3–5.
3. **Form-in-the-loop (`guarded_sigma` / `guarded_hybrid`) & PushT 96×96 transfer**:
   - On 32×32 `push`, `guarded_sigma` (`0.350–0.389`) and `guarded_hybrid` (`0.356–0.414`) underperform `guarded` (`0.494–0.561`), and FSQ perplexity is `85–90` (~276–283 unique codes / 512).
   - On 96×96 `pusht`, the pattern reverses: latent Euclidean ranking collapses (`ρ_euc = −0.588`), FSQ perplexity jumps to `232.4 ± 53.9` (341.7/512 unique codes), `guarded` merely matches `greedy_wxy` (`0.678`), while wiring `Σ` into the candidate pool **beats both on every seed** (`guarded_sigma = 0.744 ± 0.116`, `guarded_hybrid = 0.761 ± 0.137`).

## 8. Full privilege removal (`--no_priv_state`), Matter resistance & fallible Meaning (`failure_eval`, v1.5.2)

All runs below use `--ens 3 --eval_failure` (3-member bootstrap predictor ensemble + three-source uncertainty `u_matter`, `u_goal_matter`, `u_form`, `u_ens`), trained on MPS with CPU step-wise evaluation.

### 8.1 Removing all ground-truth state supervision (`--no_priv_state`)

| Group | Env | Seeds | K | κ_leak | FSQ ppl | eq_r | ρ_wxy | ρ_euc | greedy_wxy | guarded | g_sigma |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `push_priv_ens` (privileged) | push | 0–2 | 0.841±0.008 | 0.434±0.029 | 96.4±14.1 | 0.307±0.015 | 0.480±0.074 | 0.562±0.036 | 0.339±0.064 | 0.433±0.054 | 0.284±0.062 |
| `push_noprivstate_ens` (`--no_priv_state`) | push | 0–2 | 0.837±0.003 | 0.454±0.031 | 91.8±11.1 | 0.315±0.028 | 0.442±0.028 | 0.551±0.028 | 0.295±0.061 | 0.522±0.083 | 0.250±0.024 |
| `push_pure_tri` (no state + no intent) | push | 0–1 | 0.828±0.006 | 0.571±0.029 | 89.2±5.1 | 0.281±0.007 | 0.424±0.020 | 0.415±0.016 | 0.242±0.059 | — | 0.225±0.058 |
| `pusht_noprivstate_ens` (`--no_priv_state` + intent) | pusht | 0–2 | 0.652±0.171 | 0.589±0.115 | 150.3±150.8 | 0.561±0.235 | −0.153±0.130 | −0.158±0.076 | 0.072±0.091 | 0.117±0.118 | 0.100±0.095 |
| `pusht_pure_tri` (no state + no intent) | pusht | 0–2 | **0.888±0.006** | 0.599±0.088 | **289.4±78.2** | 0.315±0.061 | −0.037±0.074 | −0.379±0.067 | 0.150±0.027 | — | 0.156±0.028 |

**Key findings (honest negative & diagnostic results):**

1. **Privileged `readout` supervision is currently load-bearing for 96×96 PushT control**: removing `b["s"]` supervision causes 2/3 seeds with `--intent_goal` to collapse (`K = 0.483 / 0.586`, s1 `FSQ ppl = 1.9`), dropping PushT control from `0.744` (`guarded_sigma`) down to `0.100`.
2. **New high-K counterexample (`pusht_pure_tri`)**: turning off `--intent_goal` in `--no_priv_state` eliminates representation collapse on all 3 seeds (`K = 0.888 ± 0.006`, `FSQ ppl = 289.4`, `eq_r = 0.315`), proving that intent gradients caused the collapse when unanchored. Yet `ρ_wxy` stays near `0` and control sits at `0.156`: pure pixel reconstruction + VICReg achieves high `K` without learning fine-grained push causality.
3. **Form equivalence classes are non-trivial (`eq_r ≈ 0.28–0.32`)**: states mapped to the same FSQ discrete code have within-code task-cost standard deviation ~30% of global task-cost std across both domains (when not collapsed).

### 8.2 Matter resistance & fallible Meaning (`failure_eval`, v2 uncertainty with `u_goal_matter` + absolute `d_std`)

| Model (seed 0) | Mode | Clean succ | Risk-Coverage (100/85/70/50%) | Fail AUROC (tot / ens) | `obs_noise` succ / abstain90 / AUC | `act_noise` succ | `infeasible` abstain90 / AUC |
|---|---|---|---|---|---|---|---|
| `push_priv_ens_v2_s0` | `guarded_sigma` | 0.27 | 0.27 / 0.31 / 0.31 / **0.33** | 0.69 / 0.42 | **0.28** / **1.00** / **0.99** | 0.25 | 0.65 / **0.91** |
| `push_priv_ens_v2_s0` | `guarded` | 0.47 | 0.47 / 0.49 / 0.48 / **0.50** | 0.59 / 0.52 | 0.03 / **1.00** / **1.00** | 0.48 | 0.63 / **0.90** |
| `pusht_priv_ens_v2_s0` | `guarded_sigma` | 0.92 | 0.92 / 0.94 / 0.95 / **0.97** | **0.75 / 0.78** | 0.18 / **1.00** / **1.00** | **0.85** | **1.00 / 1.00** |
| `pusht_priv_ens_v2_s0` | `guarded` | 0.90 | 0.90 / 0.92 / 0.93 / **0.93** | 0.69 / 0.60 | 0.20 / **1.00** / **1.00** | 0.82 | **1.00 / 1.00** |

- **Selective control (Risk-Coverage)**: abstaining on the highest-uncertainty episodes monotonically increases success rate (`0.92 → 0.97` on PushT `guarded_sigma`, with ensemble epistemic disagreement `u_ens` alone achieving `fail_AUROC = 0.78`).
- **OOD / Infeasible abstention**: adding target-frame Matter residual `u_goal_matter` and absolute `d_std` yields `90%–100%` AUROC and `63%–100%` automatic abstention on both corrupted observations and physically infeasible goals.
- **Form noise-resistance signal**: under 25% occlusion + Gaussian noise on `push`, `guarded` (intent-head) collapses from `0.47 → 0.03`, whereas discrete-quotient `guarded_sigma` holds at `0.28` (`0.27 → 0.28`).

## 9. Pure tri-source closed-loop breakthrough via `--causal_self` (v1.5.3)

To break the "high-K (`0.888`) / zero-ranking (`ρ_wxy ≈ −0.04`)" bottleneck of `pusht_pure_tri` without re-introducing ground-truth state supervision or scripted-expert intent heads, `--causal_self` adds four zero-privilege mechanisms:
1. Foreground + frame-difference weighted pixel reconstruction (`w = 1 + 10·I(o>0.05) + 20·|o_{t+1} − o_t|`);
2. Proprioceptive continuous inverse dynamics `act_idm(s_t, s_{t+1}) → a_t / U_MAX`;
3. Counterfactual action-contrastive predictor loss (`pred(s, a)` closer to `s_{t+1}` than `pred(s, a_shuf)`);
4. S3 one-step scalar task-progress alignment (`Δd_g` aligned in magnitude & sign with scalar `Δd_task`).

| Group (3 seeds, zero state labels, zero intent head) | Env | K | κ_leak | FSQ ppl | eq_r | ρ_wxy | ρ_euc | greedy_wxy | guarded_sigma | clean (seed 456) | `obs_noise` / `infeasible` abstain90 (AUC) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `push_pure_tri` (baseline) | push | 0.828±0.006 | 0.571±0.029 | 89.2 | 0.281 | 0.424±0.020 | 0.415±0.016 | 0.242±0.059 | 0.225±0.058 | — | — |
| `push_pure_tri_causal` (`--causal_self`) | push | 0.819±0.014 | 0.580±0.053 | 93.4 | 0.280 | 0.381±0.027 | 0.423±0.109 | 0.145±0.021 | 0.178±0.061 | 0.167±0.047 | **1.00** (0.99) / **0.93** (0.94) |
| `pusht_pure_tri` (baseline) | pusht | 0.888±0.006 | 0.599±0.088 | 289.4 | 0.315 | −0.037±0.074 | −0.379±0.067 | 0.150±0.027 | 0.156±0.028 | 0.172±0.021 | 1.00 (1.00) / 1.00 (1.00) |
| **`pusht_pure_tri_causal` (`--causal_self`)** | **pusht** | 0.759±0.069 | **0.388±0.077** | **297.9** | **0.289** | **+0.506±0.086** | −0.151±0.307 | **0.544±0.116** | **0.606±0.091** | **0.680±0.095** | **1.00 (1.00) / 1.00 (1.00)** |

**Key conclusions (domain-dependent trade-off):**

- **Breakthrough on 96×96 PushT (pure tri-source, zero privilege, zero BC)**: `--causal_self` lifts `ρ_wxy` from `−0.037 → +0.506` (matching privileged `+0.518`), cuts `κ_leak` from `0.599 → 0.388` (seed 2 reaches `0.316`), boosts `guarded_sigma` **3.9×** from `0.156 → 0.606` (`0.700 / 0.483 / 0.633`, beating `greedy_wxy` `0.544` on all 3 seeds; `0.680 ± 0.095` on independent seed-456 eval), while keeping 100% OOD/infeasible abstention (`AUROC = 1.00`) and monotonic Risk-Coverage on seeds 0 (`0.80 → 0.87`, `fail_AUC = 0.71`) and 1 (`0.57 → 0.70`, `fail_AUC = 0.68`).
- **Negative transfer on 32×32 `push`**: on the low-resolution dense-foreground toy domain, `act_idm` pulls capacity toward the pusher `p_a`, hurting `greedy_wxy` (`0.242 → 0.145`) and `ρ_wxy` (`0.424 → 0.381`), though infeasible-goal abstention rises from `0.65 → 0.93`. `--causal_self` is therefore specifically effective when sparse moving foreground objects are drowned out by background pixels (as in 96×96 PushT).