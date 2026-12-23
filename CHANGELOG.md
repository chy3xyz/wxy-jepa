# Changelog

All notable changes to WXY-JEPA are documented here. The project is a
research prototype; version numbers track the experimental milestones in
[`docs/experiments.md`](docs/experiments.md).

## [2.1.0] — 2026-12-23

JEPA ecosystem upgrades: pluggable ViT/timm vision backbones, causal temporal predictor with VICReg/SIGReg, asymmetric quasimetric + TD-MPC2 value head, multimodal action proposal heads, and `.pt2` static-graph export support.

### Added
- **Pluggable vision backbones (`wxyjepa/backbones.py`)**: `VisionBackbone` interface, lightweight `PatchViTBackbone`, `PretrainedTimmBackbone` (lazy `timm` import), and `build_backbone()` factory integrated into `WXYJEPA` and `ModelConfig` (`backbone="cnn" | "patch_vit" | "timm:*"`).
- **Causal temporal predictor & anti-collapse regularizers (`wxyjepa/temporal.py`)**: `CausalTemporalPredictor` (causal Transformer over `(z_t, a_t)` sequences) plus `vicreg_loss()` and `sigreg_isotropic_loss()` (LeJEPA-style isotropic Gaussian regularization).
- **Asymmetric quasimetric & long-horizon value head (`wxyjepa/quasimetric.py`)**: IQE-style `QuasimetricMeaning` (reflexive, non-negative, triangle-inequality-preserving directed distance) and TD-MPC2-style `GoalValueHead` (`V(z, z_g) >= 0` with Bellman Huber TD loss), wired into `WXYPlanner` as `quasimetric` (`QuasimetricMeaning + 0.5·GoalValueHead`) mode.
- **Multimodal action proposal heads (`wxyjepa/proposals.py`)**: `FlowMatchingActionHead` (conditional flow matching ODE sampler) and `GMMActionHead` (Gaussian mixture NLL policy), wired into `WXYPlanner` as `proposal_guarded` mode for multi-modal candidate proposals guarded by the geometric / quasimetric cost.
- **Temporal context in planning (`WXYPlanner._mppi` / `WXYAgent`)**: `mppi_temporal` mode rolls out `CausalTemporalPredictor` over a bounded `max_ctx` sliding history maintained by `WXYAgent` (cleared on `reset()`); `_mppi` also adds `0.5·value_head` terminal cost and proposal warm-start.
- **Trainer integration (`WXYTrainer`)**: `fit_all()` runs S1/S2/S3 with optional `dec_w`, `vicreg_w`, `sigreg_w`, `slow_feat_w`, and `causal_self` (foreground/frame-difference weighted reconstruction, `act_idm` inverse dynamics, counterfactual action contrast, and scalar single-step progress alignment ported from `train.py`); S2 trains `temporal_pred`, S3 trains `quasimetric` / `value_head` (EMA target) / `proposal`. `EpisodeBuffer.batch_seq()` samples episode-bounded sub-sequences.
- **Static-graph `.pt2` export upgrades (`wxyjepa/export.py`)**: added `use_quasimetric` (with automatic `GoalValueHead` cost fusion) to `WXYStepModule`, `export_program()`, and `export_onnx()`, verified on both CNN and `PatchViTBackbone` (`max_diff < 1e-4`).
- **Packaging & optional extras (`pyproject.toml`)**: bumped version to `2.1.0` and added `vision`, `gym`, `onnx`, and `all` optional dependency groups.
- **Benchmark script (`scripts/bench_v21_pusht.py`)**: reproducible 96×96 PushT zero-leak three-group comparison (CNN baseline vs CNN+eco vs PatchViT+eco), raw results in `results/bench_v21_pusht_cs.json`.

### Fixed
- **Closed-loop evaluation goal rendering**: the benchmark's closed loop reused the reset-time `goal_obs` at every step; it now refreshes `goal_obs` from each `step()` output, matching `train.py`'s per-step goal rendering.
- **Planner action table scale**: `WXYPlanner`'s default `a_dim=2` action table is now scaled by `u_max / env.U_MAX`, so PushT (`u_max=0.12`) no longer uses push-domain (`0.08`) discrete actions.

### Findings
- **Zero-privilege slow_feat sweet spot (`--slow_feat 0.10`)**: on 96×96 PushT zero-privilege (3 seeds), `slow_feat=0.10` achieves `guarded_form_gauge = 0.806 ± 0.110`, surpassing both the `0.0` baseline and the over-regularized `0.2` setting.
- **JEPA ecosystem modules via `WXYTrainer` (96×96 PushT, zero-privilege, `causal_self=True`, 400 eps, 3 groups; see `docs/experiments.md` §13)**: `cnn_v21_eco` lifts `guarded_form_gauge` from `0.467` (CNN baseline) to `0.800`, `ρ_euc` from `0.120` to `0.798`, and `quasimetric` planning reaches `0.867` (mean 10.2 steps, CPU `P50 = 1.11 ms`); `proposal_guarded` (GMM) reaches `0.700`. `vit_v21_eco` (from-scratch `PatchViTBackbone`) gets the lowest `val_loss` (`0.0057`) but weak closed-loop success (`0.033–0.067`), indicating `PretrainedTimmBackbone` should be used for real-world visual scenes instead of from-scratch ViT on small data.


## [2.0.0] — 2026-12-23

Production-ready Phase 1 engineering foundation: modular SDK, self-describing Checkpoint Bundle, online RuntimeSafetyGuard, and zero-leak train/val/test splitting.

### Added
- **Typed configuration (`wxyjepa/config.py`)**: `ModelConfig`, `TrainConfig`, `PlanConfig`, `SafetyConfig` with pre-flight cross-field `.validate()` and JSON serialization.
- **Self-describing Checkpoint Bundle (`wxyjepa/bundle.py`)**: `save_bundle` / `load_bundle` persisting `manifest.json`, `config.json`, `weights.pt` (loaded strictly with `weights_only=True`), and `gauge_stats.pt` (preserving non-persistent `z_mean / z_inv_sqrt / z_gauge_inv_sqrt / f_mean / f_gauge_inv_sqrt` buffers across restarts).
- **Stateless thread-safe planner (`wxyjepa/planners.py`)**: `WXYPlanner` + `ActionResult` with zero global `DOM`/`DEV` state, supporting concurrent multi-instance planning across all mainstream modes.
- **Production inference SDK (`wxyjepa/agent.py`)**: `WXYAgent.from_bundle()` + online `RuntimeSafetyGuard` (NaN/Inf & shape circuit breaker, three-source uncertainty abstention with `zero`/`hold`/`custom` fallbacks, P50/P99 latency tracking; CPU P50 `1.64 ms` / P99 `2.44 ms`).
- **Environment adapter & zero-leak dataset (`wxyjepa/data.py`)**: `EnvironmentAdapter` ABC, `DomainAdapter`, and `EpisodeBuffer` with episode-level `split(val_ratio, test_ratio)` and offline `.npz` I/O.
- **Arbitrary `action_dim` generalization + MPPI sequence planning**: extended `Predictor`, `WXYJEPA`, `ModelConfig`, `WXYPlanner`, and `WXYAgent` to arbitrary `a_dim` (default `2`, 100% backward compatible); added multi-step sequence optimizers `mppi` and `mppi_roll` (with `cont_act` warm-start).
- **Gymnasium adapter (`wxyjepa/gym_adapter.py`)**: `GymAdapter` wrapping any Gymnasium/Gym image environment with automatic `(H,W,C)->(C,H,W)` resizing and asymmetric action-range linear mapping.
- **Modular resumable trainer (`wxyjepa/trainer.py`)**: stateless `WXYTrainer` with checkpoint resume (`save_train_state` / `resume_from`), NaN/Inf gradient circuit breaker, validation best-weight retention, and one-call `export_bundle()`.
- **Static-graph deployment export & latency benchmarking (`wxyjepa/export.py`)**: `WXYStepModule`, `export_program()` (PyTorch 2.x `torch.export.export` -> `.pt2` with `torch.jit.trace` fallback), `export_onnx()`, and `benchmark_latency()`. On 96×96 PushT (25 candidates, CPU), `.pt2` (`5.90 MB`, `max_diff = 0.00e+00`) cuts `P99` latency by 60% (`6.48 ms → 2.58 ms`, `479.7 Hz`).
- **Zero-privilege S1 slow-feature anti-folding (`--slow_feat`)**: adds `0.25·‖s_{t+1} - s_t‖² + relu(‖s_{t+1} - s_t‖ - ‖s_far - s_t‖ + 0.5)` to S1 under `--no_priv_state`. On 96×96 PushT zero-privilege (3 seeds, `--slow_feat 0.2 --s4_stable --metric gauge --multistep_dg 0.5`), cures encoder folding (`ρ_euc`: `−0.068 ± 0.449 → +0.410 ± 0.036`, 3/3 seeds positive, 12.5× lower SD; `ρ_form_gauge`: `−0.097 → +0.302`) and sets a new zero-privilege record on `guarded_form_gauge = 0.644 ± 0.195` (+0.278, s0 `0.917`), with the honest trade-off of higher `κ2` (`0.111 → 0.532`) and slightly lower `guarded_sigma_roll` (`0.483 → 0.406`).
- **Training CLI & CI upgrades**: `--val_ratio`, `--save_bundle`, and `--slow_feat` in `wxyjepa/train.py`; `tests/test_production.py` (8 comprehensive production tests covering version consistency, bundle roundtrip, concurrency, safety circuit breakers, 7-DoF `MPPI_roll` + `GymAdapter`, `WXYTrainer` resume, and `.pt2` export roundtrip + benchmark); upgraded `.github/workflows/ci.yml`.
- Unified package version to `2.0.0` across `pyproject.toml` and `wxyjepa/__init__.py` and exported public SDK APIs.

## [1.6.1] — 2026-12-21

Zero-privilege S4 stabilization (`--s4_stable`) and Tikhonov-damped Gauge-invariant Form distance (`--metric gauge`, `FSQ.dist_form_gauge`).

### Added
- **Zero-privilege S4 stabilization (`--s4_stable`)**: freezes `m.meaning` and `m.goal_proj` during S4 (closing the metric-rotation shortcut under `--no_priv_state`), adds `0.1·(L_lift + L_sigma)` Form preservation + gradient clipping (`1.0`) at `0.5×` LR, and runs lightweight S3b Meaning recalibration afterward.
- **Gauge-invariant Form & Meaning metric**: Tikhonov-damped similarity-invariant (`Sim(d)`) normalization \(\Sigma_{\text{gauge}}^{-1/2} = V \operatorname{diag}((\lambda_i + \gamma\bar{\lambda})^{-1/2}) V^\top\) in `FSQ.dist_form_gauge()` and `MeaningSpace(metric="gauge")` (with aligned `readout()`), plus built-in `gauge_invariance_err`, `form_gauge_k3`, `ranking_eval` (`euclid_gauge`, `form_gauge`), and planning (`guarded_form_gauge`, `greedy_form_gauge`).
- Strict `Sim(d)` invariance unit test `test_gauge_invariance_form_and_meaning()` in `tests/test_smoke.py`.

### Findings
- **32×32 `push` (`v16_push_gauge`, 3 seeds)**: cures v1.5.0 hard-whitening collapse (`guarded`: `0.100 → 0.461 ± 0.016`, 4.6×; `ρ_euclid_gauge = 0.588 ± 0.038` beats raw `0.564` and hard-whitened `0.250` on 3/3 seeds); `guarded_form_gauge = 0.383 ± 0.049` beats `guarded_sigma = 0.250` on 3/3 seeds; `gauge_invariance_err ≈ 2.2×10⁻⁶`, `form_gauge_k3 = 0.135 ± 0.002`.
- **96×96 PushT zero-privilege + multi-step (`v16_pusht_pure_s4stable` & `v16_pusht_pure_s4stable_gauge`, 3 seeds each)**: monotonic gains over unstabilized baseline (`K`: `0.699 → 0.737 → 0.770 ± 0.035`; `κ2`: `0.487 → 0.180 → 0.111 ± 0.017`; `guarded_sigma_roll`: `0.200 → 0.394 → 0.483 ± 0.157`; `roll_wxy_h4`: `0.072 → 0.361 / 0.356`; zero-privilege s1 `cont_sigma` hits `0.850`).

## [1.6.0] — 2026-12-21

Multi-step Meaning metric (`--roll_sg --multistep_dg`) and continuous action head (`--cont_act` / `cont_sigma`).

### Added
- **Multi-step Meaning metric (`--multistep_dg`)**: trains `d_g` on K-step `RolloutPredictor` endpoints under `torch.no_grad()` + `--roll_sg`, aligning K-step terminal cost and K-step progress without rotating the encoder.
- **Continuous action head (`ContinuousActionHead`, `--cont_act`)**: 4-slot Gaussian policy outputting continuous `(μ ∈ [-1,1]², log_std)` with NLL training and local candidate sampling (`cont_direct`, `cont_guarded`, `cont_guarded_roll`).
- **Zero-BC continuous Form refinement (`cont_sigma`) & multi-step Form rollout (`guarded_sigma_roll`)**: refines `Σ` coarse proposals with 16 local continuous perturbations or K-step rollout + multi-step `d_g`.
- Extended `scripts/aggregate_results.py` and `tests/test_smoke.py` for v1.6 continuous/multi-step modes.

### Findings
- **96×96 PushT multi-step breakthrough (`v16_pusht_ms_cont`, 3 seeds)**: `guarded_sigma_roll = 0.822 ± 0.193` (s0 `0.967`, s1 `0.550`, s2 `0.950`) beats 1-step `guarded_sigma` (`0.772`) and `greedy_wxy` (`0.778`) on 3/3 seeds; `roll_wxy_h4 = 0.700` (25× `roll_euclid_h4`), `roll_wxy_h8 = 0.467` (9.3× `roll_euclid_h8`); `cont_guarded_roll = 0.772 ± 0.086` (lowest variance); s0 `cont_sigma = 0.983`.
- **32×32 `push` (`v16_push_ms_cont`, 3 seeds)**: `--roll_sg` preserves `ρ_euc = +0.586 ± 0.020`, `cont_guarded = 0.544` (6.1× `cont_direct = 0.089`), and `cont_guarded_roll = 0.400 ± 0.062` beats discrete `guarded_roll = 0.128 ± 0.028` by 3.1× on the same `m.roll`.
- **Negative boundary**: under zero-privilege `--no_priv_state --causal_self`, adding `--roll_w --multistep_dg` still underperforms the no-rollout baseline (`guarded_sigma = 0.311`, `cont_sigma = 0.328` vs `0.606`) due to S4 unanchored metric feedback sensitivity.

## [1.5.3] — 2026-12-21

Tri-source "Coherence / 合恰" audit fixes, Form-in-the-loop planning, fallible Meaning, and zero-privilege PushT breakthrough.

### Added
- **Form-in-the-loop planning**: `guarded_sigma`, `guarded_sigma2`, and `guarded_hybrid` modes in `wxyjepa/train.py`.
- **Full privilege removal (`--no_priv_state`) & zero-privilege causal salience (`--causal_self`)**: foreground/frame-difference weighted reconstruction, proprioceptive continuous `act_idm`, counterfactual action-contrastive predictor loss, and S3 one-step scalar progress alignment.
- **Fallible Meaning & Matter resistance (`--ens 3 --eval_failure`)**: bootstrap predictor ensemble `pred_ens`, three-source uncertainty `assess_uncertainty()` (`u_matter`, `u_goal_matter`, `u_form`, `u_ens`), Risk-Coverage & OOD/infeasible abstention benchmark `failure_eval()`.
- **Built-in Form/Meaning diagnostics**: `fsq_unique_codes`, `fsq_usage_ratio`, `fsq_perplexity`, `fsq_active_dims`, `fsq_equiv_cost_ratio`, and closed-form ridge-probe `kappa_leak` inside `evaluate()`.
- **Engineering & CI**: `scripts/aggregate_results.py`, `plot_tri_source.py` (`docs/assets/tri_source_results.png`), persistent planning buffers in checkpoints, self-contained inline eigvalsh/SVD reference fixture in `scripts/test_intact_sadl.py` (now run in CI), and MPS-train + CPU-eval acceleration.

### Fixed
- Unified compatibility `K` formula across `SPEC.md`, `README_zh.md`, `docs/architecture.md`, and `docs/experiments.md` (`K = exp(-(0.2κ1+0.2κ2+0.3κ3+0.3κ4))`, excluding `κ1′`).
- Updated `SPEC.md` to v1.5 (FSQ 16×16, 33 `do` symbols, v1.3–v1.5 modules, privileged supervision disclosure).
- Fixed `--ablate-only` and `scripts/diag*.py` checkpoint path handling (`--ckpt` / fallback to `results/model_main.pt`).
- Archived previously unreported JSON experiments (`factor`, `leak`, `contact_sweep`, `kappa_coh`, `rho_sweep`, `blind_spot`) in `docs/experiments.md`.

## [1.5.0] — 2026-12-19

Code audit against the v2.0 tri-source theory revision (ten revisions, four propositions).

### Added
- Amplitude diagnostics in `evaluate()`: `z_norm`, `z_std`, `z_mean_norm`.
- `MeaningSpace(metric="learned" | "white")` with `update_stats()` (EMA mean /
  covariance inverse square root, stored as non-persistent buffers), `whiten()`
  and `dist_euclid_white()`. CLI flag `--metric white`.
- `ranking_eval` reports `euclid_white` alongside the existing modes.
- `--intent_local_detach`: stop-gradient on the local intent branch target.
- `scripts/eval_modes.py` automatically re-fits whitening statistics when
  loading a `metric="white"` checkpoint.
- `docs/` (architecture, theory, experiments, reproduction, usage scenarios, roadmap),
  English + Chinese README, CITATION.cff, CONTRIBUTING.md, CODE_OF_CONDUCT.md,
  issue/PR templates and a CPU CI workflow.

### Findings
- Whitening exposes a metric-distribution shortcut: absolute κ4 error can look
  better under distribution alignment while rank correlation collapses
  (goal+sadl+white: ρ_wxy 0.606 → 0.037, guarded 0.733 → 0.100). Reports now
  always ship κ4 together with Spearman ρ.
- `--intent_local_detach` is a half-positive result: local-only wxy ranking
  rises (ρ 0.100 → 0.283) but no planning gain is observed.
- Roll-JEPA gradients rotate the encoder representation; stop-gradient on the
  rollout loss restores `ρ_euclid` from −0.391 to +0.431 but does not rescue
  guarded planning (0.439 ± 0.210).

## [1.4.1] — 2026-12-18

- Added `--roll_sg` (stop-gradient from rollout loss into the encoder),
  isolating representation rotation as a gradient effect.
- Added `scripts/diag_rotation.py` (CKA / Procrustes) and
  `scripts/eval_modes.py` (post-hoc planning-mode evaluation).
- Decomposed guarded planning: k = 2/4/8/16/33 → 0.250/0.478/0.667/0.550/0.494
  (k = 8 is a genuine peak); horizon h = 2/3 → 0.350/0.195.

## [1.4.0] — 2026-12-18

- Borrowed Roll-JEPA ideas: `RolloutPredictor` with time-factorized head and
  `RollActionPolicy`; CLI flags for rollout regularization.
- Roll-only prediction reaches `feat_rel_err` 0.139 ± 0.007 (persistence 0.394).
- Goal + SADL + Roll achieves the highest compatibility K (0.855) but guarded
  planning drops to 0.611 ± 0.107. Roll action heads are not recommended for
  deployment; see `docs/experiments.md`.

## [1.3.0] — 2026-12-18

- Added the INTACT-style intent head (`intent.py`, 33-way `do` classifier) and
  the SADL supply-demand regularizer (`sadl.py`), both off by default.
- Best operating point: `--intent_goal 0.05 --sadl 0.01` + guarded planning
  (k = 8, H = 1): 0.667 ± 0.088 vs base CEM 0.283 ± 0.044 (3 seeds).
- `results/` now includes all three-seed JSON runs for the reported table.

## [1.2.0] — 2026-12-15

- Initial runnable prototype: 2D block-pushing domain (32×32), Encoder →
  64-d latent state, FSQ 16-d × 16-level quotient codebook, symbolic dynamics
  Σ + Lift, 8-atom meaning metric `d_g`, three-source MPC.
- Core evaluation: compatibility `K`, one-step ranking Spearman ρ, closed-loop
  greedy and CEM planning; negative results documented in the README.