# Changelog

All notable changes to WXY-JEPA are documented here. The project is a
research prototype; version numbers track the experimental milestones in
[`docs/experiments.md`](docs/experiments.md).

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