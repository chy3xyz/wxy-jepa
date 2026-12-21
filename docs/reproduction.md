# Reproducing Results

All experiments run on CPU. Reference environment: 4 vCPU (AMD EPYC), 8 GB RAM,
Python 3.12, PyTorch 2.15.0+cpu. A full 400-episode training + evaluation run
takes roughly 100–110 seconds with 4 torch threads.

## 0. Setup

```bash
git clone <your-fork-url> wxy-jepa && cd wxy-jepa
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[plot]"
```

Sanity checks:

```bash
python scripts/test_roll.py            # shape / BPTT / old-checkpoint compatibility
python scripts/test_intact_sadl.py     # optional --official /path/to/SADL for reference comparison
pytest -q tests                        # smoke tests
```

## 1. Quick smoke run (about 25 s)

```bash
python -m wxyjepa.train --episodes 60 --s1 200 --s2 150 --s3 100 --s4 40 \
  --out results/smoke.json
```

## 2. Headline runs (3 seeds each)

Run each command for `s` in `0 1 2`; replace `s0` with `s1`, `s2`. Output JSONs
in the repository already contain the recorded `args`, so you can always
inspect how a run was produced.

### Base (v1.2, no INTACT/SADL)

```bash
python -m wxyjepa.train --episodes 400 --s1 1200 --s2 1000 --s3 500 --s4 150 \
  --seed 0 --out results/run_base_s0.json
```

### INTACT goal intent + SADL (recommended operating point)

```bash
python -m wxyjepa.train --episodes 400 --s1 1200 --s2 1000 --s3 500 --s4 150 \
  --intent_goal 0.05 --sadl 0.01 --seed 0 --out results/run_goal_sadl_s0.json
```

Expected (3 seeds): K 0.8432 ± 0.0120, greedy_wxy 0.4944 ± 0.0347,
guarded(k=8, H=1) 0.6667 ± 0.0882.

### Goal + SADL + Roll-JEPA

```bash
python -m wxyjepa.train --episodes 400 --s1 1200 --s2 1000 --s3 500 --s4 150 \
  --intent_goal 0.05 --sadl 0.01 --roll_w 1.0 --roll_policy_w 1.0 \
  --roll_k 4 --roll_chunk 4 --seed 0 --out results/run_goal_sadl_roll_s0.json
```

Add `--roll_sg` for the stop-gradient variant, or `--roll_noreg` for the
no-regularization variant (see `results/` for recorded flags).

### Roll-only

```bash
python -m wxyjepa.train --episodes 400 --s1 1200 --s2 1000 --s3 500 --s4 150 \
  --roll_w 1.0 --roll_policy_w 1.0 --roll_k 4 --roll_chunk 4 \
  --seed 0 --out results/run_roll_only_s0.json
```

### Diagnostic (negative) variants

```bash
# whitened Euclidean baseline
python -m wxyjepa.train ... --intent_goal 0.05 --sadl 0.01 --metric white --out results/run_goal_sadl_white.json
# local intent branch with detached target
python -m wxyjepa.train ... --intent_local 0.1 --intent_local_detach --out results/run_local_detach.json
# induced meaning collapse (for the spectral-entropy ablation)
python -m wxyjepa.train ... --sparse 0.5 --out results/run_sparse.json
```

## 3. Post-hoc evaluation scripts

Training saves checkpoints and JSON metrics. Several diagnostic scripts expect
checkpoints under `results/model_*.pt` (not versioned; generate them with the
training commands above and rename/copy as needed):

```bash
# compare planning modes on a trained checkpoint
python scripts/eval_modes.py results/model_goal_sadl.pt guarded_roll,guarded,wxy 300

# CKA / Procrustes representation rotation diagnosis
python scripts/diag_rotation.py results/model_base_v13check.pt results/model_goal_sadl.pt \
  results/model_roll_only.pt results/model_roll_noreg.pt

# single-step ranking modes incl. euclid_white
python scripts/test_roll.py
```

Other scripts in `scripts/` (`diag*.py`, `sweep*.py`, `rho_sweep.py`,
`kappa_coh.py`) are the original analysis tools and reference legacy
checkpoint names such as `results/model.pt`; inspect the first lines of each
script for the expected path.

## 4. Plotting

```bash
python plot_results.py   # results/wxy_jepa_results.png
python plot_round4.py    # round 4 figures (requires recorded JSONs)
python plot_round5.py
python plot_round6.py
```

## 5. CPU threading notes

- `torch` uses all cores by default. For parallel runs, set
  `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2` (the code also respects
  `WXY_THREADS`) and run at most 2 jobs in parallel on 4 vCPU; oversubscription
  can be ~50× slower.
- Results are deterministic for a given seed on CPU in the reference
  environment; small floating-point differences across BLAS builds are normal.

## 6. What is and is not in `results/`

- Included: per-run JSON metrics (`run_*.json`, 300–500 KB each), diagnostic
  JSONs, and PNG figures.
- Excluded by `.gitignore`: `*.pt` checkpoints and `log_*.txt` logs. Checkpoints
  are ~2–3 MB per run and fully reproducible with the commands above.