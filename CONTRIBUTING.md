# Contributing to WXY-JEPA

Thanks for your interest! WXY-JEPA is a small, deliberately CPU-first research
prototype for testing tri-source (Matter / Form / Meaning) world-model ideas.
We welcome bug reports, reproducibility findings, theory corrections, new
domains and careful negative results.

## Good first contributions

- **Reproduce a number.** Run one of the commands in
  [`docs/reproduction.md`](docs/reproduction.md) and open an issue if your
  numbers differ beyond the reported seed variance.
- **Add a domain.** `wxyjepa/domain.py` + one env file are enough to plug in a
  new observation/action space; keep it runnable on 4 CPU cores.
- **Audit a claim.** If a metric in `docs/experiments.md` has a shortcut or a
  confound, show it with a script and a result JSON.

## Development setup

```bash
git clone <your-fork-url> wxy-jepa && cd wxy-jepa
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

Run the tests before opening a PR:

```bash
python scripts/test_roll.py
python -m pytest -q tests
```

`scripts/test_intact_sadl.py` compares against the official SADL reference
implementation when available (`--official /path/to/SADL`); otherwise it runs
its built-in checks only.

## Pull request checklist

1. Keep changes focused; one experiment or fix per PR.
2. Run `python scripts/test_roll.py` and `pytest -q tests` on CPU.
3. If you add or change a CLI flag, document it in `README.md` / `docs/` and
   make sure old checkpoints still load (`strict=False` where appropriate).
4. If you report a number, add the exact command, seed count and either a
   `results/*.json` file or a reproducible script. Report mean ± SD over at
   least 3 seeds for planning claims.
5. Report negative results too. A clean negative result is a valid contribution
   and belongs in `docs/experiments.md`.

## Coding style

- Python 3.9+, standard library + `torch` + `numpy` (+ `matplotlib` for
  plotting only). No heavy vision/NLP dependencies.
- Keep the model runnable on CPU; avoid GPU-only ops in core modules.
- Use `torch.no_grad()` / `.detach()` explicitly where gradients should not flow.
- Prefer explicit tensor shapes in docstrings; the tensor contract lives in
  [`SPEC.md`](SPEC.md).

## Reporting bugs

Use the issue template and include: Python/PyTorch versions, the exact command,
the seed, the error trace or result JSON, and whether you ran on CPU or GPU.

## Code of conduct

By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).