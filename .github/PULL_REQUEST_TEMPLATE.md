## Summary

<!-- What does this PR change and why? Link issues with "Closes #123". -->

## Type of change

- [ ] Bug fix
- [ ] New feature / module
- [ ] Experiment / result (including negative results)
- [ ] Documentation
- [ ] Refactor / tooling

## How was it tested?

- [ ] `python scripts/test_roll.py`
- [ ] `pytest -q tests`
- [ ] Short training smoke run on CPU

## Result reporting (if applicable)

- Command(s):
- Seeds:
- Before → after (K / ρ / guarded success):

## Checklist

- [ ] Old checkpoints still load (`strict=False` where needed) or a migration note is added.
- [ ] New CLI flags are documented in README.md / docs/.
- [ ] No checkpoints (`*.pt`) or logs are committed.
- [ ] Negative results are reported honestly, with κ4 alongside Spearman ρ.