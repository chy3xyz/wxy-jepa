# Roadmap

WXY-JEPA is a research prototype. The roadmap prioritizes **falsifiable
structure** over benchmark chasing.

## Done (v1.0 → v1.5)

- [x] 2D pushing domain (32×32) + PushT (96×96) variant, CPU-first.
- [x] Four-stage curriculum: Matter → Form → Meaning → Joint.
- [x] FSQ quotient codebook, symbolic dynamics Σ + Lift, IDM, EdgeHead.
- [x] Goal-conditioned meaning metric d_g with 8 atoms and eigenvalue clipping.
- [x] Evaluation triple: compatibility K (κ1–κ4), one-step ranking ρ, closed-loop planning.
- [x] INTACT-style intent head `G_η` + SADL supply-demand regularizer (off by default).
- [x] Roll-JEPA-style rollout predictor; stop-gradient ablation; CKA/Procrustes diagnostics.
- [x] v2.0 theory audit: amplitude diagnostics, whitened baseline, local-detach ablation.
- [x] Open-source packaging: docs, CI, templates, bilingual README.

## Next (v1.6)

- [x] **PushT 3-seed run** to check whether guarded(k=8) optimum transfers to 96×96
      (done in v1.5.1: `guarded=0.678`, while Form-in-the-loop `guarded_sigma=0.744` and `guarded_hybrid=0.761`).
- [ ] **Multi-step meaning metric**: learn `d_g` over h-step predictions without
      rotating the encoder (continue the `--roll_sg` line).
- [ ] **Continuous action head** replacing the 33-symbol alphabet, so quantization
      error (≈11°) is no longer a planning confound.
- [ ] **Gauge-invariant Form distance**: cross-seed stable metric, evaluated by
      rank correlation and planning, not absolute κ4.
- [x] **Unified result aggregator**: `scripts/aggregate_results.py` aggregates
      `results/*.json` into Markdown tables and multi-seed summaries.

## Later (v2.x)

- [ ] ViT / larger encoder backend while keeping CPU smoke tests.
- [ ] New domains from [`usage_scenarios.md`](usage_scenarios.md): grid-world
      planning, 1D sensor state discovery.
- [ ] Knot3 interface prototype: perception / cognition / decision modules wired
      to a persistent agent loop.
- [ ] Evaluation methodology paper / technical report with all negative results.

## Non-goals

- Competing on large-scale vision or video benchmarks.
- Pixel-perfect generation (the decoder stays a verifier).
- Shipping roll action heads or the whitened metric as recommended features;
  both are diagnostic baselines with documented negative results.

## How to help

Pick any unchecked item above and open a draft PR or an issue with your
experiment plan. See [CONTRIBUTING.md](../CONTRIBUTING.md).