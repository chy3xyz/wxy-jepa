"""Aggregate results/*.json into summary Markdown tables (single source of truth).

Usage:
    .venv/bin/python scripts/aggregate_results.py
    .venv/bin/python scripts/aggregate_results.py --pattern "results/run_*.json"
"""

import argparse
import glob
import json
import os
import numpy as np


def _get(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _fmt(v, nd=3):
    if v is None:
        return "—"
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}"
    return str(v)


def load_run(path):
    with open(path) as f:
        d = json.load(f)
    name = os.path.basename(path).replace("run_", "").replace(".json", "")
    return dict(
        name=name,
        seed=_get(d, "args", "seed"),
        env=_get(d, "args", "env", default="push"),
        K=_get(d, "kappa", "K"),
        k1=_get(d, "kappa", "kappa1"),
        k2=_get(d, "kappa", "kappa2"),
        k3=_get(d, "kappa", "kappa3"),
        k4=_get(d, "kappa", "kappa4"),
        k_leak=_get(d, "kappa", "kappa_leak"),
        fsq_uniq=_get(d, "kappa", "fsq_unique_codes"),
        fsq_ppl=_get(d, "kappa", "fsq_perplexity"),
        eq_r=_get(d, "kappa", "fsq_equiv_cost_ratio"),
        rho_wxy=_get(d, "ranking", "wxy", "spearman"),
        rho_euc=_get(d, "ranking", "euclid", "spearman"),
        rho_eg=_get(d, "ranking", "euclid_gauge", "spearman"),
        rho_fg=_get(d, "ranking", "form_gauge", "spearman"),
        wxy_cem=_get(d, "plan", "wxy", "success"),
        symbolic=_get(d, "plan", "symbolic", "success"),
        guarded_sigma=_get(d, "plan", "guarded_sigma", "success"),
        guarded_form_gauge=_get(d, "plan", "guarded_form_gauge", "success"),
        guarded=_get(d, "plan", "guarded", "success"),
        guarded_hybrid=_get(d, "plan", "guarded_hybrid", "success"),
        guarded_roll=_get(d, "plan", "guarded_roll", "success"),
        guarded_sigma_roll=_get(d, "plan", "guarded_sigma_roll", "success"),
        roll_wxy_h4=_get(d, "plan", "roll_wxy_h4", "success"),
        cont_direct=_get(d, "plan", "cont_direct", "success"),
        cont_guarded=_get(d, "plan", "cont_guarded", "success"),
        cont_guarded_roll=_get(d, "plan", "cont_guarded_roll", "success"),
        cont_sigma=_get(d, "plan", "cont_sigma", "success"),
        direct=_get(d, "plan", "direct", "success"),
        greedy_wxy=_get(d, "greedy", "greedy_wxy", "success"),
        greedy_euc=_get(d, "greedy", "greedy_euclid", "success"),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="results/run_*.json")
    ap.add_argument("--filter", default="", help="Substring filter on run name")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.pattern))
    rows = []
    for p in paths:
        try:
            r = load_run(p)
        except Exception:
            continue
        if args.filter and args.filter not in r["name"]:
            continue
        rows.append(r)

    cols = [
        ("Run", "name"),
        ("Env", "env"),
        ("Seed", "seed"),
        ("K", "K"),
        ("κ_leak", "k_leak"),
        ("ρ_wxy", "rho_wxy"),
        ("ρ_euc", "rho_euc"),
        ("wxy_CEM", "wxy_cem"),
        ("greedy_wxy", "greedy_wxy"),
        ("direct", "direct"),
        ("guarded", "guarded"),
        ("g_sigma", "guarded_sigma"),
        ("g_hybrid", "guarded_hybrid"),
        ("g_roll", "guarded_roll"),
        ("gs_roll", "guarded_sigma_roll"),
        ("c_dir", "cont_direct"),
        ("c_grd", "cont_guarded"),
        ("c_sig", "cont_sigma"),
        ("fsq_ppl", "fsq_ppl"),
        ("eq_r", "eq_r"),
    ]
    print("| " + " | ".join(h for h, _ in cols) + " |")
    print("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows:
        vals = []
        for _, k in cols:
            v = r[k]
            if k in ("name", "env"):
                vals.append(str(v))
            elif k == "seed":
                vals.append("—" if v is None else str(v))
            elif k == "fsq_ppl":
                vals.append("—" if v is None else f"{v:.1f}")
            else:
                vals.append(_fmt(v, 3))
        print("| " + " | ".join(vals) + " |")

    # Group summary for multi-seed runs matching *_s0 / *_s1 / ...
    groups = {}
    for r in rows:
        base = r["name"]
        for suf in ("_s0", "_s1", "_s2", "_s3", "_s4", "_s5", "_s6", "_s7"):
            if base.endswith(suf):
                base = base[:-len(suf)]
                break
        groups.setdefault(base, []).append(r)

    multi = {g: rs for g, rs in groups.items() if len(rs) >= 2}
    if multi:
        print("\n### Multi-seed groups (mean ± SD)\n")
        print("| Group | n | K | ρ_wxy | ρ_euc | greedy_wxy | guarded | g_sigma | g_hybrid | gs_roll | c_dir | c_grd | c_sig | fsq_ppl |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for g, rs in sorted(multi.items()):
            def ms(key, nd=3):
                xs = [r[key] for r in rs if isinstance(r[key], (int, float))]
                if not xs:
                    return "—"
                return f"{np.mean(xs):.{nd}f}±{np.std(xs):.{nd}f}"
            print(f"| {g} | {len(rs)} | {ms('K')} | {ms('rho_wxy')} | {ms('rho_euc')} "
                  f"| {ms('greedy_wxy')} | {ms('guarded')} | {ms('guarded_sigma')} "
                  f"| {ms('guarded_hybrid')} | {ms('guarded_sigma_roll')} "
                  f"| {ms('cont_direct')} | {ms('cont_guarded')} | {ms('cont_sigma')} "
                  f"| {ms('fsq_ppl', 1)} |")


if __name__ == "__main__":
    main()
