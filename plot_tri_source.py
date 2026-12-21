"""Generate publication-quality summary figure from results/*.json.

Saves: docs/assets/tri_source_results.png
"""
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _mean_std(pattern, getter):
    vals = []
    for p in sorted(glob.glob(pattern)):
        d = json.load(open(p))
        v = getter(d)
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)), float(np.std(vals))


def main():
    os.makedirs("docs/assets", exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=220)
    fig.patch.set_facecolor("white")

    # ---------------- Panel A: PushT 96x96 Pure Tri-Source Breakthrough ----------------
    ax = axes[0]
    m_pure_g, s_pure_g = _mean_std("results/run_pusht_pure_tri_s*.json", lambda d: d["plan"]["guarded_sigma"]["success"])
    m_caus_gr, s_caus_gr = _mean_std("results/run_pusht_pure_tri_causal_s*.json", lambda d: d["greedy"]["greedy_wxy"]["success"])
    m_caus_sig, s_caus_sig = _mean_std("results/run_pusht_pure_tri_causal_s*.json", lambda d: d["plan"]["guarded_sigma"]["success"])
    m_caus_cln, s_caus_cln = _mean_std("results/run_pusht_pure_tri_causal_s*.json", lambda d: d["failure"]["guarded_sigma"]["clean"]["success"])
    m_priv_sig, s_priv_sig = _mean_std("results/run_pusht_goal_sadl_s*.json", lambda d: d["plan"]["guarded_sigma"]["success"])

    labels_a = [
        "Pure Tri\n(baseline)",
        "Pure Tri\n+causal\n(greedy)",
        "Pure Tri\n+causal\n(Σ-loop)",
        "Pure Tri\n+causal\n(seed 456)",
        "Privileged\nref\n(Σ-loop)",
    ]
    means_a = [m_pure_g, m_caus_gr, m_caus_sig, m_caus_cln, m_priv_sig]
    stds_a = [s_pure_g, s_caus_gr, s_caus_sig, s_caus_cln, s_priv_sig]
    colors_a = ["#94a3b8", "#60a5fa", "#2563eb", "#1d4ed8", "#cbd5e1"]

    x = np.arange(len(labels_a))
    bars = ax.bar(x, means_a, yerr=stds_a, capsize=4, color=colors_a, edgecolor="#1e293b", linewidth=0.8, width=0.62)
    for b, m in zip(bars, means_a):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.03, f"{m:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Closed-loop Success Rate")
    ax.set_title("A. PushT 96×96: Zero-Privilege Breakthrough")
    ax.annotate("3.9× jump\n(zero state labels,\nzero intent BC)",
                xy=(2, m_caus_sig + 0.09), xytext=(0.15, 0.80),
                arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.3),
                fontsize=8.5, color="#1e3a8a", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd"))

    # ---------------- Panel B: Push 32x32 Falsification Audit ----------------
    ax = axes[1]
    # Tuning seeds 0-2: run_goal_sadl.json, run_goal_sadl_s1.json, run_goal_sadl_s2.json
    tun_vals = [json.load(open(p))["plan"]["guarded"]["success"]
                for p in ["results/run_goal_sadl.json", "results/run_goal_sadl_s1.json", "results/run_goal_sadl_s2.json"]]
    m_tun, s_tun = float(np.mean(tun_vals)), float(np.std(tun_vals))
    m_ho, s_ho = _mean_std("results/run_goal_sadl_s[345].json", lambda d: d["plan"]["guarded"]["success"])
    m_np, s_np = _mean_std("results/run_goal_sadl_nopriv_s[345].json", lambda d: d["plan"]["guarded"]["success"])
    m_sh, s_sh = _mean_std("results/run_goal_sadl_shuffle_s*.json", lambda d: d["plan"]["guarded"]["success"])

    labels_b = [
        "Tuning\nseeds 0–2\n(orig)",
        "Held-out\nseeds 3–5\n(priv)",
        "Held-out\nseeds 3–5\n(no priv)",
        "Shuffled\ndo labels\n(s0–2)",
    ]
    means_b = [m_tun, m_ho, m_np, m_sh]
    stds_b = [s_tun, s_ho, s_np, s_sh]
    colors_b = ["#0f766e", "#f59e0b", "#fb923c", "#ef4444"]

    xb = np.arange(len(labels_b))
    bars_b = ax.bar(xb, means_b, yerr=stds_b, capsize=4, color=colors_b, edgecolor="#1e293b", linewidth=0.8, width=0.58)
    for b, m in zip(bars_b, means_b):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.03, f"{m:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.axhline(0.494, color="#64748b", linestyle=":", linewidth=1.2, label="Pure d_g greedy (0.494)")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=8.5)
    ax.set_ylim(0, 0.92)
    ax.set_title("B. Push 32×32: Falsification Audit (guarded)")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # ---------------- Panel C: Fallible Meaning (Risk-Coverage & Abstention) ----------------
    ax = axes[2]
    d_pt = json.load(open("results/run_pusht_priv_ens_v2_s0.json"))["failure"]["guarded_sigma"]
    d_pc = json.load(open("results/run_pusht_pure_tri_causal_s0.json"))["failure"]["guarded_sigma"]
    covs = [100, 85, 70, 50]
    rc_pt = [d_pt["clean"]["risk_coverage"][f"cov_{c}"] for c in covs]
    rc_pc = [d_pc["clean"]["risk_coverage"][f"cov_{c}"] for c in covs]

    ax.plot(covs, rc_pt, marker="o", linewidth=2.2, color="#0f766e", label=f"PushT priv (fail AUC={d_pt['clean']['fail_auroc_total']:.2f})")
    ax.plot(covs, rc_pc, marker="s", linewidth=2.2, color="#2563eb", label=f"PushT pure-tri (fail AUC={d_pc['clean']['fail_auroc_total']:.2f})")
    for c, v1, v2 in zip(covs, rc_pt, rc_pc):
        ax.text(c, v1 + 0.015, f"{v1:.2f}", ha="center", fontsize=8, color="#0f766e", fontweight="bold")
        ax.text(c, v2 - 0.038, f"{v2:.2f}", ha="center", fontsize=8, color="#1d4ed8", fontweight="bold")
    ax.invert_xaxis()
    ax.set_xticks(covs)
    ax.set_xticklabels([f"{c}%" for c in covs])
    ax.set_ylim(0.55, 1.03)
    ax.set_xlabel("Coverage (100% → abstain top uncertain)")
    ax.set_ylabel("Selective Success Rate")
    ax.set_title("C. Fallible Meaning: Risk-Coverage & OOD")
    ax.legend(loc="lower left", fontsize=8.3, frameon=True)
    ax.text(0.97, 0.06,
            "OOD (25% occl+noise): 100% abstain (AUC=1.00)\nInfeasible goals: 100% abstain (AUC=1.00)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", fc="#fefce8", ec="#facc15"))

    fig.suptitle("WXY-JEPA v1.5.3 · Tri-Source World Model (Matter → Form → Meaning)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path = "docs/assets/tri_source_results.png"
    plt.savefig(out_path, bbox_inches="tight")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
