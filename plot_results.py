""""四联图（v3：300 局闭环 + 各向异性权衡 + 误差结构）。"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

cjk = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fm.fontManager.addfont(cjk)
name = fm.FontProperties(fname=cjk).get_name()
plt.rcParams["font.family"] = [name, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

main = json.load(open("results/run_main.json"))
big = json.load(open("results/greedy_big.json"))
rho_sw = json.load(open("results/rho_sweep.json"))

INK, GREY = "#1C2530", "#5B6B7B"
C_G, C_O, C_Z, C_R = "#6B4E9B", "#2F6F9F", "#B0762A", "#A33A3A"

fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.4), dpi=150)
fig.suptitle("WXY-JEPA 最小原型（2D 推块域）· 33 符号动作字母表 + ρ=2 度量",
             fontsize=16, color=INK, y=0.975)

def clean(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.22)

# ---- A κ 指纹 ----
ax = axes[0, 0]
k = main["kappa"]
labels = ["κ1\n物—象往返", "κ1′\n仅 L0 重建", "κ2\n义读出保持", "κ3\n抽象—动力交换", "κ4\n预测—代价一致"]
vals = [k["kappa1"], k["kappa1_raw"], k["kappa2"], k["kappa3"], k["kappa4"]]
b = ax.bar(labels, vals, color=[C_Z, C_O, C_G, C_G, C_G], alpha=0.88, width=0.62)
for r, v in zip(b, vals):
    ax.text(r.get_x() + r.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=10, color=INK)
ax.set_ylim(0, 0.6)
ax.set_title(f"合恰度指纹  K = {k['K']:.3f}", fontsize=12.5, color=INK)
ax.set_ylabel("归一化偏差（越小越好）", fontsize=10, color=GREY)
ax.tick_params(labelsize=9); clean(ax)

# ---- B 排序 ----
ax = axes[0, 1]
rk = main["ranking"]
modes = ["oracle", "wxy", "euclid"]
names = ["oracle\n物理读出上界", "WXY-JEPA\n义尺度 d_g", "euclid\n潜欧氏基线"]
x = np.arange(3); w = 0.26
ax.bar(x - w, [rk[m]["spearman"] for m in modes], w, label="Spearman ρ", color=C_O)
ax.bar(x, [rk[m]["regret"] for m in modes], w, label="top-1 遗憾", color=C_R, alpha=0.85)
ax.bar(x + w, [rk[m]["hit"] for m in modes], w, label="top-1 命中率", color="#3E8E6E")
for i, m in enumerate(modes):
    for off, key in [(-w, "spearman"), (0, "regret"), (w, "hit")]:
        ax.text(i + off, rk[m][key] + 0.015, f"{rk[m][key]:.2f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
ax.set_ylim(0, 1.15)
ax.set_title("一步动作排序：代价能否把 64 个候选动作排对", fontsize=12.5, color=INK)
ax.legend(fontsize=9, frameon=False, ncol=3, loc="upper center"); clean(ax)

# ---- C ρ 权衡 ----
ax = axes[1, 0]
rhos = [r["rho"] for r in rho_sw]
ax.plot(range(len(rhos)), [r["bias_deg"] for r in rho_sw], "o-", color=C_R, label="相干偏置（°）", lw=2)
ax.set_xticks(range(len(rhos))); ax.set_xticklabels([f"ρ={r}" for r in rhos], fontsize=9)
ax.set_ylabel("动作选择的有符号偏置（度）", fontsize=10, color=C_R)
ax.tick_params(axis="y", labelcolor=C_R)
ax.axhline(0, color=GREY, lw=0.8, ls=":")
ax.set_ylim(-30, 2)
for i, r in enumerate(rho_sw):
    ax.annotate(f"{r['bias_deg']:+.1f}°", (i, r["bias_deg"]), textcoords="offset points",
                xytext=(0, 10), ha="center", fontsize=8.5, color=C_R)
ax2 = ax.twinx()
ax2.plot(range(len(rhos)), [r["greedy_success"] for r in rho_sw], "s--", color=C_G,
         label="贪心闭环成功率", lw=2)
ax2.plot(range(len(rhos)), [r["ranking_rho"] for r in rho_sw], "^:", color=C_O,
         label="单步排序 ρ", lw=1.6)
ax2.set_ylim(0.2, 0.7)
ax2.set_ylabel("成功率 / 排序 ρ", fontsize=10, color=C_G)
ax.set_title("各向异性上界 ρ：精度与偏置的权衡（ρ=2 最优）", fontsize=12.5, color=INK)
ax.grid(alpha=0.2)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=8.6, loc="lower left", frameon=True, facecolor="white", framealpha=1.0, edgecolor="none")

# ---- D 闭环 ----
ax = axes[1, 1]
pl = main["plan"]
groups = [("贪心 · 义尺度", big["wxy"], C_G),
          ("贪心 · 欧氏", big["euclid"], C_Z),
          ("贪心 · oracle", big["oracle"], C_O),
          ("CEM · 义尺度", pl["wxy"]["success"], "#8E6FB8"),
          ("CEM · 欧氏", pl["euclid_h3"]["success"], "#C89A5B"),
          ("CEM · 长视界", pl["euclid_h8"]["success"], "#8A99A8"),
          ("CEM · oracle", pl["oracle"]["success"], "#5C8FB8")]
b = ax.bar([g[0] for g in groups], [g[1] for g in groups], color=[g[2] for g in groups],
           alpha=0.88, width=0.62)
for r, g in zip(b, groups):
    ax.text(r.get_x() + r.get_width() / 2, g[1] + 0.012, f"{g[1]:.2f}", ha="center", fontsize=9.5, color=INK)
ax.set_ylim(0, 0.82)
ax.set_title("闭环成功率：贪心（300 局，3 种子）vs CEM（60 局）", fontsize=12.5, color=INK)
ax.axhline(0.483, color=C_Z, lw=0.9, ls=":"); ax.axhline(0.517, color=C_G, lw=0.9, ls=":")
plt.setp(ax.get_xticklabels(), rotation=26, ha="right", fontsize=8.6)
clean(ax)

fig.text(0.012, 0.012,
         "要点：义尺度在「单步排序」上显著优于潜欧氏（ρ 0.637 vs 0.355，top-1 0.95 vs 0.72），"
         "贪心闭环则与欧氏统计等价（0.517 vs 0.483，差 0.034 < 1 SE≈0.041）；接 2 步 CEM 后落后（0.22 vs 0.38），长视界 CEM 因模型误差累积归零（0.00）。",
         fontsize=8.8, color=GREY)
plt.subplots_adjust(left=0.065, right=0.925, top=0.915, bottom=0.125, hspace=0.45, wspace=0.32)
fig.savefig("results/wxy_jepa_results.png", facecolor="white")
print("saved")