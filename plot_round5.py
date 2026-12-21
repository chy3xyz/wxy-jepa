"""第五轮三联图：F1 有效但代价大；F2 作为奖励项适得其反。"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

cjk = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fm.fontManager.addfont(cjk)
plt.rcParams["font.family"] = [fm.FontProperties(fname=cjk).get_name(), "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

leak = json.load(open("results/leak.json"))
fact = json.load(open("results/factor.json"))
kc = json.load(open("results/kappa_coh.json"))
cs = json.load(open("results/contact_sweep.json"))

INK, GREY = "#1C2530", "#5B6B7B"
C_B, C_F, C_R = "#2F6F9F", "#6B4E9B", "#A33A3A"

fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=150)
fig.suptitle("第五轮：F1 因子化让泄漏降了 29%，但代价大于收益；F2 把「接触」当奖励项适得其反",
             fontsize=14.5, color=INK, y=0.99)

def clean(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.2)

# ---- A：F1 的收益 ----
ax = axes[0]
items = [("κ_leak\n义泄漏率", leak["main"]["leak"], leak["f1"]["leak"]),
         ("κ6\n因子化度", fact["main"]["kappa6"], fact["f1"]["kappa6"])]
x = np.arange(2); w = 0.34
ax.bar(x - w / 2, [i[1] for i in items], w, color=C_B, label="基线")
ax.bar(x + w / 2, [i[2] for i in items], w, color=C_F, label="F1 协方差解耦")
for i, it in enumerate(items):
    ax.text(i - w / 2, it[1] + 0.012, f"{it[1]:.3f}", ha="center", fontsize=9, color=INK)
    ax.text(i + w / 2, it[2] + 0.012, f"{it[2]:.3f}", ha="center", fontsize=9, color=INK)
    drop = (it[1] - it[2]) / it[1] * 100
    ax.annotate(f"−{drop:.0f}%", (i + w / 2, it[2] / 2), ha="center", fontsize=10,
                color="white", fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([i[0] for i in items], fontsize=9.5)
ax.set_ylim(0, 0.60)
ax.axhline(0.10, color=GREY, ls=":", lw=1)
ax.text(0.5, 0.118, "目标 <0.10", fontsize=8.5, color=GREY, ha="center", zorder=9)
ax.set_title("A · F1 有真实收益：泄漏与交叉敏感性双降", fontsize=11.5, color=INK)
ax.legend(fontsize=9, frameon=False, loc="upper left"); clean(ax)

# ---- B：F1 的代价 ----
ax = axes[1]
groups = ["单步排序 ρ", "闭环成功率", "合恰度 K"]
base = [0.637, 0.533, 0.843]
f1 = [0.602, 0.483, 0.821]
x = np.arange(3); w = 0.34
ax.bar(x - w / 2, base, w, color=C_B)
ax.bar(x + w / 2, f1, w, color=C_F)
for i in range(3):
    ax.text(i - w / 2, base[i] + 0.012, f"{base[i]:.3f}", ha="center", fontsize=9, color=INK)
    ax.text(i + w / 2, f1[i] + 0.012, f"{f1[i]:.3f}", ha="center", fontsize=9, color=INK)
    ax.annotate(f"{f1[i]-base[i]:+.3f}", (i, max(base[i], f1[i]) + 0.055), ha="center",
                fontsize=9.5, color=C_R)
ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=9.5)
ax.set_ylim(0, 0.95)
ax.set_title("B · 代价：三项全面下滑（表征质量被解耦牺牲）", fontsize=11.5, color=INK)
clean(ax)

# ---- C：F2 权重扫描 ----
ax = axes[2]
ws = [float(k) for k in cs]
sr = [v["success"] for v in cs.values()]
cr = [v["contact"] for v in cs.values()]
ax.plot(ws, sr, "o-", color=C_R, lw=2, label="闭环成功率")
ax.set_xlabel("接触项权重 w", fontsize=10, color=GREY)
ax.set_ylabel("闭环成功率", fontsize=10, color=C_R)
ax.tick_params(axis="y", labelcolor=C_R)
ax2 = ax.twinx()
ax2.plot(ws, cr, "s--", color="#3E8E6E", lw=1.8, label="接触维持率")
ax2.set_ylabel("接触维持率", fontsize=10, color="#3E8E6E")
ax2.tick_params(axis="y", labelcolor="#3E8E6E")
ax2.set_ylim(0.05, 0.62)
for x_, y_ in zip(ws, sr):
    ax.annotate(f"{y_:.2f}", (x_, y_), textcoords="offset points", xytext=(0, 9),
                ha="center", fontsize=8.5, color=C_R)
ax.set_ylim(0.08, 0.60)
ax.set_title("C · F2 适得其反：权重越大，成功率与接触率同时降", fontsize=11.5, color=INK)
ax.grid(alpha=0.2)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=9, frameon=False, loc="upper right")

fig.text(0.012, 0.015,
         "读法：F1 证明「因子化 → 泄漏下降」的方向成立（κ_leak −29%、κ6 −22%），但代价是排序 −0.035、闭环 −0.050、K −0.022；"
         "F2 说明「接触维持」是结果指标不是可优化目标——把它当奖励会诱导「贴着不动」，成功率从 0.53 掉到 0.12。",
         fontsize=8.6, color=GREY)
plt.subplots_adjust(left=0.055, right=0.945, top=0.85, bottom=0.185, wspace=0.42)
fig.savefig("results/round5_results.png", facecolor="white")
print("saved")