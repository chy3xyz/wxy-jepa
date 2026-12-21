"""A/C 轮：接触维持率 vs 成功率（近乎线性）+ 结构性去泄漏失败对照。"""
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

kc = json.load(open("results/kappa_coh.json"))
INK, GREY = "#1C2530", "#5B6B7B"
C_G, C_O, C_Z, C_R = "#6B4E9B", "#2F6F9F", "#B0762A", "#A33A3A"

fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0), dpi=150)
fig.suptitle("第四轮：闭环瓶颈是「接触能否维持」，不是「方向是否准」", fontsize=15, color=INK, y=0.99)

# ---- 左：κ5 接触维持率 vs 成功率 ----
ax = axes[0]
lab = {"main": "基线", "sub": "子空间版"}
for tag, col in [("main", C_O), ("sub", C_R)]:
    xs = [kc[tag][c]["contact_ratio"] for c in ["wxy", "euclid", "oracle"]]
    ys = [kc[tag][c]["success"] for c in ["wxy", "euclid", "oracle"]]
    ax.scatter(xs, ys, s=110, color=col, zorder=3,
               label=f"{lab[tag]}（120 局）")
    dy = -14 if tag == "main" else 8
    for x, y, c in zip(xs, ys, ["义尺度", "欧氏", "oracle"]):
        ax.annotate(f"{c}", (x, y), textcoords="offset points", xytext=(8, dy),
                    fontsize=9, color=col)
    # 拟合线
    k, b = np.polyfit(xs, ys, 1)
    xx = np.linspace(min(xs) - 0.04, max(xs) + 0.04, 20)
    ax.plot(xx, k * xx + b, "--", color=col, lw=1.2, alpha=0.7)
allx = [kc[t][c]["contact_ratio"] for t in kc for c in kc[t]]
ally = [kc[t][c]["success"] for t in kc for c in kc[t]]
r = np.corrcoef(allx, ally)[0, 1]
ax.set_xlabel("κ5 接触维持率（方块被真正推动的步数占比）", fontsize=10, color=GREY)
ax.set_ylabel("闭环成功率", fontsize=10, color=GREY)
ax.set_title(f"κ5 与成功率：r = {r:.3f}（6 个配置）", fontsize=12, color=INK)
ax.legend(fontsize=9, frameon=False, loc="upper left")
ax.grid(alpha=0.2)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

# ---- 右：去泄漏尝试的失败 ----
ax = axes[1]
groups = ["泄漏率\n(越小越好)", "单步排序 ρ", "闭环成功率\n(义尺度)"]
base = [0.402, 0.637, 0.533]
sub = [0.464, 0.642, 0.525]
x = np.arange(3); w = 0.34
ax.bar(x - w / 2, base, w, color=C_O, label="基线（软加权）")
ax.bar(x + w / 2, sub, w, color=C_R, label="结构性去泄漏（子空间+反探针）")
for i in range(3):
    ax.text(i - w / 2, base[i] + 0.012, f"{base[i]:.3f}", ha="center", fontsize=9, color=INK)
    ax.text(i + w / 2, sub[i] + 0.012, f"{sub[i]:.3f}", ha="center", fontsize=9, color=INK)
ax.axhline(0.10, color=GREY, ls=":", lw=1)
ax.text(-0.47, 0.125, "目标 <0.10", fontsize=8.5, color=GREY, ha="left", zorder=6)
ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=9.5)
ax.set_ylim(0, 0.90)
ax.set_title("A 轮失败：泄漏反升，闭环无改善", fontsize=12, color=INK)
ax.legend(fontsize=8.8, frameon=False, loc="upper center", ncol=2)
ax.grid(axis="y", alpha=0.2)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

fig.text(0.012, 0.015,
         "读法：成功率几乎完全由接触维持率解释（r=0.997）；接触率低于 0.5 时任何度量都到不了 0.5 成功率。"
         "方向精度（单步 ρ）不是闭环瓶颈——这与第三轮「相干偏置」解释互补：偏置决定「往哪偏」，接触决定「推不推得动」。",
         fontsize=8.6, color=GREY)
plt.subplots_adjust(left=0.07, right=0.975, top=0.86, bottom=0.20, wspace=0.24)
fig.savefig("results/kappa_coh_results.png", facecolor="white")
print("saved")