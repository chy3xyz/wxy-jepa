"""第六轮：视觉域（T 形块 / 96×96 RGB）的迁移结果 + 与简化域的对照。"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

for cand in ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",
             "/System/Library/Fonts/STHeiti Medium.ttc"]:
    try:
        fm.fontManager.addfont(cand)
        break
    except Exception:
        continue
plt.rcParams["font.family"] = ["PingFang SC", "Hiragino Sans GB", "Heiti SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

pv = json.load(open("results/verify_pusht.json"))
INK, GREY = "#1C2530", "#5B6B7B"
C_W, C_E, C_O = "#6B4E9B", "#B0762A", "#2F6F9F"

fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=150)
fig.suptitle("第六轮：从 32×32×2 简化域迁到 96×96×3 T 形视觉域——义尺度从「等价」翻成「碾压」",
             fontsize=14.5, color=INK, y=0.99)


def clean(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.2)


# ---- A：两个域的闭环对照 ----
ax = axes[0]
labels = ["简化域\n32×32×2 方形", "视觉域\n96×96×3 T 形"]
wxy = [0.517, pv["wxy"]["success"]]
euc = [0.483, pv["euclid"]["success"]]
ora = [0.703, pv["oracle"]["success"]]
x = np.arange(2); w = 0.26
ax.bar(x - w, wxy, w, color=C_W, label="义尺度 d_g")
ax.bar(x, euc, w, color=C_E, label="潜欧氏")
ax.bar(x + w, ora, w, color=C_O, label="oracle 上界", alpha=0.85)
for i in range(2):
    ax.text(i - w, wxy[i] + 0.015, f"{wxy[i]:.2f}", ha="center", fontsize=9, color=INK)
    ax.text(i, euc[i] + 0.015, f"{euc[i]:.2f}", ha="center", fontsize=9, color=INK)
    ax.text(i + w, ora[i] + 0.015, f"{ora[i]:.2f}", ha="center", fontsize=9, color=INK)
    ax.annotate(f"差 {wxy[i]-euc[i]:+.2f}", (i + w * 1.9, max(wxy[i], euc[i]) + 0.10),
                ha="center", fontsize=10, color="#A33A3A")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylim(0, 1.18)
ax.set_ylabel("贪心闭环成功率（300 局）", fontsize=10, color=GREY)
ax.set_title("A · 同一套代码、同一算法，只换域", fontsize=11.5, color=INK)
ax.legend(fontsize=9, frameon=False, ncol=3, loc="upper center"); clean(ax)

# ---- B：κ5 与成功率 ----
ax = axes[1]
pts = [(pv["wxy"]["contact"], pv["wxy"]["success"], "义尺度", C_W),
       (pv["euclid"]["contact"], pv["euclid"]["success"], "欧氏", C_E),
       (pv["oracle"]["contact"], pv["oracle"]["success"], "oracle", C_O)]
for c, s, lab, col in pts:
    ax.scatter([c], [s], s=150, color=col, zorder=3)
    ax.annotate(f"{lab}\nκ5={1-c:.2f}  成功率={s:.2f}", (c, s), textcoords="offset points",
                xytext=(10, -6), fontsize=9, color=col)
xs = np.linspace(0.1, 0.85, 20)
k, b = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
ax.plot(xs, k * xs + b, "--", color=GREY, lw=1.2, alpha=0.8)
r = np.corrcoef([p[0] for p in pts], [p[1] for p in pts])[0, 1]
ax.set_xlabel("接触维持率（方块被真正推动的步数占比）", fontsize=10, color=GREY)
ax.set_ylabel("闭环成功率", fontsize=10, color=GREY)
ax.set_title(f"B · κ5 仍然是那个决定性变量（r={r:.3f}）", fontsize=11.5, color=INK)
ax.set_xlim(0.1, 0.9); ax.set_ylim(0.2, 1.1)
clean(ax)

# ---- C：机制——步数 ----
ax = axes[2]
labs = ["简化域\n义尺度", "简化域\n欧氏", "视觉域\n义尺度", "视觉域\n欧氏"]
steps = [24.0, 26.0, pv["wxy"]["mean_steps"], pv["euclid"]["mean_steps"]]
cols = [C_W, C_E, C_W, C_E]
b = ax.bar(labs, steps, color=cols, alpha=0.9, width=0.6)
for r_, v in zip(b, steps):
    ax.text(r_.get_x() + r_.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", fontsize=9.5, color=INK)
ax.axhline(12, color="#A33A3A", ls=":", lw=1.1)
ax.text(3.45, 12.6, "偏置累积阈值", fontsize=8.5, color="#A33A3A", ha="right")
ax.set_ylabel("平均完成步数", fontsize=10, color=GREY)
ax.set_title("C · 机制：视觉域里义尺度把回合压到 7 步，偏置来不及累积", fontsize=11.5, color=INK)
ax.set_ylim(0, 31); clean(ax)

fig.text(0.012, 0.015,
         "读法：简化域里义尺度与欧氏等价（0.52 vs 0.48）；视觉域里义尺度 0.95 完胜欧氏 0.39——"
         "因为 T 形外观让潜欧氏把「改变外观」误当成「靠近目标」，κ5 从 0.26 恶化到 0.78。"
         "义尺度的优势不是普遍成立，而是「表征冗余/外观干扰越强越显著」。",
         fontsize=8.6, color=GREY)
plt.subplots_adjust(left=0.06, right=0.975, top=0.855, bottom=0.205, wspace=0.27)
fig.savefig("results/round6_results.png", facecolor="white")
print("saved")