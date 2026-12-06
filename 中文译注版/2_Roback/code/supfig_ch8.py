"""第 8 章补充图。运行：python3 code/supfig_ch8.py（在 2_Roback 目录下；先运行 ch8_check.R 生成 ch8_shrink.csv）"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE.parent / "src" / "2_Roback" / "_repo" / "data"

# 1. 收缩：两阶段（各人单独 OLS）估计 → 模型 B 的经验贝叶斯估计
sh = pd.read_csv(HERE / "code" / "ch8_shrink.csv")
FE_INT, FE_SLOPE = 16.73, -1.68           # 模型 B 的固定效应（ch8_check.R）
fig, axs = plt.subplots(1, 2, figsize=(6.6, 4.6))
cols = {"0": sp.CONTEXT, "1-2": sp.VERMILLION, "3+": sp.BLUE}
grp = lambda k: "0" if k == 0 else ("1-2" if k <= 2 else "3+")
for ax, o, e, fe, lab in [(axs[0], "int", "eb_int", FE_INT, "截距 $a_i$（独奏和小型合奏前的平均焦虑）"),
                          (axs[1], "rate", "eb_slope", FE_SLOPE, "斜率 $b_i$（大型合奏比其他类型高出多少）")]:
    d = sh.assign(key=sh[o].fillna(sh[e])).sort_values("key").reset_index(drop=True)
    for i, r in d.iterrows():
        c = cols[grp(r.nlarge)] if o == "rate" else sp.BLUE
        if np.isnan(r[o]):
            ax.plot(r[e], i, "D", color=c, ms=3.5)
            continue
        ax.annotate("", (r[e], i), (r[o], i), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=c, shrinkA=2, shrinkB=0,
                                                               mutation_scale=6))
        ax.plot(r[o], i, "o", mfc="white", mec=c, ms=3.2, mew=0.8)
    ax.axvline(fe, color=sp.GREEN, lw=1, zorder=0)
    ax.set_yticks([]); ax.set_ylim(-1, len(d))
    ax.set_xlabel(lab, fontsize=7.8)
axs[0].set_ylabel("37 位演奏者（按两阶段估计值排序）")
axs[0].set_title("（a）截距：收缩较少", fontweight="normal")
axs[1].set_title("（b）斜率：收缩明显", fontweight="normal")
axs[0].text(FE_INT + 0.2, 1, f"绿线：固定效应 {FE_INT}", color=sp.GREEN, fontsize=7)
axs[1].text(FE_SLOPE + 0.3, 1, f"绿线：固定效应 {FE_SLOPE}", color=sp.GREEN, fontsize=7)
h = [plt.Line2D([], [], marker="o", mfc="white", mec=sp.INK2, ls="", ms=4, label="两阶段估计（空心）"),
     plt.Line2D([], [], color=sp.INK2, marker=">", ms=3, lw=0.7, label="箭头指向模型 B 估计"),
     plt.Line2D([], [], color=sp.BLUE, lw=1.2, label="大型合奏 $\\geq$3 次"),
     plt.Line2D([], [], color=sp.VERMILLION, lw=1.2, label="大型合奏 1–2 次"),
     plt.Line2D([], [], color=sp.CONTEXT, marker="D", ls="", ms=3.5, label="从未参加大型合奏（只有模型 B 估计）")]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1)); sp.save(fig, OUT / "ch8-shrink")

# 2. 有效样本量随组内相关系数的变化（估计总均值时）
mu = pd.read_csv(DATA / "musicdata.csv")
m_i = mu.groupby("id").size().to_numpy()
rho = np.linspace(0, 1, 401)
neff = np.array([np.sum(m_i / (1 + (m_i - 1) * r)) for r in rho])
r0 = 0.18; n0 = np.sum(m_i / (1 + (m_i - 1) * r0))
print("rho=0.18 时有效样本量", round(n0, 1))
fig, ax = plt.subplots(figsize=(5.2, 2.6))
ax.plot(rho, neff, color=sp.BLUE, lw=1.6)
ax.axhline(len(mu), color=sp.INK2, lw=0.8, ls="--"); ax.axhline(len(m_i), color=sp.INK2, lw=0.8, ls="--")
ax.text(1.0, len(mu) - 12, f"观测总数 {len(mu)}", ha="right", va="top", fontsize=7.5, color=sp.INK2)
ax.text(1.0, len(m_i) + 8, f"演奏者人数 {len(m_i)}", ha="right", va="bottom", fontsize=7.5, color=sp.INK2)
ax.plot(r0, n0, "o", color=sp.VERMILLION, ms=5)
ax.annotate(f"模型 A：$\\hat\\rho=0.18$\n有效样本量约 {n0:.0f}", (r0, n0), xytext=(0.3, 280), fontsize=7.5,
            color=sp.VERMILLION, arrowprops=dict(arrowstyle="->", lw=0.7, color=sp.VERMILLION))
ax.set_xlabel("组内相关系数 $\\rho$"); ax.set_ylabel("有效样本量")
ax.set_xlim(0, 1); ax.set_ylim(0, 530)
fig.tight_layout(); sp.save(fig, OUT / "ch8-neff")

# 3. 表 8.3 的系数与 95% 置信区间（估计值 ± 1.96 SE）
tab = {"Intercept": [(15.72, 0.36), (16.28, 0.67), (15.20, 1.25), (15.93, 0.64)],
       "Orch": [(1.79, 0.55), (1.41, 0.99), (1.45, 1.84), (1.69, 0.95)],
       "Large": [(-0.28, 0.79), (-0.77, 0.85), None, (-0.91, 0.85)],
       "Orch*Large": [(-1.71, 1.06), (-1.41, 1.20), None, (-1.42, 1.10)]}
meth = ["Independence（LLSR）", "TwoStage（两阶段）", "LVCF（末次随访结转）", "Multilevel（模型 C）"]
mcol = [sp.VERMILLION, sp.ORANGE, sp.PURPLE, sp.BLUE]
fig, axs = plt.subplots(1, 4, figsize=(6.6, 2.0), sharey=True)
for ax, (name, rows) in zip(axs, tab.items()):
    for j, rw in enumerate(rows):
        y = 3 - j
        if rw is None:
            ax.text(0.5, y, "无法估计", transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=7, color=sp.CONTEXT)
            continue
        est, se = rw
        ax.plot([est - 1.96 * se, est + 1.96 * se], [y, y], color=mcol[j], lw=1.4)
        ax.plot(est, y, "o", color=mcol[j], ms=4)
    if name != "Intercept":
        ax.axvline(0, color=sp.INK2, lw=0.7, ls="--")
    ax.set_title(name, fontweight="normal")
    ax.set_ylim(-0.6, 3.6)
axs[0].set_yticks(range(4), meth[::-1], fontsize=7.5)
fig.tight_layout(w_pad=0.6); sp.save(fig, OUT / "ch8-forest")
