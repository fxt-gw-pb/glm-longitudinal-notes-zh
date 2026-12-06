"""第 2 章补充图。运行：python3 code/supfig_ch2.py"""
import sys
from pathlib import Path
import numpy as np
from scipy import stats
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"

# 1. 格点搜索（2.4.2 节）：50 个格点 vs 真正的极大值点
lik = lambda p: p**30 * (1 - p)**20 / 1e-15   # 以 10^-15 为单位
p = np.linspace(0, 1, 1000)
grid = np.linspace(0, 1, 50)
best = grid[np.argmax(lik(grid))]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.5), gridspec_kw={"width_ratios": [1.2, 1]})
for ax, lo, hi in [(a1, 0, 1), (a2, 0.52, 0.68)]:
    ax.plot(p, lik(p), color=sp.INK2, lw=1.2)
    m = (grid >= lo) & (grid <= hi)
    ax.plot(grid[m], lik(grid[m]), "o", color=sp.BLUE, ms=2.8 if ax is a1 else 4)
    ax.plot(best, lik(best), "o", color=sp.VERMILLION, ms=5 if ax is a1 else 6)
    ax.axvline(0.6, color=sp.VERMILLION, ls="--", lw=0.8)
    ax.set_xlim(lo, hi); ax.set_xlabel(r"$p_B$")
a1.set_ylabel(r"似然 $\mathrm{Lik}(p_B)$（$\times10^{-15}$）")
a1.set_title("（a）50 个网格点（蓝点）", fontweight="normal")
a2.set_title("（b）放大极大值附近", fontweight="normal")
a2.annotate(f"网格点中的最大者\n$p_B$ = {best:.4f}", (best, lik(best)), xytext=(0.556, lik(0.6) * 0.42),
            color=sp.VERMILLION, fontsize=7.5, arrowprops=dict(arrowstyle="->", color=sp.VERMILLION, lw=0.7))
a2.text(0.603, lik(0.6) * 0.12, "真正的极大值点\n$p_B$ = 0.6", color=sp.VERMILLION, fontsize=7.5)
fig.tight_layout(); sp.save(fig, OUT / "ch2-grid")

# 2. 似然比检验（2.6.5 节）：LRT = 9.238 在 χ²(2) 下的右尾面积
x = np.linspace(0, 14, 600); f = stats.chi2.pdf(x, 2); lrt = 9.238
fig, ax = plt.subplots(figsize=(5.2, 2.5))
ax.plot(x, f, color=sp.BLUE)
xs = x[x >= lrt]; ax.fill_between(xs, stats.chi2.pdf(xs, 2), color=sp.VERMILLION, alpha=0.55, lw=0)
ax.axvline(2, color=sp.INK2, ls="--", lw=0.8)
ax.text(2.2, 0.465, "原假设成立时 LRT 的平均值 = 自由度 = 2", fontsize=7.5, color=sp.INK2)
ax.annotate("观测到的 LRT = 9.238", (lrt, 0.0), xytext=(7.0, 0.1), fontsize=7.5,
            arrowprops=dict(arrowstyle="->", lw=0.7))
ins = ax.inset_axes([0.47, 0.42, 0.5, 0.36])
xx = np.linspace(7, 14, 300); ins.plot(xx, stats.chi2.pdf(xx, 2), color=sp.BLUE)
xs2 = xx[xx >= lrt]; ins.fill_between(xs2, stats.chi2.pdf(xs2, 2), color=sp.VERMILLION, alpha=0.55, lw=0)
ins.axvline(lrt, color=sp.INK, lw=0.7); ins.set_xlim(7, 14); ins.set_ylim(0, 0.016)
ins.set_title("右尾放大", fontsize=7.5, fontweight="normal"); ins.tick_params(labelsize=7)
ins.text(11.2, 0.006, "红色面积\n= P 值 = 0.0099", color=sp.VERMILLION, fontsize=7.5)
ax.set_xlim(0, 14); ax.set_ylim(0, 0.5); ax.set_xlabel("LRT 统计量的取值"); ax.set_ylabel(r"$\chi^2(2)$ 的概率密度")
sp.save(fig, OUT / "ch2-lrt")

# 3. NLSY：Sex Conditional Model 的三个估计值及 95% 置信区间（2.6.4 节）
lab = ["中性家庭\n$p_{B|N}$", "偏男的家庭\n$p_{B|\\mathrm{B\\ Bias}}$", "偏女的家庭\n$p_{B|\\mathrm{G\\ Bias}}$"]
boys = np.array([3161, 1131, 1124]); kids = np.array([6280, 2295, 2097])
est = boys / kids; se = np.sqrt(est * (1 - est) / kids)
fig, ax = plt.subplots(figsize=(5.2, 2.3))
y = np.arange(3)[::-1]
ax.errorbar(est, y, xerr=1.96 * se, fmt="o", color=sp.BLUE, ms=5, capsize=3, lw=1.2)
for e, yy, n in zip(est, y, kids):
    ax.text(e, yy + 0.22, f"{e:.4f}（{n} 个孩子）", ha="center", fontsize=7.5)
ax.axvline(0.5, color=sp.INK2, ls=":", lw=0.9)
ax.axvline(5416 / 10672, color=sp.ORANGE, ls="--", lw=0.9)
ax.text(5416 / 10672 + 0.001, 2.55, r"性别无条件模型：$\hat p_B=0.5075$", color=sp.ORANGE, fontsize=7.5)
ax.set_yticks(y); ax.set_yticklabels(lab); ax.set_ylim(-0.6, 2.8); ax.set_xlim(0.46, 0.57)
ax.set_xlabel("下一个孩子是男孩的概率（点：估计值；横线：95% 置信区间）"); ax.grid(axis="y", visible=False)
sp.save(fig, OUT / "ch2-nlsy-cond")
print("done")

# 4. 相对对数似然（2.4.2.4 节）：n = 50 与 n = 1000 画在同一纵轴上
fig, ax = plt.subplots(figsize=(5.2, 2.5))
pp = np.linspace(0.4, 0.8, 800)
for nb, ng, c, lab in [(30, 20, sp.ORANGE, "50 个孩子（30 男 20 女）"), (600, 400, sp.BLUE, "1000 个孩子（600 男 400 女）")]:
    ll = nb * np.log(pp) + ng * np.log(1 - pp); ll -= ll.max()
    ax.plot(pp, ll, color=c, label=lab)
ax.axvline(0.6, color=sp.INK2, ls="--", lw=0.8)
ax.set_ylim(-10, 0.5); ax.set_xlim(0.4, 0.8)
ax.set_xlabel("$p_B$"); ax.set_ylabel("对数似然减去其最大值")
ax.legend(loc="lower right", fontsize=7.5)
sp.save(fig, OUT / "ch2-rel-loglik")

# 5. 概率函数与似然（2.4.4 节，用书中掷硬币 5 次的例子）
from matplotlib import cm
n = 5; ys = np.arange(n + 1); ph = np.linspace(0, 1, 201)
P = stats.binom.pmf(ys[None, :], n, ph[:, None])
fig = plt.figure(figsize=(6.6, 2.55))
a0 = fig.add_axes([0.06, 0.17, 0.27, 0.68]); a1 = fig.add_axes([0.43, 0.17, 0.24, 0.68]); a2 = fig.add_axes([0.75, 0.17, 0.24, 0.68])
im = a0.imshow(P, origin="lower", aspect="auto", extent=[-0.5, n + 0.5, 0, 1], cmap="viridis", interpolation="nearest")
a0.axhline(0.25, color=sp.SKY, lw=1.6); a0.axvline(3, color=sp.ORANGE, lw=1.6)
a0.set_xticks(ys); a0.set_xlabel("正面次数 $y$（数据）"); a0.set_ylabel("$p_H$（参数）"); a0.grid(False)
a0.set_title("（a）$P(Y=y)$，颜色越亮越大", fontweight="normal")
a0.text(5.4, 0.29, "横切", color=sp.SKY, ha="right", fontsize=7.5); a0.text(3.1, 0.9, "竖切", color=sp.ORANGE, fontsize=7.5)
pm = stats.binom.pmf(ys, n, 0.25)
a1.bar(ys, pm, color=[sp.ORANGE if k == 3 else sp.SKY for k in ys], width=0.6)
a1.set_xticks(ys); a1.set_xlabel("$y$"); a1.set_title("（b）横切：固定 $p_H=0.25$\n概率函数，各柱之和 = 1", fontweight="normal")
a1.text(3, pm[3] + 0.02, f"{pm[3]:.3f}", ha="center", fontsize=7)
L = stats.binom.pmf(3, n, ph)
a2.plot(ph, L, color=sp.ORANGE); a2.fill_between(ph, L, color=sp.ORANGE, alpha=0.15, lw=0)
for q in (0.3, 0.6):
    a2.plot(q, stats.binom.pmf(3, n, q), "o", color=sp.ORANGE, ms=3.5)
    a2.text(q, stats.binom.pmf(3, n, q) + 0.025, f"$p_H$={q}", ha="center", fontsize=7)
a2.text(0.5, 0.07, "曲线下面积 = 1/6\n不是 1", fontsize=7.5, color=sp.INK2, ha="center")
a2.set_ylim(0, 0.42); a2.set_xlabel("$p_H$"); a2.set_title("（c）竖切：固定数据（3 正 2 反）\n似然，是 $p_H$ 的函数", fontweight="normal")
sp.save(fig, OUT / "ch2-prob-vs-lik")
print("done2")
