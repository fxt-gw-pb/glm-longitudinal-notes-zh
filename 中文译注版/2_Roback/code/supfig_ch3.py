"""第 3 章补充图。运行：python3 code/supfig_ch3.py"""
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

# 1. 离散与连续：概率是柱高之和，还是曲线下面积（用书中 3.3.6 与 3.4.3 节的两个例子）
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.5))
y = np.arange(0, 13); pm = stats.poisson.pmf(y, 5)
a1.bar(y, pm, width=0.6, color=[sp.VERMILLION if k <= 3 else sp.SKY for k in y])
a1.set_xticks(y[::2]); a1.set_xlabel("$y$"); a1.set_ylabel("$P(Y=y)$")
a1.set_title("（a）Poisson（$\\lambda=5$）：概率 = 柱高", fontweight="normal")
a1.text(6.2, 0.15, "红柱高度之和\n$P(Y\\leq 3)=0.265$", color=sp.VERMILLION, fontsize=7.5)
x = np.linspace(13.3, 16.7, 400); f = stats.norm.pdf(x, 15, 0.5)
a2.plot(x, f, color=sp.BLUE)
xs = x[x >= 15.5]; a2.fill_between(xs, stats.norm.pdf(xs, 15, 0.5), color=sp.VERMILLION, alpha=0.6, lw=0)
a2.set_xlabel("$y$"); a2.set_ylabel("$f(y)$")
a2.set_title("（b）Normal（$\\mu=15,\\sigma=0.5$）：概率 = 面积", fontweight="normal")
a2.annotate("红色面积\n$P(Y>15.5)=0.159$", (15.75, 0.12), xytext=(15.8, 0.45), color=sp.VERMILLION, fontsize=7.5,
            arrowprops=dict(arrowstyle="->", lw=0.7, color=sp.VERMILLION))
a2.text(13.3, 0.5, "单个点 $P(Y=y)=0$\n纵轴是密度，不是概率", fontsize=7.5, color=sp.INK2)
fig.tight_layout(); sp.save(fig, OUT / "ch3-pmf-pdf")

# 2. Poisson 过程：同一串事件，数个数 → Poisson；量等待时间 → 指数 / Gamma
rng = np.random.default_rng(7)
lam, T = 1.5, 8
gaps = rng.exponential(1 / lam, 40); times = np.cumsum(gaps); times = times[times < T]
fig = plt.figure(figsize=(6.4, 3.3))
ax = fig.add_axes([0.06, 0.6, 0.9, 0.34])
ax.hlines(0, 0, T, color=sp.INK2, lw=1)
for t in times: ax.vlines(t, -0.25, 0.25, color=sp.BLUE, lw=1.6)
for k in range(T + 1): ax.vlines(k, -0.08, 0.08, color=sp.INK2, lw=0.8)
counts = np.histogram(times, bins=np.arange(T + 1))[0]
for k, c in enumerate(counts): ax.text(k + 0.5, 0.42, f"{c}", ha="center", fontsize=8, color=sp.INK)
ax.text(-0.05, 0.42, "每个单位时间内的事件数：", ha="right", fontsize=7.5, color=sp.INK)
ax.annotate("", (times[0], -0.5), (0, -0.5), arrowprops=dict(arrowstyle="<->", color=sp.VERMILLION, lw=0.9))
ax.text(times[0] / 2, -0.78, "到第 1 个事件的等待时间\n→ 指数分布", ha="center", fontsize=7.5, color=sp.VERMILLION, va="top")
ax.annotate("", (times[2], -0.5), (times[0] + 0.0, -0.5), arrowprops=dict(arrowstyle="-", color="none"))
ax.annotate("", (times[2], -1.55), (0, -1.55), arrowprops=dict(arrowstyle="<->", color=sp.GREEN, lw=0.9))
ax.text(times[2] + 0.1, -1.55, "到第 3 个事件的等待时间 → Gamma 分布（$r=3$）", fontsize=7.5, color=sp.GREEN, va="center")
ax.set_xlim(-2.9, T + 0.1); ax.set_ylim(-1.8, 0.65); ax.axis("off")
ax.text(T, -0.12, "时间", fontsize=7.5, va="top", ha="right", color=sp.INK2)
sim_counts = rng.poisson(lam, 5000); sim_wait = rng.exponential(1 / lam, 5000)
b1 = fig.add_axes([0.08, 0.1, 0.38, 0.38]); b2 = fig.add_axes([0.58, 0.1, 0.38, 0.38])
yy = np.arange(0, 8)
b1.bar(yy, [np.mean(sim_counts == k) for k in yy], width=0.6, color=sp.SKY, label="模拟 5000 个单位时间")
b1.plot(yy, stats.poisson.pmf(yy, lam), "o", color=sp.BLUE, ms=4, label="Poisson（$\\lambda=1.5$）")
b1.set_xlabel("单位时间内的事件数"); b1.set_ylabel("比例 / 概率"); b1.legend(fontsize=7)
b2.hist(sim_wait, bins=np.linspace(0, 4, 33), density=True, color=sp.SKY, label="模拟 5000 次等待")
xx = np.linspace(0, 4, 200); b2.plot(xx, stats.expon.pdf(xx, scale=1 / lam), color=sp.VERMILLION, label="指数（$\\lambda=1.5$）")
b2.set_xlabel("到第 1 个事件的等待时间"); b2.set_ylabel("密度"); b2.legend(fontsize=7)
sp.save(fig, OUT / "ch3-poisson-process")

# 3. n 大、p 小时二项分布接近 Poisson（np = 3）
fig, ax = plt.subplots(figsize=(5.2, 2.5))
y = np.arange(0, 11)
ax.bar(y, stats.poisson.pmf(y, 3), width=0.7, color=sp.SKY, label="Poisson（$\\lambda=3$）")
for n, c, m in [(6, sp.ORANGE, "s"), (15, sp.GREEN, "^"), (60, sp.VERMILLION, "o")]:
    ax.plot(y, stats.binom.pmf(y, n, 3 / n), m + "-", color=c, ms=3.5, lw=0.9, label=f"二项（$n={n},\\ p={3/n:.2g}$）")
ax.set_xticks(y); ax.set_xlabel("$y$"); ax.set_ylabel("$P(Y=y)$"); ax.legend(fontsize=7.5)
sp.save(fig, OUT / "ch3-binom-poisson")

# 4. 均值相同，负二项分布比 Poisson 更分散（均值都是 4）
fig, ax = plt.subplots(figsize=(5.2, 2.5))
y = np.arange(0, 19)
ax.bar(y, stats.poisson.pmf(y, 4), width=0.7, color=sp.SKY, label="Poisson（$\\lambda=4$）：方差 4")
ax.plot(y, stats.nbinom.pmf(y, 4, 0.5), "s-", color=sp.ORANGE, ms=3.5, lw=0.9, label="负二项（$r=4,\\ p=0.5$）：方差 8")
ax.plot(y, stats.nbinom.pmf(y, 2, 1 / 3), "o-", color=sp.VERMILLION, ms=3.5, lw=0.9, label="负二项（$r=2,\\ p=1/3$）：方差 12")
ax.axvline(4, color=sp.INK2, ls="--", lw=0.8); ax.set_ylim(0, 0.23); ax.text(4.2, 0.215, "三者均值都是 4", fontsize=7.5, color=sp.INK2)
ax.set_xticks(y[::2]); ax.set_xlabel("$y$（计数）"); ax.set_ylabel("$P(Y=y)$"); ax.legend(fontsize=7.5)
sp.save(fig, OUT / "ch3-nb-poisson")
print("done")
