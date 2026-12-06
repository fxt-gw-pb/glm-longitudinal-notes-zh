"""第 3 章补充图。运行：python3 code/supfig_ch3.py（在任意目录均可）"""
import sys
from pathlib import Path
import numpy as np
from scipy.special import gammaln
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"

# 1. 得分统计量 U 是随机变量：重复抽样（模拟数据，Poisson，theta0 = 5）
rng = np.random.default_rng(20261202)
th0, K = 5.0, 25
t = np.linspace(3.0, 7.0, 300)
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
for ax, N in zip(axes, (8, 40)):
    I = N / th0
    Us, mles = [], []
    for k in range(K):
        y = rng.poisson(th0, N); S = y.sum()
        l = lambda th: S * np.log(th) - N * th - gammaln(y + 1).sum()
        ax.plot(t, l(t) - l(th0), color=sp.CONTEXT, lw=0.6, alpha=0.7)
        U = S / th0 - N                                   # U = sum(y)/theta - N
        Us.append(U); mles.append(S / N)
        dx = 0.35
        ax.plot([th0 - dx, th0 + dx], [-U * dx, U * dx], color=sp.BLUE, lw=0.8, alpha=0.8)
    Us = np.array(Us)
    ax.plot(mles, np.full(K, 3.3), "|", color=sp.VERMILLION, ms=7, mew=1.0)
    ax.text(6.95, 2.55, r"各样本的 $\hat\theta$", fontsize=7, color=sp.VERMILLION, va="center", ha="right")
    ax.axvline(th0, color=sp.INK2, lw=0.6, ls=":")
    ax.set_ylim(-11, 4); ax.set_xlim(3, 7)
    ax.set_title(rf"（{'a' if N == 8 else 'b'}）$N={N}$，$\mathfrak{{I}}=N/\theta_0={I:g}$", fontweight="normal", fontsize=8.5)
    ax.text(3.08, -10.3, rf"25 个样本的 $U$：均值 {Us.mean():.2f}，" + "\n" + rf"标准差 {Us.std(ddof=1):.2f}（$\sqrt{{\mathfrak{{I}}}}={np.sqrt(I):.2f}$）",
            fontsize=7, color=sp.BLUE, va="bottom")
    ax.set_xlabel(r"$\theta$（真值 $\theta_0=5$）")
    print(N, round(Us.mean(), 3), round(Us.std(ddof=1), 3), round(np.sqrt(I), 3), round(np.std(mles, ddof=1), 3), round(np.sqrt(1 / I), 3))
axes[0].set_ylabel(r"$l(\theta)-l(\theta_0)$")
fig.tight_layout()
sp.save(fig, OUT / "ch3-score")

# 2. 表 3.2：原尺度上的死亡率与各年龄组人数（不作拟合）
ages = ["30–34", "35–39", "40–44", "45–49", "50–54", "55–59", "60–64", "65–69"]
deaths = np.array([1, 5, 5, 12, 25, 38, 54, 65]); pop = np.array([17742, 16554, 16059, 13083, 10784, 9645, 10706, 9933])
rate = deaths / pop * 1e5
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.6))
i = np.arange(1, 9)
a1.plot(i, rate, "o", color=sp.BLUE, ms=4.5)
a1.set_ylabel("每 10 万男性每年死亡数"); a1.set_title("（a）死亡率，原尺度", fontweight="normal", fontsize=8.5)
a2.bar(i, pop / 1000, color=sp.SKY, width=0.6)
a2.set_ylabel("人数 $n_i$（千人）"); a2.set_title("（b）各年龄组人数", fontweight="normal", fontsize=8.5)
for ax in (a1, a2):
    ax.set_xticks(i); ax.set_xticklabels(ages, rotation=40, ha="right", fontsize=7); ax.set_xlabel("年龄组（岁）")
a2.grid(axis="x", visible=False)
fig.tight_layout()
sp.save(fig, OUT / "ch3-mortality")
print("done")
