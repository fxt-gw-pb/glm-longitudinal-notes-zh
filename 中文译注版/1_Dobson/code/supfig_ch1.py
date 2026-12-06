"""第 1 章补充图。运行：python3 code/supfig_ch1.py（在 1_Dobson 目录或任意目录均可）"""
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

# 1. 中心与非中心卡方分布（1.4.2 节第 4 项）
n = 5
x = np.linspace(0.01, 32, 600)
fig, ax = plt.subplots(figsize=(5.2, 2.6))
for lam, c in [(0, sp.BLUE), (3, sp.ORANGE), (8, sp.VERMILLION)]:
    y = stats.chi2.pdf(x, n) if lam == 0 else stats.ncx2.pdf(x, n, lam)
    lab = r"$\lambda=0$（中心卡方 $\chi^2(5)$）" if lam == 0 else rf"$\lambda={lam}$：$\chi^2(5,{lam})$"
    ax.plot(x, y, color=c, label=lab)
    ax.axvline(n + lam, color=c, ls="--", lw=0.8)
    ax.text(n + lam + 0.3, 0.152, f"均值 {n + lam}", color=c, fontsize=7.5)
ax.set_xlabel("取值"); ax.set_ylabel("概率密度"); ax.set_ylim(0, 0.165); ax.set_xlim(0, 32)
ax.legend(loc="upper right", bbox_to_anchor=(1, 0.88))
sp.save(fig, OUT / "ch1-noncentral-chisq")

# 2. 二分法逐次逼近（表 1.3）画在对数似然曲线上
theta_k = [5, 6, 5.5, 5.75, 5.625, 5.5625, 5.5313, 5.5469, 5.5391, 5.5352]
lstar = lambda t: 72 * np.log(t) - 13 * t
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
t = np.linspace(3, 8, 400)
a1.plot(t, lstar(t), color=sp.INK2)
for k, th in enumerate(theta_k[:4], 1):
    a1.plot(th, lstar(th), "o", color=sp.BLUE, ms=4)
    a1.annotate(str(k), (th, lstar(th)), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color=sp.BLUE)
a1.axvline(72 / 13, color=sp.VERMILLION, ls="--", lw=0.8)
a1.set_xlabel(r"$\theta$"); a1.set_ylabel(r"$l^*(\theta)$"); a1.set_title("（a）前 4 步", fontweight="normal")
ks = np.arange(1, 11)
a2.plot(ks, theta_k, "-o", color=sp.BLUE, ms=3.5, lw=1)
a2.axhline(72 / 13, color=sp.VERMILLION, ls="--", lw=0.8)
a2.text(10, 72 / 13 + 0.03, r"$\hat\theta=72/13\approx5.538$", color=sp.VERMILLION, fontsize=7.5, ha="right")
a2.set_xticks(ks); a2.set_xlabel("步数 $k$"); a2.set_ylabel(r"$\theta^{(k)}$")
a2.set_title("（b）逐次近似值在 $\\hat\\theta$ 两侧来回收拢", fontweight="normal")
fig.tight_layout()
sp.save(fig, OUT / "ch1-bisection")
print("done")

# 3. 式 (1.5) 的几何意义：白化变换把相关的椭圆变成独立的圆
rng = np.random.default_rng(3)
mu = np.array([2.0, 1.0]); V = np.array([[2.0, 1.2], [1.2, 1.0]])
y = rng.multivariate_normal(mu, V, 400)
w, U = np.linalg.eigh(V); Vmh = U @ np.diag(w ** -0.5) @ U.T          # V^{-1/2}
z = (y - mu) @ Vmh.T
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.9))
tt = np.linspace(0, 2 * np.pi, 300); circ = np.c_[np.cos(tt), np.sin(tt)]
Vh = U @ np.diag(w ** 0.5) @ U.T
for c, col in [(stats.chi2.ppf(0.5, 2), sp.ORANGE), (stats.chi2.ppf(0.95, 2), sp.VERMILLION)]:
    r = np.sqrt(c)
    e = mu + r * circ @ Vh.T
    a1.plot(e[:, 0], e[:, 1], color=col, lw=1.2)
    a2.plot(r * circ[:, 0], r * circ[:, 1], color=col, lw=1.2, label=f"$X^2={c:.2f}$（{'50' if c < 2 else '95'}% 分位数）")
a1.scatter(y[:, 0], y[:, 1], s=4, color=sp.BLUE, alpha=0.5, lw=0)
a2.scatter(z[:, 0], z[:, 1], s=4, color=sp.BLUE, alpha=0.5, lw=0)
a1.set_title(r"（a）$\mathbf{y}\sim\mathrm{MVN}(\boldsymbol{\mu},\mathbf{V})$：两个分量相关", fontweight="normal")
a2.set_title(r"（b）$\mathbf{z}=\mathbf{V}^{-1/2}(\mathbf{y}-\boldsymbol{\mu})$：独立的 N(0,1)", fontweight="normal")
a1.set_xlabel("$Y_1$"); a1.set_ylabel("$Y_2$"); a2.set_xlabel("$Z_1$"); a2.set_ylabel("$Z_2$")
for a in (a1, a2): a.set_aspect("equal", adjustable="datalim")
a2.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
sp.save(fig, OUT / "ch1-whitening")
print("done3")
