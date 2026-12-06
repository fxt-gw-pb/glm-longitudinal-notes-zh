"""第 5 章补充图。运行：python3 code/supfig_ch5.py（在任意目录均可）"""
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

# ---------------------------------------------------------------------------
# 1. “杠杆”：var(U) = I，而 var(b) = 1/I（5.4 节，式 (5.5)–(5.6)）
#    用 5.2.1 节的正态例子：sigma = 1，真值 mu0 = 0，U(mu) = (N/sigma^2)(ybar - mu) 正好是直线
# ---------------------------------------------------------------------------
rng = np.random.default_rng(5)
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
xlo, xhi, ylo, yhi = -1.6, 1.6, -11, 11
for ax, N in zip(axes, [4, 16]):
    I = N  # sigma = 1
    ybar = rng.normal(0, 1 / np.sqrt(N), 12)
    ybar[0] = 1.2 / np.sqrt(N)   # 突出显示的一个样本：样本均值比真值高 1.2 个标准误
    mu = np.linspace(xlo, xhi, 2)
    for k, yb in enumerate(ybar):
        hl = k == 0
        ax.plot(mu, I * (yb - mu), color=sp.BLUE if hl else sp.CONTEXT, lw=1.2 if hl else 0.6, zorder=3 if hl else 1)
        ax.plot(0, I * yb, "o", color=sp.BLUE, ms=2.6, zorder=4)
        ax.plot(yb, 0, "o", color=sp.VERMILLION, ms=2.6, zorder=4)
        if hl:  # 直角三角形：竖边 = U(mu0)，横边 = b - mu0 = U/I
            ax.plot([0, 0], [0, I * yb], color=sp.BLUE, lw=2.2, alpha=0.5, solid_capstyle="butt")
            ax.plot([0, yb], [0, 0], color=sp.VERMILLION, lw=2.2, alpha=0.6, solid_capstyle="butt")
    ax.axhline(0, color=sp.INK2, lw=0.6)
    ax.axvline(0, color=sp.INK2, lw=0.6, ls=":")
    # 左边缘：U(mu0) ~ N(0, I)；下边缘：b ~ N(mu0, 1/I)
    u = np.linspace(ylo, yhi, 300)
    ax.fill_betweenx(u, xlo, xlo + 0.9 * np.sqrt(I) * stats.norm.pdf(u, 0, np.sqrt(I)), color=sp.SKY, alpha=0.45, lw=0)
    m = np.linspace(xlo, xhi, 300)
    ax.fill_between(m, ylo, ylo + 4.5 / np.sqrt(I) * stats.norm.pdf(m, 0, 1 / np.sqrt(I)), color=sp.ORANGE, alpha=0.4, lw=0)
    ax.text(-1.25, -6.0, rf"左边缘：$U(\mu_0)$ 的分布" + "\n" + rf"标准差 $\sqrt{{\mathfrak{{I}}}}={np.sqrt(I):.0f}$",
            fontsize=7, color=sp.BLUE, va="center")
    ax.text(xhi - 0.05, yhi - 0.4, rf"下边缘：$\hat\mu$ 的分布" + "\n" + rf"标准差 $1/\sqrt{{\mathfrak{{I}}}}={1 / np.sqrt(I):.2f}$",
            fontsize=7, color=sp.VERMILLION, ha="right", va="top")
    ax.set_title(rf"（{'a' if N == 4 else 'b'}）$N={N}$：$\mathfrak{{I}}=N/\sigma^2={I}$，直线斜率 $-{I}$", fontsize=8)
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
    ax.set_xlabel(r"$\mu$（真值 $\mu_0=0$，$\sigma=1$）")
axes[0].set_ylabel(r"得分 $U(\mu)$")
fig.tight_layout()
sp.save(fig, OUT / "ch5-lever")

# ---------------------------------------------------------------------------
# 2. 例 4.4（表 4.3）：Wald 椭圆与真实的似然比区域（5.4 节式 (5.7)，5.6 节）
# ---------------------------------------------------------------------------
x = np.array([-1, -1, 0, 0, 0, 0, 1, 1, 1.]); yy = np.array([2, 3, 6, 7, 8, 9, 10, 12, 15.])
X = np.c_[np.ones(9), x]
b = np.array([7.45163, 4.93530]); muh = X @ b
Ib = X.T @ np.diag(1 / muh) @ X                     # 等于表 4.4 中 I^{-1} 的逆
lb = np.sum(yy * np.log(muh) - muh)
B1, B2 = np.meshgrid(np.linspace(2.5, 12.5, 501), np.linspace(0.5, 10, 501))
ok = (B1 - B2 > 0) & (B1 + B2 > 0) & (B1 > 0)
L = np.full(B1.shape, np.nan)
for xi, yi in zip(x, yy):
    m = np.where(ok, B1 + B2 * xi, 1.0)
    L = np.nan_to_num(L) + yi * np.log(m) - m
L[~ok] = np.nan
LR = 2 * (lb - L)
d1, d2 = B1 - b[0], B2 - b[1]
WD = Ib[0, 0] * d1 ** 2 + 2 * Ib[0, 1] * d1 * d2 + Ib[1, 1] * d2 ** 2
c95 = stats.chi2.ppf(0.95, 2)
fig, ax = plt.subplots(figsize=(4.4, 3.4))
ax.fill_between([2.5, 10], [2.5, 10], 10, color=sp.CONTEXT, alpha=0.35, lw=0)
ax.text(3.0, 8.6, "此区域 $\\beta_1\\leq\\beta_2$：\n$x=-1$ 处 $\\mu\\leq 0$，不可取", fontsize=7, color=sp.INK2)
ax.contour(B1, B2, LR, levels=[c95], colors=[sp.BLUE], linewidths=1.4)
ax.contour(B1, B2, WD, levels=[c95], colors=[sp.ORANGE], linewidths=1.2, linestyles="--")
ax.plot(*b, "o", color=sp.INK, ms=4)
ax.annotate(r"$\mathbf{b}=(7.452,\ 4.935)$", tuple(b), xytext=(8, -12), textcoords="offset points", fontsize=7)
ax.plot([], [], color=sp.BLUE, lw=1.4, label=r"似然比：$2[l(\mathbf{b})-l(\boldsymbol{\beta})]=5.99$")
ax.plot([], [], color=sp.ORANGE, lw=1.2, ls="--", label=r"Wald：$(\mathbf{b}-\boldsymbol{\beta})^{\mathrm{T}}\mathfrak{I}(\mathbf{b}-\boldsymbol{\beta})=5.99$")
ax.legend(fontsize=7, loc="lower right")
ax.set_xlabel(r"$\beta_1$（截距）"); ax.set_ylabel(r"$\beta_2$（斜率）")
ax.set_xlim(2.5, 12.5); ax.set_ylim(0.5, 10)
fig.tight_layout()
sp.save(fig, OUT / "ch5-wald-lr")

# ---------------------------------------------------------------------------
# 3. 偏差的抽样分布：按例 4.4 的设计重复抽样（5.6.3 节，表 5.1）
# ---------------------------------------------------------------------------
def deviance(yv, mh):
    t = np.where(yv > 0, yv * np.log(np.where(yv > 0, yv, 1) / mh), 0.0)
    return 2 * np.sum(t - (yv - mh))

def fit_identity(yv):
    bb = b.copy()
    for _ in range(100):
        m = X @ bb
        if np.any(m <= 0):
            return None
        try:
            nb = np.linalg.solve(X.T @ np.diag(1 / m) @ X, X.T @ np.diag(1 / m) @ yv)
        except np.linalg.LinAlgError:
            return None
        if np.max(np.abs(nb - bb)) < 1e-10:
            bb = nb; break
        bb = nb
    return bb if np.all(X @ bb > 0) else None

rng = np.random.default_rng(1)
sims = {}
for key, truth in [("line", X @ b), ("bent", X @ b + 5 * x ** 2)]:
    D = []
    for _ in range(4000):
        yv = rng.poisson(truth).astype(float)
        bb = fit_identity(yv)
        if bb is not None:
            D.append(deviance(yv, X @ bb))
    sims[key] = np.array(D)
print("devsim:", {k: (len(v), round(v.mean(), 2), round((v < 1.8947).mean(), 3), round((v > stats.chi2.ppf(0.95, 7)).mean(), 3)) for k, v in sims.items()})
D_obs = deviance(yy, muh)
g = np.linspace(0.01, 32, 400)
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
for ax, key, col, title in [
        (axes[0], "line", sp.BLUE, "（a）真实均值在一条直线上（2.52，7.45，12.39）"),
        (axes[1], "bent", sp.VERMILLION, "（b）真实均值不在直线上（7.52，7.45，17.39）")]:
    ax.hist(sims[key], bins=np.arange(0, 33, 1), density=True, color=col, alpha=0.35, lw=0, label="模拟的 $D$（4000 次）")
    ax.plot(g, stats.chi2.pdf(g, 7), color=sp.INK, lw=1.2, label=r"$\chi^2(7)$ 的密度")
    ax.axvline(stats.chi2.ppf(0.95, 7), color=sp.INK2, lw=0.7, ls=":")
    ax.text(stats.chi2.ppf(0.95, 7) + 0.4, 0.105, "上 5% 点\n14.07", fontsize=6.5, color=sp.INK2, va="top")
    ax.text(0.97, 0.97, f"模拟 $D$ 的均值 {sims[key].mean():.1f}", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=col)
    ax.set_title(title, fontsize=7.5); ax.set_xlabel("偏差 $D$"); ax.set_xlim(0, 32)
axes[0].axvline(D_obs, color=sp.GREEN, lw=1.3)
axes[0].annotate(f"表 5.1 的数据：$D={D_obs:.4f}$", (D_obs, 0.015), xytext=(16, 0.03), fontsize=7, color=sp.GREEN, va="center",
                 arrowprops=dict(arrowstyle="->", color=sp.GREEN, lw=0.8))
axes[0].set_ylabel("密度"); axes[0].legend(fontsize=6.5, loc="center right")
fig.tight_layout()
sp.save(fig, OUT / "ch5-devsim")

# ---------------------------------------------------------------------------
# 4. 三种检验在同一条对数似然上量的是什么（5.7 节）：表 4.1，Weibull，lambda = 2
# ---------------------------------------------------------------------------
y = np.array([1051, 1337, 1389, 1921, 1942, 2322, 3629, 4006, 4012, 4063, 4921, 5445, 5620, 5817,
              5905, 5956, 6068, 6121, 6473, 7501, 7886, 8108, 8546, 8666, 8831, 9106, 9711, 9806,
              10205, 10396, 10861, 11026, 11214, 11362, 11604, 11608, 11745, 11762, 11895, 12044,
              13520, 13670, 14110, 14496, 15395, 16179, 17092, 17568, 17568], float)
Nw, lam = len(y), 2.0
S2 = (y ** 2).sum()
lw = lambda t: np.sum((lam - 1) * np.log(y) + np.log(lam) - lam * np.log(t) - (y / t) ** lam)
Uw = lambda t: -2 * Nw / t + 2 * S2 / t ** 3
Iw = lambda t: lam ** 2 * Nw / t ** 2
thh = np.sqrt(S2 / Nw); t0 = 8000.0
LRs = 2 * (lw(thh) - lw(t0)); Ws = (thh - t0) ** 2 * Iw(thh); Ss = Uw(t0) ** 2 / Iw(t0)
print(f"trinity at {t0:.0f}: LR {LRs:.2f}  Wald {Ws:.2f}  score {Ss:.2f}")
tt = np.linspace(6800, 12600, 400)
rel = np.array([lw(t) for t in tt]) - lw(thh)
fig, ax = plt.subplots(figsize=(5.6, 3.2))
ax.plot(tt, rel, color=sp.INK, lw=1.5, label=r"$l(\theta)-l(\hat\theta)$（表 4.1 的数据）")
ax.plot(tt, -0.5 * Iw(thh) * (tt - thh) ** 2, color=sp.ORANGE, lw=1.1, ls="--",
        label=r"峰顶处同样弯曲的抛物线 $-\frac{1}{2}\mathfrak{I}(\hat\theta)(\theta-\hat\theta)^2$")
r0 = lw(t0) - lw(thh)
# 似然比：竖直落差
ax.plot([t0, thh], [0, 0], color=sp.CONTEXT, lw=0.6, ls=":")
ax.annotate("", xy=(t0, r0), xytext=(t0, 0), arrowprops=dict(arrowstyle="<->", color=sp.BLUE, lw=1.2))
ax.text(t0 - 60, r0 / 2, "似然比：\n落差的 2 倍", color=sp.BLUE, fontsize=7, ha="right", va="center")
# Wald：水平距离，按峰顶弯曲程度换算
yw = -0.5 * Iw(thh) * (t0 - thh) ** 2
ax.annotate("", xy=(t0, yw - 0.45), xytext=(thh, yw - 0.45), arrowprops=dict(arrowstyle="<->", color=sp.ORANGE, lw=1.2))
ax.text(9250, yw - 0.3, "Wald：距离 $\\hat\\theta-\\theta_0$\n按峰顶的弯曲换算", color=sp.ORANGE, fontsize=7, ha="center", va="bottom")
# 得分：theta0 处的坡度
seg = np.array([t0 - 700, t0 + 700])
ax.plot(seg, r0 + Uw(t0) * (seg - t0), color=sp.VERMILLION, lw=1.3)
ax.annotate("得分：$\\theta_0$ 处切线的\n坡度 $U(\\theta_0)$", xy=(8550, r0 + Uw(t0) * 550), xytext=(7900, -0.25),
            color=sp.VERMILLION, fontsize=7, va="top", ha="right",
            arrowprops=dict(arrowstyle="->", color=sp.VERMILLION, lw=0.7))
ax.plot(t0, r0, "o", color=sp.INK, ms=3.5)
ax.axvline(thh, color=sp.CONTEXT, lw=0.6, ls=":")
ax.text(thh + 60, 0.15, r"$\hat\theta=9892.2$", fontsize=7, color=sp.INK2, va="bottom")
ax.text(t0 + 60, -9.3, r"$\theta_0=8000$", fontsize=7, color=sp.INK2)
ax.text(12550, -4.0,
        rf"检验 $\mathrm{{H}}_0\colon\theta=8000$" + "\n"
        rf"似然比 $2[l(\hat\theta)-l(\theta_0)]={LRs:.2f}$" + "\n"
        rf"Wald $(\hat\theta-\theta_0)^2\mathfrak{{I}}(\hat\theta)={Ws:.2f}$" + "\n"
        rf"得分 $U(\theta_0)^2/\mathfrak{{I}}(\theta_0)={Ss:.2f}$" + "\n"
        r"$\chi^2(1)$ 的上 5% 点：3.84",
        fontsize=7, ha="right", va="top", linespacing=1.5,
        bbox=dict(boxstyle="square,pad=0.4", fc="white", ec=sp.CONTEXT, lw=0.6))
ax.set_xlim(6800, 12600); ax.set_ylim(-9.6, 0.9)
ax.set_xlabel(r"$\theta$"); ax.set_ylabel(r"$l(\theta)-l(\hat\theta)$")
ax.legend(fontsize=6.8, loc="lower right")
fig.tight_layout()
sp.save(fig, OUT / "ch5-trinity")
