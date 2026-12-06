"""第 7 章补充图。运行：python3 code/supfig_ch7.py（在任意目录均可）"""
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
EG = 0.5772156649  # Euler 常数

# ---- 数据：表 7.2（甲虫）、表 7.5（花药）、表 7.9（WAIS） ----
bx = np.array([1.6907, 1.7242, 1.7552, 1.7842, 1.8113, 1.8369, 1.8610, 1.8839])
bn = np.array([59, 60, 62, 56, 63, 59, 62, 60.])
by = np.array([6, 13, 18, 28, 52, 53, 61, 60.])

LINKS = {  # 反连接（即耐受分布的分布函数）及其导数
    "logit": (lambda e: 1 / (1 + np.exp(-e)), lambda e: np.exp(-e) / (1 + np.exp(-e)) ** 2),
    "probit": (stats.norm.cdf, stats.norm.pdf),
    "cloglog": (lambda e: 1 - np.exp(-np.exp(e)), lambda e: np.exp(e - np.exp(e))),
}


def fit_binom(X, y, n, link, iters=50):
    """得分法（迭代加权最小二乘）拟合二项 GLM，返回 b 与 [I(b)]^{-1}。"""
    F, f = LINKS[link]
    b = np.zeros(X.shape[1])
    p = np.clip((y + 0.5) / (n + 1), 1e-6, 1 - 1e-6)
    eta = {"logit": np.log(p / (1 - p)), "probit": stats.norm.ppf(p), "cloglog": np.log(-np.log(1 - p))}[link]
    for _ in range(iters):
        mu = F(eta); d = f(eta)
        w = n * d ** 2 / (mu * (1 - mu))
        z = eta + (y - n * mu) / (n * d)
        b = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * z))
        eta = X @ b
    mu = F(eta); d = f(eta); w = n * d ** 2 / (mu * (1 - mu))
    return b, np.linalg.inv(X.T @ (w[:, None] * X))


def deviance(y, n, mu):
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(y > 0, y * np.log(y / (n * mu)), 0)
        t2 = np.where(n - y > 0, (n - y) * np.log((n - y) / (n - n * mu)), 0)
    return 2 * np.sum(t1 + t2)


# ---------------------------------------------------------------------------
# 1. 三种耐受分布与对应的连接（7.3 节）：均值 0、标准差 1 时比较形状
# ---------------------------------------------------------------------------
s = np.linspace(-3.6, 3.6, 400)
sig_l = np.sqrt(3) / np.pi                     # logistic 分布标准差为 1 时的尺度
c_e = np.pi / np.sqrt(6)                       # 极值分布：u = c_e * s - EG 为标准形式
dens = {
    "normal": stats.norm.pdf(s),
    "logistic": np.exp(-s / sig_l) / (sig_l * (1 + np.exp(-s / sig_l)) ** 2),
    "extreme": c_e * np.exp((c_e * s - EG) - np.exp(c_e * s - EG)),
}
cdf = {
    "normal": stats.norm.cdf(s),
    "logistic": 1 / (1 + np.exp(-s / sig_l)),
    "extreme": 1 - np.exp(-np.exp(c_e * s - EG)),
}
style = {"normal": (sp.BLUE, "-", "正态分布 → probit 连接"),
         "logistic": (sp.VERMILLION, "--", "logistic 分布 → logit 连接"),
         "extreme": (sp.GREEN, "-.", "极值分布 → 互补双对数连接")}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1, 0.8]})
for k, (c, ls, lab) in style.items():
    axes[0].plot(s, dens[k], color=c, ls=ls, label=lab)
    axes[1].plot(s, cdf[k], color=c, ls=ls)
axes[0].set_title("（a）耐受分布的密度 $f(s)$")
axes[0].set_xlabel("耐受量 $s$（已标准化：均值 0，标准差 1）")
axes[0].legend(fontsize=6.6, loc="upper left", bbox_to_anchor=(-0.02, 1.02))
axes[0].set_ylim(0, 0.75)
axes[1].set_title(r"（b）$\pi(x)=\int_{-\infty}^{x}f(s)\,ds$")
axes[1].set_xlabel("剂量 $x$（同一标准化尺度）")
axes[1].axhline(0.5, color=sp.LIGHT, lw=0.6)
# (c) 两端放大：在 pi 接近 0 处三条曲线差别明显
lo = s < -1.2
for k, (c, ls, lab) in style.items():
    axes[2].plot(s[lo], cdf[k][lo], color=c, ls=ls)
axes[2].set_title("（c）左尾放大")
axes[2].set_xlabel("剂量 $x$")
axes[2].set_ylim(0, 0.13)
fig.tight_layout()
sp.save(fig, OUT / "ch7-tolerance")

# ---------------------------------------------------------------------------
# 2. 甲虫数据：三种剂量反应模型的拟合曲线与“观测 − 拟合”（7.3.1 节，表 7.4）
# ---------------------------------------------------------------------------
X = np.c_[np.ones(8), bx]
fits = {k: fit_binom(X, by, bn, k)[0] for k in LINKS}
lab2 = {"logit": ("logistic 模型", sp.VERMILLION, "--"), "probit": ("probit 模型", sp.BLUE, "-"),
        "cloglog": ("极值模型（互补双对数）", sp.GREEN, "-.")}
xx = np.linspace(1.66, 1.91, 300)
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
for k, b in fits.items():
    nm, c, ls = lab2[k]
    D = deviance(by, bn, LINKS[k][0](X @ b))
    axes[0].plot(xx, LINKS[k][0](b[0] + b[1] * xx), color=c, ls=ls, label=f"{nm}，$D={D:.2f}$")
    off = {"logit": -0.0022, "probit": 0, "cloglog": 0.0022}[k]
    axes[1].plot(bx + off, by - bn * LINKS[k][0](X @ b), "o", color=c, ms=3.6, label=nm,
                 mfc=c if k != "probit" else "white")
axes[0].plot(bx, by / bn, "o", color=sp.INK, ms=3.4, label="观测比例 $y_i/n_i$", zorder=5)
axes[0].set_xlabel(r"剂量 $x_i$（$\log_{10}\mathrm{CS}_2$ mg/l）"); axes[0].set_ylabel("死亡比例")
axes[0].set_title("（a）拟合的剂量反应曲线")
axes[0].legend(fontsize=6.6, loc="lower right")
axes[1].axhline(0, color=sp.INK2, lw=0.6)
axes[1].set_xlabel("剂量 $x_i$"); axes[1].set_ylabel(r"观测数 $-$ 拟合数（只）")
axes[1].set_title(r"（b）$y_i-\widehat{y}_i$：哪种模型偏差有规律")
axes[1].legend(fontsize=6.6, loc="lower right")
fig.tight_layout()
sp.save(fig, OUT / "ch7-beetle-fits")

# ---------------------------------------------------------------------------
# 3. 甲虫 logistic 模型：对数似然等高线与表 7.3 的迭代路径（7.3.1 节）
# ---------------------------------------------------------------------------
def loglik(b1, b2):
    eta = b1[..., None] + b2[..., None] * bx
    return np.sum(by * eta - bn * np.log1p(np.exp(eta)), axis=-1)


path = [(0, 0)]
b = np.zeros(2)
for m in range(6):
    p = 1 / (1 + np.exp(-(X @ b)))
    I = X.T @ ((bn * p * (1 - p))[:, None] * X); U = X.T @ (by - bn * p)
    b = np.linalg.solve(I, I @ b + U); path.append(tuple(b))
path = np.array(path)
bh = path[-1]
p = 1 / (1 + np.exp(-(X @ bh))); V = np.linalg.inv(X.T @ ((bn * p * (1 - p))[:, None] * X))
B1, B2 = np.meshgrid(np.linspace(-75, 8, 500), np.linspace(-5, 43, 500))
L = loglik(B1, B2)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
lev = [-1500, -1000, -600, -400, -300, -240, -200, -190]
cs = ax.contour(B1, B2, L, levels=lev, colors=[sp.CONTEXT], linewidths=0.6, linestyles="solid")
ax.clabel(cs, levels=[-1000, -400, -240], fontsize=5.5, fmt="%d")
ax.plot(path[:, 0], path[:, 1], "-o", color=sp.BLUE, ms=3, lw=1)
for i, t in [(0, "初值"), (1, "第 1 次"), (2, "第 2 次"), (6, "第 6 次")]:
    ax.annotate(t, path[i], xytext=(5, -9) if i != 6 else (-34, 6), textcoords="offset points", fontsize=6.5, color=sp.BLUE)
ax.set_xlabel(r"$\beta_1$"); ax.set_ylabel(r"$\beta_2$")
ax.set_title("对数似然（不含常数项）的等高线与迭代路径")
r = V[0, 1] / np.sqrt(V[0, 0] * V[1, 1])
ax.text(0.97, 0.97, rf"山脊方向：$\beta_1+{np.mean(bx):.2f}\,\beta_2\approx$ 常数" + "\n" + rf"$b_1$ 与 $b_2$ 的相关系数 $={r:.4f}$",
        transform=ax.transAxes, fontsize=6.8, va="top", ha="right")
fig.tight_layout()
sp.save(fig, OUT / "ch7-beetle-ridge")

# ---------------------------------------------------------------------------
# 4. 胚性花药：logit 尺度上的模型 1、2、3（7.4.1 节，表 7.6）
# ---------------------------------------------------------------------------
ax_ = np.log([40, 150, 350.])
ay = np.array([[55, 52, 57], [55, 50, 50.]]); an = np.array([[102, 99, 108], [76, 81, 90.]])
emp = np.log(ay / (an - ay))
est = {1: dict(a=(0.234, 0.234 + 1.977), b=(-0.023, -0.023 - 0.319), D="0.028", k=4),
       2: dict(a=(0.877, 0.877 + 0.407), b=(-0.155, -0.155), D="2.619", k=3),
       3: dict(a=(1.021, 1.021), b=(-0.148, -0.148), D="8.092", k=2)}
desc = {1: "截距、斜率都不同", 2: "截距不同、斜率相同", 3: "截距、斜率都相同"}
xx = np.linspace(3.5, 6.05, 50)
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
for ax, m in zip(axes, [1, 2, 3]):
    e = est[m]
    for j, (c, mk, nm) in enumerate([(sp.BLUE, "D", "对照"), (sp.VERMILLION, "o", "处理")]):
        ax.plot(ax_, emp[j], mk, color=c, ms=4, mfc="white" if j == 0 else c, label=f"{nm}（观测）")
        ax.plot(xx, e["a"][j] + e["b"][j] * xx, color=c if m != 3 else sp.INK2, lw=1.2,
                ls="-" if j == 1 or m == 3 else "--")
    ax.set_title(f"（{'abc'[m - 1]}）模型 {m}：{desc[m]}" + "\n" + f"{e['k']} 个参数，$D_{m}={e['D']}$", fontsize=8)
    ax.set_xlabel(r"$x_k=\log_e$（离心力）")
axes[0].set_ylabel(r"$\log[p/(1-p)]$")
axes[0].legend(fontsize=6.5, loc="lower left")
fig.tight_layout()
sp.save(fig, OUT / "ch7-anthers-models")

# ---------------------------------------------------------------------------
# 5. 比值比与患病率比（7.9 节）：（a）风险正方形（Gemini 的点子）；（b）OR 固定时 PR 随 pi0 变
# ---------------------------------------------------------------------------
p0 = np.linspace(0.0005, 0.9995, 800)
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.2), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axes[0]
ax.plot([0, 1], [0, 1], color=sp.INK2, lw=0.7)
ax.fill_between([0, 0.1], 0, 0.1, color=sp.GRID, lw=0)
for OR in [1.490, 4, 16]:
    ax.plot(p0, OR * p0 / (1 - p0 + OR * p0), color=sp.BLUE, lw=1.1)
for PR in [1.182, 2, 4]:
    q = np.linspace(0, 1 / PR, 50); ax.plot(q, PR * q, color=sp.ORANGE, lw=1.1, ls="--")
bb = dict(boxstyle="square,pad=0.08", fc="white", ec="none")
for OR, x0 in [(16, 0.07), (4, 0.42), (1.490, 0.74)]:
    ax.text(x0, OR * x0 / (1 - x0 + OR * x0), f"OR={OR:g}", fontsize=6.3, color=sp.BLUE, ha="center", va="center", bbox=bb)
for PR in [4, 2, 1.182]:
    ax.text(1 / PR, 1.015, f"PR={PR:g}", fontsize=6.3, color=sp.ORANGE, ha="center", va="bottom")
ax.plot(0.2, 0.8, "o", color=sp.INK, ms=4); ax.annotate("(0.2, 0.8)", (0.2, 0.8), xytext=(-36, 5), textcoords="offset points", fontsize=6.5)
a0, a1 = 164 / 309, 155 / 247
ax.plot(a0, a1, "s", color=sp.INK, ms=3.6); ax.annotate("表 7.12", (a0, a1), xytext=(6, -10), textcoords="offset points", fontsize=6.5)
ax.text(0.012, 0.115, "罕见区", fontsize=6, color=sp.INK2)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
ax.set_xlabel(r"对照组的概率 $\pi_0$"); ax.set_ylabel(r"处理（暴露）组的概率 $\pi_1$")
ax.set_title("（a）实线：等 OR；虚线：等 PR", fontsize=8, pad=12)
ax = axes[1]
for OR, c, ls in [(1.490, sp.BLUE, "-"), (16, sp.VERMILLION, "-")]:
    p1 = OR * p0 / (1 - p0 + OR * p0)
    ax.plot(p0, p1 / p0, color=c, ls=ls)
    ax.text(0.015, OR * 1.06, f"OR={OR:g} 时的 PR", fontsize=6.6, color=c, va="bottom")
ax.set_yscale("log"); ax.set_yticks([1, 1.182, 1.49, 2, 4, 8, 16]); ax.set_yticklabels(["1", "1.182", "1.49", "2", "4", "8", "16"])
ax.minorticks_off()
ax.plot(a0, 1.182, "s", color=sp.INK, ms=3.6); ax.plot(0.2, 4, "o", color=sp.INK, ms=4)
ax.annotate(r"$\pi_0=0.531$：PR$=1.182$", (a0, 1.182), xytext=(8, 5), textcoords="offset points", fontsize=6.6)
ax.annotate(r"$\pi_0=0.2$：PR$=4$", (0.2, 4), xytext=(8, 4), textcoords="offset points", fontsize=6.6)
ax.set_xlim(0, 1); ax.set_ylim(0.95, 22)
ax.set_xlabel(r"对照组的概率 $\pi_0$"); ax.set_ylabel(r"PR $=\pi_1/\pi_0$（对数刻度）")
ax.set_title("（b）OR 不变时，PR 随 $\\pi_0$ 增大而缩小", fontsize=8)
fig.tight_layout()
sp.save(fig, OUT / "ch7-or-pr")

# ---------------------------------------------------------------------------
# 6. Aranda-Ordaz 连接族（7.7 节）：（a）alpha 从 1 变到 0；（b）甲虫数据上偏差随 alpha 的变化（Gemini 的点子）
# ---------------------------------------------------------------------------
def fit_ao(alpha, iters=200):
    """用连接 g(pi, alpha) 拟合甲虫数据，返回偏差 D。"""
    F = lambda e: 1 - (1 + alpha * np.exp(e)) ** (-1 / alpha)
    dF = lambda e: np.exp(e) * (1 + alpha * np.exp(e)) ** (-1 / alpha - 1)
    pr = np.clip((by + 0.5) / (bn + 1), 1e-4, 1 - 1e-4)
    eta = np.log(((1 - pr) ** (-alpha) - 1) / alpha)
    for _ in range(iters):
        mu = F(eta); d = dF(eta)
        w = bn * d ** 2 / (mu * (1 - mu)); z = eta + (by - bn * mu) / (bn * d)
        b = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * z))
        eta_new = X @ b
        if np.max(np.abs(eta_new - eta)) < 1e-10:
            eta = eta_new; break
        eta = 0.5 * eta + 0.5 * eta_new
    return deviance(by, bn, F(eta))


pp = np.linspace(0.005, 0.995, 400)
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
ax = axes[0]
alphas = [1, 0.5, 0.25, 0.1, 1e-6]
cols = sp.ordinal(len(alphas), light=0.72, dark=0.05)
for a_, c in zip(alphas, cols[::-1]):
    g = np.log(((1 - pp) ** (-a_) - 1) / a_)
    nm = {1: r"$\alpha=1$：logit", 1e-6: r"$\alpha\to 0$：互补双对数"}.get(a_, rf"$\alpha={a_}$")
    ax.plot(pp, g, color=c, lw=1.5 if a_ in (1, 1e-6) else 1.0, label=nm)
ax.set_xlabel(r"$\pi$"); ax.set_ylabel(r"$g(\pi,\alpha)$")
ax.set_ylim(-5.5, 5.5)
ax.legend(fontsize=6.6, loc="upper left")
ax.set_title(r"（a）连接函数族 $g(\pi,\alpha)$", fontsize=8)
ax = axes[1]
ag = np.r_[np.linspace(0.005, 0.1, 20), np.linspace(0.12, 2.0, 48)]
Dg = np.array([fit_ao(a) for a in ag])
ax.plot(ag, Dg, color=sp.BLUE)
ax.plot(1, fit_ao(1.0), "o", color=sp.VERMILLION, ms=4)
ax.annotate(rf"$\alpha=1$（logit）：$D={fit_ao(1.0):.2f}$", (1, fit_ao(1.0)), xytext=(6, -12), textcoords="offset points", fontsize=6.6)
ax.plot(0.005, Dg[0], "o", color=sp.GREEN, ms=4)
ax.annotate(rf"$\alpha\to 0$（互补双对数）：$D\approx{Dg[0]:.2f}$", (0.005, Dg[0]), xytext=(8, 4), textcoords="offset points", fontsize=6.6)
ax.set_xlabel(r"$\alpha$"); ax.set_ylabel("偏差 $D$")
ax.set_title("（b）甲虫数据：偏差随 $\\alpha$ 的变化", fontsize=8)
fig.tight_layout()
sp.save(fig, OUT / "ch7-aranda")
print("alpha profile: D(0.005) = %.3f, D(1) = %.3f, min at alpha = %.3f" % (Dg[0], fit_ao(1.0), ag[np.argmin(Dg)]))

# ---------------------------------------------------------------------------
# 7. 老年痴呆与 WAIS：二分类数据与分组数据的偏差残差（7.6、7.8 节；Gemini 的点子）
# ---------------------------------------------------------------------------
wx = np.array([9, 13, 6, 8, 10, 4, 14, 8, 11, 7, 9, 7, 5, 14, 13, 16, 10, 12, 11, 14, 15, 18, 7, 16, 9, 9, 11,
               13, 15, 13, 10, 11, 6, 17, 14, 19, 9, 11, 14, 10, 16, 10, 16, 14, 13, 13, 9, 15, 10, 11, 12, 4, 14, 20.])
ws = np.array([1] * 11 + [1, 1, 1] + [0] * 8 + [0] * 11 + [0] * 11 + [0] * 10, dtype=float)
Xw = np.c_[np.ones(54), wx]
bw, _ = fit_binom(Xw, ws, np.ones(54), "logit")
pw = 1 / (1 + np.exp(-(Xw @ bw)))
dw = np.where(ws == 1, np.sqrt(-2 * np.log(pw)), -np.sqrt(-2 * np.log(1 - pw)))
gx = np.arange(4, 21)
gn = np.array([np.sum(wx == v) for v in gx]); gy = np.array([np.sum(ws[wx == v]) for v in gx])
pg = 1 / (1 + np.exp(-(bw[0] + bw[1] * gx)))
with np.errstate(divide="ignore", invalid="ignore"):
    t1 = np.where(gy > 0, gy * np.log(gy / (gn * pg)), 0)
    t2 = np.where(gn - gy > 0, (gn - gy) * np.log((gn - gy) / (gn - gn * pg)), 0)
dg = np.sign(gy - gn * pg) * np.sqrt(2 * (t1 + t2))
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), sharey=True)
xx = np.linspace(3.5, 20.5, 200); pc = 1 / (1 + np.exp(-(bw[0] + bw[1] * xx)))
for ax in axes:
    ax.axhline(0, color=sp.INK2, lw=0.6)
    for h in (-2, 2):
        ax.axhline(h, color=sp.LIGHT, lw=0.6, ls="--")
ax = axes[0]
ax.plot(xx, np.sqrt(-2 * np.log(pc)), color=sp.LIGHT, lw=0.8)
ax.plot(xx, -np.sqrt(-2 * np.log(1 - pc)), color=sp.LIGHT, lw=0.8)
for v, sv in set(zip(wx, ws)):
    k = np.sum((wx == v) & (ws == sv)); d = dw[(wx == v) & (ws == sv)][0]
    ax.scatter(v, d, s=10 + 9 * k, color=sp.VERMILLION if sv == 1 else sp.BLUE, alpha=0.85, lw=0)
ax.text(19.8, 2.35, "有症状（$s=1$）", fontsize=6.6, color=sp.VERMILLION, ha="right")
ax.text(19.8, -1.0, "无症状（$s=0$）", fontsize=6.6, color=sp.BLUE, ha="right")
ax.set_title("（a）未分组：54 个人，残差排成两条轨道", fontsize=8)
ax.set_xlabel("WAIS 得分 $x$"); ax.set_ylabel("偏差残差")
ax = axes[1]
ax.scatter(gx, dg, s=12 * gn, color=sp.BLUE, alpha=0.8, lw=0)
for v, d, n_ in zip(gx, dg, gn):
    if v in (8, 14):
        ax.annotate(f"$x={v}$（{int(gy[gx == v][0])}/{n_}）", (v, d), xytext=(6, 4), textcoords="offset points", fontsize=6.4)
ax.set_title("（b）按 $x$ 分组：17 种协变量模式（表 7.9 的 $d$）", fontsize=8)
ax.set_xlabel("WAIS 得分 $x$（点的面积正比于 $n_k$）")
fig.tight_layout()
sp.save(fig, OUT / "ch7-resid-binary")
print("WAIS fit:", bw, "grouped d check:", np.round(dg[:5], 3))
print("done")
