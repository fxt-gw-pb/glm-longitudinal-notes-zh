"""第 14 章补充图。数据由 code/ch14_check.R 导出到 code/ch14_data/，
在 3_Fitzmaurice 目录下运行：python3 code/supfig_ch14.py [图名 ...]（不给图名则全部重画）"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, integrate, optimize
from numpy.polynomial.hermite import hermgauss
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DAT = HERE / "code" / "ch14_data"
WANT = set(sys.argv[1:])
expit = lambda x: 1 / (1 + np.exp(-x))
logit = lambda p: np.log(p / (1 - p))

# 表 14.2（闭经，随机截距 logistic）与表 14.4（边际 logistic，GEE）的估计值
B_SS = np.array([-3.8057, 1.1332, -0.0419, 0.5644, -0.1096]); S2_AMEN = 5.0646
B_PA = np.array([-2.2461, 0.7030, -0.0323, 0.3380, -0.0683])


def want(name):
    return not WANT or name in WANT


def pa_prob(eta, s2):
    """随机截距 N(0, s2) 下 logistic 个体概率的总体平均 E{expit(eta + b)}。"""
    z, w = hermgauss(60)
    b = np.sqrt(2 * s2) * z
    return (w * expit(np.add.outer(np.atleast_1d(eta), b))).sum(-1) / np.sqrt(np.pi)


def lin(t, dose, b):
    return b[0] + b[1] * t + b[2] * t ** 2 + dose * (b[3] * t + b[4] * t ** 2)


# ---- 1. 闭经：个体曲线、“典型”妇女、总体平均与 GEE 边际曲线（14.3 节、14.7 节） ----
if want("ch14-amen-curves"):
    obs = pd.read_csv(DAT / "amen_obs.csv")
    t = np.linspace(0, 4, 161)
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.6), sharey=True)
    for ax, dose, ttl in [(axes[0], 0, "低剂量（100 mg）"), (axes[1], 1, "高剂量（150 mg）")]:
        for q in [0.1, 0.25, 0.75, 0.9]:
            bq = stats.norm.ppf(q) * np.sqrt(S2_AMEN)
            ax.plot(t, expit(lin(t, dose, B_SS) + bq), color=sp.LIGHT, lw=0.9, zorder=1)
            ax.text(4.04, expit(lin(4, dose, B_SS) + bq), f"{int(q * 100)}%", fontsize=6, color=sp.INK2, va="center")
        ax.plot(t, expit(lin(t, dose, B_SS)), color=sp.VERMILLION, lw=1.5, label="“典型”妇女（$b_i=0$）")
        ax.plot(t, pa_prob(lin(t, dose, B_SS), S2_AMEN), color=sp.BLUE, lw=1.5, label="把个体曲线平均")
        ax.plot(t, expit(lin(t, dose, B_PA)), color=sp.GREEN, lw=1.3, ls="--", label="边际模型（表 14.4）")
        o = obs[obs.trt == dose]
        ax.plot(o.time, o.y, "o", color=sp.INK, ms=3.5, label="观测比例", zorder=5)
        ax.set_title(ttl, fontsize=8.5); ax.set_xlabel("时间（第几个 90 天注射间隔）")
        ax.set_xlim(0, 4.45); ax.set_xticks(range(5)); ax.set_ylim(0, 1)
    axes[0].set_ylabel("闭经概率"); axes[0].legend(fontsize=6.4, loc="upper left")
    fig.tight_layout(); sp.save(fig, OUT / "ch14-amen-curves")
    print("ch14-amen-curves: 12 个月 典型/平均/GEE/观测 低剂量",
          round(float(expit(lin(4, 0, B_SS))), 3), round(float(pa_prob(lin(4, 0, B_SS), S2_AMEN)[0]), 3),
          round(float(expit(lin(4, 0, B_PA))), 3), round(float(obs[(obs.trt == 0) & (obs.time == 4)].y.iloc[0]), 3))


# ---- 2. 衰减：边际系数 / 个体特异系数 随随机截距方差变化（14.3 节） ----
if want("ch14-attenuation"):
    s2 = np.linspace(0, 8, 161)
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    # 图 14.1 的设定：beta1 = 1.5, beta2 = -3：总体 log odds 之差 / (-3)
    exact = [(logit(pa_prob(-1.5, v)[0]) - logit(pa_prob(1.5, v)[0])) / -3 for v in s2]
    small = []
    for v in s2:                       # 很小的效应（导数之比），截距取 0
        h = 1e-4
        small.append((logit(pa_prob(h, v)[0]) - logit(pa_prob(-h, v)[0])) / (2 * h))
    ax.plot(s2, 1 / np.sqrt(1 + 0.346 * s2), color=sp.INK2, lw=1.0, ls=":", label="近似 $1/\\sqrt{1+0.346\\,\\sigma_b^2}$")
    ax.plot(s2, small, color=sp.BLUE, lw=1.4, label="效应很小、基线概率 0.5 时")
    ax.plot(s2, exact, color=sp.ORANGE, lw=1.4, label="图 14.1 的设定（$\\beta_1=1.5,\\ \\beta_2=-3$）")
    ax.plot([1], [2.514 / 3], "o", color=sp.ORANGE, ms=4)
    ax.annotate("图 14.1：$-2.514/-3=0.84$", (1, 2.514 / 3), (1.6, 0.93), fontsize=7, color=sp.ORANGE,
                arrowprops=dict(arrowstyle="-", color=sp.ORANGE, lw=0.6))
    r = B_PA[1:] / B_SS[1:]
    ax.plot([S2_AMEN] * 4, r, "s", color=sp.VERMILLION, ms=3.5, label="闭经：表 14.4 系数 ÷ 表 14.2 系数")
    ax.set_xlabel("随机截距方差 $\\sigma_b^2$"); ax.set_ylabel("边际系数 ÷ 个体特异系数")
    ax.set_ylim(0.35, 1.02); ax.legend(fontsize=6.4, loc="lower left")
    fig.tight_layout(); sp.save(fig, OUT / "ch14-attenuation")
    print("ch14-attenuation: 闭经比值", np.round(r, 3), " 近似", round(1 / np.sqrt(1 + 0.346 * S2_AMEN), 3))


# ---- 3. 求积：被积函数与求积点；求积点数与估计值（14.5 节、表 14.3） ----
if want("ch14-quadrature"):
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axes[0]
    y = np.array([1, 1, 1, 1]); tt = np.arange(1, 5); eta = lin(tt, 1, B_SS)   # 高剂量、四个间隔都闭经的妇女
    sd = np.sqrt(S2_AMEN)
    def integrand(b):
        b = np.atleast_1d(b)
        p = expit(eta[None, :] + b[:, None])
        return np.prod(np.where(y == 1, p, 1 - p), 1) * stats.norm.pdf(b, 0, sd)
    bb = np.linspace(-8, 10, 600)
    f = integrand(bb); exact = integrate.quad(lambda u: integrand(u)[0], -40, 40)[0]
    ax.fill_between(bb, f, color=sp.SKY, alpha=0.35, lw=0)
    ax.plot(bb, f, color=sp.BLUE, lw=1.3, label="被积函数 $f(Y_i\\mid b)f(b)$")
    ax.plot(bb, stats.norm.pdf(bb, 0, sd) * f.max() / stats.norm.pdf(0, 0, sd), color=sp.CONTEXT, lw=0.9, ls="--",
            label="$f(b)$（缩放）")
    z, w = hermgauss(5)
    nodes = np.sqrt(2) * sd * z
    ax.vlines(nodes, 0, -0.012, color=sp.VERMILLION, lw=1.6, label="5 点非自适应求积点")
    # 自适应：以被积函数的众数为中心、按曲率定尺度
    lg = lambda u: -np.log(integrand(u)[0])
    m = optimize.minimize_scalar(lg, bounds=(-10, 15), method="bounded").x
    h = 1e-3; c2 = (lg(m + h) - 2 * lg(m) + lg(m - h)) / h ** 2; s_ad = 1 / np.sqrt(c2)
    ax.vlines(m + np.sqrt(2) * s_ad * z, -0.016, -0.028, color=sp.GREEN, lw=1.6, label="5 点自适应求积点")
    ax.axhline(0, color=sp.INK2, lw=0.5)
    ax.set_xlabel("随机截距 $b$"); ax.set_yticks([]); ax.set_ylim(-0.034, f.max() * 1.25)
    ax.set_title("高剂量、四次都闭经的一位妇女", fontsize=8.5); ax.legend(fontsize=6.2, loc="upper left")
    # 非自适应：∫ g(b) φ(b) db ≈ Σ w_k g(√2 σ z_k)/√π，g = f(Y|b)
    gfun = lambda u: integrand(u) / stats.norm.pdf(u, 0, sd)
    na = np.sum(w * gfun(nodes)) / np.sqrt(np.pi)
    xa = m + np.sqrt(2) * s_ad * z
    ad = np.sum(w * np.exp(z ** 2) * integrand(xa)) * np.sqrt(2) * s_ad
    print("ch14-quadrature: 精确", f"{exact:.5g}", " 非自适应5点", f"{na:.5g}", " 自适应5点", f"{ad:.5g}", " 众数", round(m, 2), "尺度", round(s_ad, 2))
    ax = axes[1]
    book = pd.DataFrame({"q": [1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 100],
                         "s2": [4.3366, 3.9811, 4.3767, 5.1992, 4.8369, 5.0539, 5.0648, 5.0646, 5.0646, 5.0646, 5.0646]})
    ax.plot(book.q, book.s2, "o-", color=sp.INK2, ms=3.2, lw=1.0, label="原书表 14.3（SAS）")
    rf = DAT / "table14_3_R.csv"
    if rf.exists():
        r = pd.read_csv(rf); r = r[r.iloc[:, 2].notna() & (r.iloc[:, 0] >= 2)]
        qx = np.r_[1, r.iloc[:, 0].values]; sy = np.r_[4.3348, r.iloc[:, 2].values]   # 1 点用 lme4 的 Laplace 近似
        ax.plot(qx, sy, "s--", color=sp.BLUE, ms=3.0, lw=1.0, label="R（1 点为 Laplace）")
    ax.axhline(5.0646, color=sp.GREEN, lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
    ax.set_xlabel("求积点数"); ax.set_ylabel("$\\hat\\sigma_b^2$"); ax.legend(fontsize=6.4, loc="lower right")
    ax.set_title("求积点太少，估计不稳", fontsize=8.5)
    fig.tight_layout(); sp.save(fig, OUT / "ch14-quadrature")


# ---- 4. 闭经数据的经验 BLUP：只取少数几个值，直方图看不出随机效应的真实分布（14.5 节） ----
if want("ch14-amen-eblup"):
    e = pd.read_csv(DAT / "amen_eblup.csv")
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    bins = np.linspace(-3, 5, 81)
    groups = [(e.s == 0, "从未闭经", sp.BLUE), ((e.s > 0) & (e.s < e.n), "有时闭经", sp.ORANGE), (e.s == e.n, "每次都闭经", sp.VERMILLION)]
    ax.hist([e.b[g] for g, _, _ in groups], bins=bins, stacked=True, color=[c for _, _, c in groups],
            label=[f"{l}（{int(g.sum())} 人）" for g, l, _ in groups], alpha=0.85)
    x = np.linspace(-7, 7, 300)
    ax.plot(x, stats.norm.pdf(x, 0, np.sqrt(S2_AMEN)) * len(e) * (bins[1] - bins[0]), color=sp.INK2, lw=1.0, ls="--",
            label="假定的 $N(0,\\ 5.06)$")
    ax.set_xlim(-3, 5); ax.set_xlabel("经验 BLUP $\\hat b_i$"); ax.set_ylabel("人数"); ax.legend(fontsize=6.4)
    fig.tight_layout(); sp.save(fig, OUT / "ch14-amen-eblup")
    print("ch14-amen-eblup: 不同取值个数", e.b.round(4).nunique(), " SD", round(e.b.std(), 3), " 理论 SD", round(np.sqrt(S2_AMEN), 3))


# ---- 6. 关节炎：个体斜率的分布（表 14.9 之后的计算） ----
if want("ch14-arth-slopes"):
    g22 = 0.3243; m0, m1 = 0.4000, 0.4000 + 0.4005
    x = np.linspace(-1.6, 2.8, 400)
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    for m, ms, col, lab in [(m0, "0.400", sp.BLUE, "安慰剂"), (m1, "0.801", sp.ORANGE, "auranofin")]:
        d = stats.norm.pdf(x, m, np.sqrt(g22))
        ax.plot(x, d, color=col, lw=1.4, label=f"{lab}：$N({ms},\\ 0.324)$，斜率为正 {100 * stats.norm.cdf(m / np.sqrt(g22)):.0f}%")
        ax.fill_between(x[x > 0], d[x > 0], color=col, alpha=0.18, lw=0)
    ax.axvline(0, color=sp.INK2, lw=0.8)
    ax.set_xlabel("个体斜率 $\\beta_2+b_{2i}$（安慰剂）或 $\\beta_2+\\beta_3+b_{2i}$（auranofin）")
    ax.set_yticks([]); ax.legend(fontsize=6.4, loc="upper left"); ax.set_ylim(0, 0.95)
    fig.tight_layout(); sp.save(fig, OUT / "ch14-arth-slopes")


# ---- 7. 条件极大似然只用“有变化”的研究对象（14.6 节，用闭经数据） ----
if want("ch14-cml-info"):
    a = pd.read_csv(DAT / "amenorrhea.csv")
    g = a.groupby("id").agg(n=("y", "size"), s=("y", "sum")).reset_index()
    tab = pd.crosstab(g.n, g.s)
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    width = 0.17
    for k in range(5):
        if k not in tab.columns:
            continue
        vals = tab[k].reindex([1, 2, 3, 4]).fillna(0).values
        xs = np.arange(4) + (k - 2) * width
        for xi, v, n in zip(xs, vals, [1, 2, 3, 4]):
            if v == 0:
                continue
            useless = k == 0 or k == n
            ax.bar(xi, v, width * 0.92, color=sp.LIGHT if useless else sp.BLUE, edgecolor=sp.INK2 if useless else sp.BLUE, lw=0.4)
            ax.text(xi, v + 8, f"{k}", ha="center", fontsize=5.8, color=sp.INK2)
    from matplotlib.patches import Patch
    hs = [Patch(facecolor=sp.BLUE, edgecolor=sp.BLUE, label="响应有变化：进入条件似然"),
          Patch(facecolor=sp.LIGHT, edgecolor=sp.INK2, lw=0.4, label="全 0 或全 1：对条件似然无贡献")]
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{n} 次观测" for n in range(1, 5)])
    ax.set_ylabel("妇女人数"); ax.legend(handles=hs, fontsize=6.4, loc="upper left")
    ax.set_title("柱上数字为闭经次数 $S_i$", fontsize=8)
    fig.tight_layout(); sp.save(fig, OUT / "ch14-cml-info")
    inf = ((g.s > 0) & (g.s < g.n)).sum()
    print("ch14-cml-info: 有信息", inf, "/", len(g), " 只有 1 次观测", (g.n == 1).sum())


# ---- 8. 三种连接函数：对随机截距取平均后，连接函数尺度上的总体曲线（14.3 节） ----
if want("ch14-three-links"):
    x = np.linspace(0, 1, 101); eta = 1.5 - 3.0 * x; s2 = 1.0
    z, w = hermgauss(60); bq = np.sqrt(2 * s2) * z; wq = w / np.sqrt(np.pi)
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.4))
    links = [("恒等连接（线性混合模型）", lambda m: m, lambda e: e),
             ("对数连接（Poisson）", np.log, np.exp),
             ("logit 连接（logistic）", logit, expit)]
    for ax, (ttl, g, ginv) in zip(axes, links):
        for q in [0.1, 0.9]:
            ax.plot(x, eta + stats.norm.ppf(q) * np.sqrt(s2), color=sp.LIGHT, lw=0.9)
        ax.plot(x, eta, color=sp.VERMILLION, lw=1.5, label="个体（$b_i=0$）")
        marg = g((wq[None, :] * ginv(eta[:, None] + bq[None, :])).sum(1))
        ax.plot(x, marg, color=sp.BLUE, lw=1.5, ls="--", label="总体平均后")
        sl = (marg[-1] - marg[0])
        ax.set_title(ttl, fontsize=8); ax.set_xlabel("协变量 $x$")
        ax.text(0.97, 0.95, f"斜率 {sl:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=sp.BLUE)
        ax.set_ylim(-3.2, 3.2)
    axes[0].set_ylabel("连接函数尺度 $g(\\mu)$"); axes[0].legend(fontsize=6.3, loc="lower left")
    fig.tight_layout(); sp.save(fig, OUT / "ch14-three-links")
    print("ch14-three-links: 对数连接截距抬高", round(s2 / 2, 3))


# ---- 9. 癫痫：49 号患者与 progabide 个体率比的分布（14.7 节，表 14.6–14.8） ----
if want("ch14-epi-49"):
    el = pd.read_csv(DAT / "epilepsy_long.csv")
    base = el[el.j == 0].set_index("id"); fu = el[el.j > 0].groupby("id").y.sum()
    d = pd.DataFrame({"trt": base.trt, "b": base.y / 8, "f": fu / 8})
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.7), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axes[0]
    for t, col, mk, lab in [(0, sp.BLUE, "o", "安慰剂"), (1, sp.ORANGE, "s", "progabide")]:
        dd = d[(d.trt == t) & (d.index != 49)]
        ax.plot(dd.b, np.maximum(dd.f, 1 / 16), mk, color=col, mfc="none" if t == 0 else col, ms=3.3, mew=0.8, alpha=0.85, lw=0, label=lab)
    r49 = d.loc[49]
    ax.plot(r49.b, r49.f, "s", color=sp.VERMILLION, ms=5)
    ax.annotate("49 号", (r49.b, r49.f), (8, 30), fontsize=7, color=sp.VERMILLION,
                arrowprops=dict(arrowstyle="-", color=sp.VERMILLION, lw=0.6))
    lim = [0.5, 50]; ax.plot(lim, lim, color=sp.INK2, lw=0.7, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(0.05, 50)
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    for axis, tk in [(ax.xaxis, [0.5, 1, 2, 5, 10, 20, 50]), (ax.yaxis, [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50])]:
        axis.set_major_locator(FixedLocator(tk)); axis.set_major_formatter(FixedFormatter([f"{t:g}" for t in tk]))
        axis.set_minor_locator(NullLocator())
    ax.set_xlabel("基线每周发作率"); ax.set_ylabel("随访 8 周每周发作率")
    ax.text(0.6, 25, "虚线以上：随访比基线多", fontsize=6.3, color=sp.INK2)
    ax.legend(fontsize=6.3, loc="lower right")
    ax = axes[1]
    xr = np.linspace(np.log(0.12), np.log(4.5), 400)
    mods = [("表 14.6：Poisson，59 人", -0.0004 - 0.3065, 0.2334, sp.INK2, ":"),
            ("表 14.7：Poisson，去掉 49 号", 0.0078 - 0.3461, 0.2163, sp.BLUE, "--"),
            ("表 14.8：负二项，去掉 49 号", 0.0054 - 0.3585, 0.1278, sp.GREEN, "-")]
    for lab, m, v, col, ls in mods:
        dens = stats.norm.pdf(xr, m, np.sqrt(v)); up = 1 - stats.norm.cdf(0, m, np.sqrt(v))
        ax.plot(np.exp(xr), dens, color=col, lw=1.4, ls=ls, label=f"{lab}（比 1 大：{100 * up:.0f}%）")
    ax.axvline(1, color=sp.INK2, lw=0.7)
    ax.set_xscale("log"); ax.set_xticks([0.2, 0.5, 1, 2, 4]); ax.set_xticklabels(["0.2", "0.5", "1", "2", "4"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("progabide 患者随访／基线的发作率比"); ax.set_yticks([])
    ax.legend(fontsize=6.0, loc="upper left", frameon=True, framealpha=1, edgecolor="none")
    ax.set_ylim(0, 1.6)
    fig.tight_layout(); sp.save(fig, OUT / "ch14-epi-49")
    print("ch14-epi-49: 49 号", round(r49.b, 2), "->", round(r49.f, 2), " 随访为 0 的人数", int((d.f == 0).sum()))
