"""第 15–16 章补充图。数据由 code/ch1516_check.R、code/ch16_ecg_eps.R 导出到 code/ch1516_data/，
在 3_Fitzmaurice 目录下运行：python3 code/supfig_ch1516.py [图名 ...]（不给图名则全部重画）"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize
from numpy.polynomial.hermite import hermgauss
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DAT = HERE / "code" / "ch1516_data"
WANT = set(sys.argv[1:])
expit = lambda x: 1 / (1 + np.exp(-x))
logit = lambda p: np.log(p / (1 - p))


def want(name):
    return not WANT or name in WANT


def pa_prob(eta, s2, n=80):
    """随机截距 N(0, s2) 下 logistic 个体概率的总体平均 E{expit(eta + b)}。"""
    z, w = hermgauss(n)
    b = np.sqrt(2 * s2) * z
    return (w * expit(np.add.outer(np.atleast_1d(eta), b))).sum(-1) / np.sqrt(np.pi)


# 闭经：表 14.2（ML）、15.6（PQL）、15.7（MQL）、14.4（GEE）
AMEN = {"ML": (np.array([-3.8057, 1.1332, -0.0419, 0.5644, -0.1096]), 5.0646),
        "PQL": (np.array([-2.5859, 0.7735, -0.0267, 0.3666, -0.0725]), 1.8488),
        "MQL": (np.array([-2.2163, 0.6851, -0.0314, 0.3080, -0.0611]), 1.2608),
        "GEE": (np.array([-2.2461, 0.7030, -0.0323, 0.3380, -0.0683]), None)}


def lin(t, dose, b):
    return b[0] + b[1] * t + b[2] * t ** 2 + dose * (b[3] * t + b[4] * t ** 2)


# ---- 1. 线性化：切线与工作响应（15.2、15.3、15.7 节） ----
if want("ch15-linearize"):
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.75), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    e = np.linspace(-4.5, 5.5, 400)
    ax.plot(e, expit(e), color=sp.INK, lw=1.4, zorder=3)
    for e0, col, lab in [(0.0, sp.BLUE, "PQL：在 $X_{ij}'\\widehat\\beta+\\widehat b_i=0$ 处展开"),
                         (-1.5, sp.ORANGE, "MQL：在 $X_{ij}'\\widehat\\beta=-1.5$ 处展开")]:
        m0 = expit(e0); d0 = m0 * (1 - m0)
        ax.plot(e, m0 + d0 * (e - e0), color=col, lw=1.1, label=lab)
        ax.plot([e0], [m0], "o", color=col, ms=4, zorder=4)
        row = -0.25 if e0 == 0 else -0.37
        for y in (1, 0):
            z = e0 + (y - m0) / d0
            ax.plot([z, z], [y, row + 0.06], color=col, lw=0.7, ls=":")
            ax.plot([z], [y], "s", color=col, ms=3.2, zorder=4)
            ax.text(z, row, ("$Y^*$" if e0 == 0 else "$Y^{**}$") + f"$={z:.2f}$", fontsize=6.4, color=col, ha="center", va="center",
                    bbox=dict(fc="white", ec="none", pad=0.6))
            print(f"ch15-linearize: {lab[:3]} y={y} 工作响应 {z:.2f}")
    ax.axhline(1, color=sp.LIGHT, lw=0.6); ax.axhline(0, color=sp.LIGHT, lw=0.6)
    ax.set_xlim(-4.5, 5.5); ax.set_ylim(-0.44, 1.25); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("线性预测子 $\\eta$"); ax.set_ylabel("$\\mu=\\mathrm{expit}(\\eta)$")
    ax.set_title("(a) 二分类，logit 连接：$Y_{ij}$ 只能是 0 或 1", fontsize=8.3)
    ax.legend(fontsize=6.0, loc="upper left", frameon=False)
    ax = axes[1]
    e = np.linspace(0.7, 3.0, 300); e0 = np.log(8)
    ax.plot(e, np.exp(e), color=sp.INK, lw=1.4)
    ax.plot(e, 8 + 8 * (e - e0), color=sp.BLUE, lw=1.1)
    ax.plot([e0], [8], "o", color=sp.BLUE, ms=4)
    for y in [3, 8, 13]:
        z = e0 + (y - 8) / 8
        ax.plot([0.7, z], [y, y], color=sp.CONTEXT, lw=0.6, ls=":")
        ax.plot([z, z], [0, y], color=sp.BLUE, lw=0.7, ls=":")
        ax.plot([np.log(y)], [y], "^", color=sp.GREEN, ms=3.5, zorder=4)
        ax.plot([z], [y], "s", color=sp.BLUE, ms=3.2, zorder=4)
        print(f"ch15-linearize: Poisson y={y} 工作响应 {z:.3f} log y {np.log(y):.3f}")
    ax.plot([], [], "s", color=sp.BLUE, ms=3.2, label="工作响应（切线）")
    ax.plot([], [], "^", color=sp.GREEN, ms=3.5, label="$\\log Y_{ij}$（曲线）")
    ax.set_xlim(0.7, 3.0); ax.set_ylim(0, 20)
    ax.set_xlabel("线性预测子 $\\eta$"); ax.set_ylabel("$\\mu=e^{\\eta}$")
    ax.set_title("(b) 计数，对数连接：当前均值 8，$Y_{ij}=3,8,13$", fontsize=8.3)
    ax.legend(fontsize=6.2, loc="upper left", frameon=False)
    fig.tight_layout(); sp.save(fig, OUT / "ch15-linearize")


# ---- 2. 充分统计量是否近似正态（15.4 节） ----
if want("ch15-suffstat"):
    am = pd.read_csv(DAT / "amenorrhea_long.csv"); pa_ = am.y.mean()
    ep = pd.read_csv(DAT / "epilepsy58_long.csv"); mu_e = ep.y[ep.j > 0].mean()
    print(f"ch15-suffstat: 闭经平均率 {pa_:.3f}；癫痫随访期每 2 周平均计数 {mu_e:.2f}")
    cases = [(f"(a) 闭经：4 次测量\n平均闭经率 {pa_:.2f}", stats.binom(4, pa_), f"期望闭经 {4 * pa_:.1f} 次"),
             ("(b) 表 15.2，$n=16$\n基线 8 次，$p=0.78$", stats.binom(8, 0.78), "期望失败 1.8 次"),
             ("(c) 表 15.2，$n=64$\n基线 32 次，$p=0.78$", stats.binom(32, 0.78), "期望失败 7.0 次"),
             (f"(d) 癫痫：随访期 2 周的计数\n平均 {mu_e:.1f} 次", stats.poisson(mu_e), f"期望计数 {mu_e:.1f}")]
    fig, axes = plt.subplots(1, 4, figsize=(6.4, 2.15))
    for ax, (ttl, dist, note) in zip(axes, cases):
        m, v = dist.mean(), dist.var()
        k = np.arange(max(0, int(m - 4.5 * np.sqrt(v))), int(m + 4.5 * np.sqrt(v)) + 2)
        if hasattr(dist.dist, "name") and dist.dist.name == "binom":
            k = k[k <= dist.args[0]]
        ax.bar(k, dist.pmf(k), width=0.75 if len(k) < 12 else 0.85, color=sp.SKY, edgecolor="none")
        xx = np.linspace(k.min() - 1, k.max() + 1, 300)
        ax.plot(xx, stats.norm.pdf(xx, m, np.sqrt(v)), color=sp.VERMILLION, lw=1.1)
        ax.set_title(ttl, fontsize=7.0); ax.set_yticks([])
        right = ttl.startswith(("(a)", "(d)"))
        ax.text(0.97 if right else 0.03, 0.95, note + f"\n偏度 {dist.stats(moments='s'):.2f}", transform=ax.transAxes,
                fontsize=6.0, va="top", ha="right" if right else "left", color=sp.INK2)
        ax.set_xlabel("个体的合计次数", fontsize=7)
        print("ch15-suffstat:", ttl, "偏度", round(float(dist.stats(moments="s")), 3))
    fig.tight_layout(w_pad=0.6); sp.save(fig, OUT / "ch15-suffstat")


# ---- 3. 表 15.2：相对偏倚随重复测量次数 n 的变化（15.4 节） ----
if want("ch15-sim-bias"):
    n = np.array([4, 8, 16, 32, 64, 128])
    book = {"PQL $\\beta_1^*$": (np.array([1.310, 1.370, 1.415, 1.443, 1.470, 1.490]), 1.5),
            "PQL $\\beta_2^*$": (np.array([-2.619, -2.752, -2.844, -2.902, -2.939, -2.972]), -3.0),
            "PQL $\\mathrm{Var}(b_i)$": (np.array([0.647, 0.780, 0.864, 0.947, 0.962, 0.971]), 1.0),
            "MQL $\\beta_1$": (np.array([1.257, 1.267, 1.263, 1.255, 1.255, 1.263]), 1.2571),
            "MQL $\\beta_2$": (np.array([-2.513, -2.545, -2.539, -2.511, -2.510, -2.519]), -2.5142)}
    sim = pd.read_csv(DAT / "sim_table152.csv")
    mine = {"PQL $\\beta_1^*$": sim.PQL_b1, "PQL $\\beta_2^*$": sim.PQL_b2, "PQL $\\mathrm{Var}(b_i)$": sim.PQL_s2,
            "MQL $\\beta_1$": sim.MQL_b1, "MQL $\\beta_2$": sim.MQL_b2}
    cols = [sp.BLUE, sp.SKY, sp.GREEN, sp.VERMILLION, sp.ORANGE]
    fig, ax = plt.subplots(figsize=(4.9, 2.75))
    ax.axvspan(3.5, 45.5, color=sp.GRID, lw=0, zorder=0)
    ax.text(12.5, 4.5, "基线期望失败次数 $0.22\\times n/2<5$", fontsize=6.4, color=sp.INK2, ha="center")
    for (lab, (est, tru)), c in zip(book.items(), cols):
        rb = 100 * (est - tru) / tru
        ax.plot(n, rb, "o-", color=c, ms=3.4, lw=1.1, label=lab)
        mr = 100 * (np.asarray(mine[lab]) - tru) / tru
        ax.plot(n, mr, "o", mfc="none", mec=c, ms=4.2, mew=0.8)
    ax.axhline(0, color=sp.INK2, lw=0.6)
    ax.axhline(-100 * (1.5 - 1.2571) / 1.5, color=sp.VERMILLION, lw=0.8, ls="--")
    ax.text(130, -100 * (1.5 - 1.2571) / 1.5 + 1.2, "MQL 估计值若拿来当 $\\beta^*$：偏 $-16.2\\%$", fontsize=6.3,
            color=sp.VERMILLION, ha="right")
    ax.plot([], [], "o", mfc="none", mec=sp.INK2, ms=4.2, label="本讲义的一次模拟")
    ax.set_xscale("log", base=2); ax.set_xticks(n); ax.set_xticklabels([str(x) for x in n])
    ax.set_xlabel("每人重复测量次数 $n$（$N=5000$）"); ax.set_ylabel("相对偏倚（%）")
    ax.set_ylim(-40, 8); ax.set_xlim(3.5, 140)
    ax.legend(fontsize=6.1, ncol=2, loc="lower right", frameon=False)
    fig.tight_layout(); sp.save(fig, OUT / "ch15-sim-bias")
    print("ch15-sim-bias: MQL 当作 beta* 的偏倚", round(-100 * (1.5 - 1.2571) / 1.5, 1), round(-100 * (3 - 2.5142) / 3, 1))


# ---- 4. 癫痫：ML、PQL、MQL、GEE 同台（15.5 节；16.3 节的对数连接换算） ----
if want("ch15-epi-methods"):
    t = pd.read_csv(DAT / "epilepsy_methods.csv")
    pars = ["Intercept", "Time", "Trt", "TrtTime"]
    lab = {"Intercept": "截距", "Time": "Time", "Trt": "Trt", "TrtTime": "Trt × Time"}
    ml = t[t.method == "ML"].set_index("par")
    rename = {"(Intercept)": "Intercept", "time": "Time", "trt": "Trt", "time:trt": "TrtTime"}
    ml.index = [rename.get(i, i) for i in ml.index]
    g11, g12, g22 = ml.loc["g11", "est"], ml.loc["g12", "est"], ml.loc["g22", "est"]
    implied = {"Intercept": ml.loc["Intercept", "est"] + g11 / 2, "Time": ml.loc["Time", "est"] + g12 + g22 / 2,
               "Trt": ml.loc["Trt", "est"], "TrtTime": ml.loc["TrtTime", "est"]}
    meths = [("ML", "ML（表 14.7）", sp.BLUE, "o"), ("PQL", "PQL（表 15.3）", sp.SKY, "s"),
             ("MQL", "MQL（表 15.4）", sp.VERMILLION, "o"), ("GEE", "GEE（表 15.5）", sp.ORANGE, "s")]
    fig, axes = plt.subplots(1, 4, figsize=(6.4, 2.3), sharey=True)
    for ax, p in zip(axes, pars):
        for k, (m, mlab, c, mk) in enumerate(meths):
            r = t[t.method == m].copy(); r["par"] = [rename.get(i, i) for i in r.par]; r = r.set_index("par")
            est, se = r.loc[p, "est"], r.loc[p, "se"]
            y = 4 - k
            ax.errorbar(est, y, xerr=1.96 * se, fmt=mk, color=c, ms=3.8, lw=1.0, capsize=0)
        ax.plot(implied[p], 0.0, "D", mfc="none", mec=sp.INK, ms=4.2, mew=0.9)
        ax.axvline(implied[p], color=sp.LIGHT, lw=0.6, ls="--", zorder=0)
        ax.set_title(lab[p], fontsize=8.2); ax.axhline(2.5, color=sp.GRID, lw=0.8)
        ax.tick_params(axis="x", labelsize=6.6)
    axes[0].set_yticks([4, 3, 2, 1, 0])
    axes[0].set_yticklabels([m[1] for m in meths] + ["由 ML 换算的边际值"], fontsize=6.6)
    for ax in axes:
        ax.set_ylim(-0.6, 4.6)
    fig.text(0.62, 0.015, "估计值与 95% 置信区间（对数率尺度）", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.5); sp.save(fig, OUT / "ch15-epi-methods")
    print("ch15-epi-methods: ML 换算的边际值", {k: round(v, 4) for k, v in implied.items()}, " g:", round(g11, 4), round(g12, 4), round(g22, 4))


# ---- 5. 闭经：个体特异曲线（ML vs PQL）与总体平均曲线（GEE vs MQL vs 平均 ML）（15.5 节） ----
if want("ch15-amen-curves"):
    a = pd.read_csv(DAT / "amenorrhea_long.csv")
    obs = a.groupby(["trt", "time"]).y.mean().reset_index()
    t = np.linspace(1, 4, 121)
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.65), sharey=True)
    dc = {0: sp.BLUE, 1: sp.VERMILLION}; dl = {0: "低剂量", 1: "高剂量"}
    ax = axes[0]
    for d in (0, 1):
        ax.plot(t, expit(lin(t, d, AMEN["ML"][0])), color=dc[d], lw=1.4, label=f"ML（表 14.2），{dl[d]}")
        ax.plot(t, expit(lin(t, d, AMEN["PQL"][0])), color=dc[d], lw=1.2, ls="--", label=f"PQL（表 15.6），{dl[d]}")
    ax.set_title("(a) 个体特异：$b_i=0$ 的妇女", fontsize=8.3); ax.set_ylabel("闭经概率")
    ax.legend(fontsize=6.0, loc="upper left", frameon=False)
    ax = axes[1]
    for d in (0, 1):
        ax.plot(t, expit(lin(t, d, AMEN["GEE"][0])), color=dc[d], lw=1.4, label=f"GEE（表 14.4），{dl[d]}")
        ax.plot(t, expit(lin(t, d, AMEN["MQL"][0])), color=dc[d], lw=1.2, ls="--", label=f"MQL（表 15.7），{dl[d]}")
        ax.plot(t, pa_prob(lin(t, d, AMEN["ML"][0]), AMEN["ML"][1]), color=dc[d], lw=1.0, ls=":",
                label=f"把 ML 个体曲线平均，{dl[d]}")
        o = obs[obs.trt == d]
        ax.plot(o.time, o.y, "o", color=dc[d], ms=3.4, mfc="white", mew=0.9, zorder=5)
    ax.plot([], [], "o", color=sp.INK2, mfc="white", ms=3.4, label="观测比例")
    ax.set_title("(b) 总体平均", fontsize=8.3)
    ax.legend(fontsize=5.6, loc="upper left", frameon=False)
    for ax in axes:
        ax.set_xlabel("Time（第几个 90 天注射间隔）"); ax.set_xlim(0.9, 4.1); ax.set_xticks(range(1, 5)); ax.set_ylim(0, 0.75)
    fig.tight_layout(); sp.save(fig, OUT / "ch15-amen-curves")
    for d in (0, 1):
        print(f"ch15-amen-curves: 剂量 {d} Time=4：ML {expit(lin(4, d, AMEN['ML'][0])):.3f} PQL {expit(lin(4, d, AMEN['PQL'][0])):.3f}",
              f"GEE {expit(lin(4, d, AMEN['GEE'][0])):.3f} MQL {expit(lin(4, d, AMEN['MQL'][0])):.3f}",
              f"ML平均 {pa_prob(lin(4, d, AMEN['ML'][0]), AMEN['ML'][1])[0]:.3f} 观测 {obs[(obs.trt == d) & (obs.time == 4)].y.iloc[0]:.3f}")


# ---- 6. 图 16.1 放到 logit 尺度上：边际曲线变平，而且不再是直线（16.3–16.4 节） ----
if want("ch16-logit-scale"):
    b1, b2, g = -1.5, 0.75, 4.0
    t = np.linspace(-4, 8, 481)
    marg = logit(pa_prob(b1 + b2 * t, g))
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6))
    ax = axes[0]
    for q in [0.1, 0.3, 0.7, 0.9]:
        ax.plot(t, b1 + b2 * t + stats.norm.ppf(q) * 2, color=sp.LIGHT, lw=0.8)
    ax.plot(t, b1 + b2 * t, color=sp.VERMILLION, lw=1.3, label="$b_i=0$ 的个体：斜率 0.75")
    ax.plot(t, (b1 + b2 * t) / np.sqrt(1 + 0.346 * g), color=sp.GREEN, lw=1.0, ls="--", label="衰减近似：斜率 0.486")
    ax.plot(t, marg, color=sp.BLUE, lw=1.4, label="边际（精确平均）")
    ax.set_xlabel("时间 $t$"); ax.set_ylabel("logit 尺度"); ax.set_ylim(-8, 7)
    ax.set_title("(a) 灰线为 $b_i$ 取 10%、30%、70%、90% 分位数的个体", fontsize=7.6)
    ax.legend(fontsize=6.2, loc="upper left", frameon=False)
    ax = axes[1]
    slope = np.gradient(marg, t)
    ax.axhline(0.75, color=sp.VERMILLION, lw=1.2, label="个体斜率 $\\beta_2^*=0.75$")
    ax.axhline(b2 / np.sqrt(1 + 0.346 * g), color=sp.GREEN, lw=1.0, ls="--", label="近似 $0.75/\\sqrt{1+0.346\\times4}$")
    ax.plot(t, slope, color=sp.BLUE, lw=1.4, label="边际 logit 的局部斜率")
    ax.set_xlabel("时间 $t$"); ax.set_ylabel("每单位时间的对数比值变化"); ax.set_ylim(0.4, 0.8)
    ax.set_title("(b) 边际斜率随 $t$ 变化，$t=2$（概率 0.5）附近最小", fontsize=7.6)
    ax.legend(fontsize=6.2, loc="upper center", frameon=False)
    fig.tight_layout(); sp.save(fig, OUT / "ch16-logit-scale")
    print("ch16-logit-scale: 局部斜率 t=-4,2,8:", round(slope[0], 3), round(slope[np.argmin(abs(t - 2))], 3), round(slope[-1], 3),
          " 最小", round(slope.min(), 3), "在 t =", round(t[np.argmin(slope)], 2), " 近似", round(b2 / np.sqrt(1 + 0.346 * g), 3))


# ---- 心电图交叉试验：随机截距 logistic 的似然（8 种模式加频数权重） ----
CNT = pd.DataFrame({"seq": [1] * 4 + [2] * 4, "y1": [1, 1, 0, 0] * 2, "y2": [1, 0, 1, 0] * 2, "n": [6, 0, 6, 22, 9, 4, 2, 18]})
BG = np.linspace(-45, 45, 9001)


def ecg_pattern_probs(beta, s2):
    """返回 2×4 数组：每个顺序下 (1,1),(1,0),(0,1),(0,0) 的边际概率（数值积分）。"""
    b1, b2, b3 = beta
    out = np.zeros((2, 4))
    dens = stats.norm.pdf(BG, 0, np.sqrt(s2)); dx = BG[1] - BG[0]
    for s in (1, 2):
        tr = (0, 1) if s == 1 else (1, 0)
        p1 = expit(b1 + b2 * tr[0] + BG); p2 = expit(b1 + b2 * tr[1] + b3 + BG)
        for k, (y1, y2) in enumerate([(1, 1), (1, 0), (0, 1), (0, 0)]):
            f = (p1 if y1 else 1 - p1) * (p2 if y2 else 1 - p2)
            out[s - 1, k] = np.sum(f * dens) * dx
    return out


def ecg_fit(s2=None, start=(-4, 1.8, 1.0, np.log(24))):
    n = CNT.n.values.reshape(2, 4)
    def nll(th):
        v = np.exp(th[3]) if s2 is None else s2
        return -np.sum(n * np.log(np.clip(ecg_pattern_probs(th[:3], v), 1e-300, None)))
    x0 = np.array(start if s2 is None else start[:3])
    r = optimize.minimize(lambda th: nll(np.r_[th, 0] if s2 is not None else th), x0, method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000))
    th = r.x if s2 is None else np.r_[r.x, np.log(s2)]
    return th[:3], np.exp(th[3]), -r.fun


if want("ch16-ecg-data"):
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    def band(ax, x0, x1, ya, yb, yc, yd, color, alpha):
        xm = (x0 + x1) / 2
        verts = [(x0, ya), (xm, ya), (xm, yc), (x1, yc), (x1, yd), (xm, yd), (xm, yb), (x0, yb), (x0, ya)]
        codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
                 MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha))
    gap = 3
    for s, x0 in [(1, 0.0), (2, 3.2)]:
        c = CNT[CNT.seq == s].set_index(["y1", "y2"]).n
        x1 = x0 + 2.0
        n1 = {1: c[(1, 1)] + c[(1, 0)], 0: c[(0, 1)] + c[(0, 0)]}
        n2 = {1: c[(1, 1)] + c[(0, 1)], 0: c[(1, 0)] + c[(0, 0)]}
        # 纵向布局：异常（1）在上，正常（0）在下
        top1 = {1: 0.0, 0: n1[1] + gap}; top2 = {1: 0.0, 0: n2[1] + gap}
        off1 = dict(top1); off2 = dict(top2)
        for (y1, y2) in [(1, 1), (1, 0), (0, 1), (0, 0)]:
            k = c[(y1, y2)]
            col = sp.CONTEXT if y1 == y2 else (sp.VERMILLION if ((s == 1 and y2 == 1) or (s == 2 and y1 == 1)) else sp.BLUE)
            if k > 0:
                band(ax, x0 + 0.18, x1 - 0.18, -off1[y1], -(off1[y1] + k), -off2[y2], -(off2[y2] + k), col, 0.55 if y1 == y2 else 0.8)
            off1[y1] += k; off2[y2] += k
        for x, nn, top in [(x0, n1, top1), (x1, n2, top2)]:
            for y in (1, 0):
                ax.add_patch(Rectangle((x - 0.18, -(top[y] + nn[y])), 0.36, nn[y], facecolor=sp.INK if y else "white",
                                           edgecolor=sp.INK, lw=0.6))
                ax.text(x + (-0.25 if x == x0 else 0.25), -(top[y] + nn[y] / 2), str(nn[y]), ha="right" if x == x0 else "left",
                        va="center", fontsize=6.4)
        trt = ("安慰剂", "药物") if s == 1 else ("药物", "安慰剂")
        ax.text(x0, 2.2, f"时期 1\n{trt[0]}", ha="center", fontsize=6.6, va="bottom")
        ax.text(x1, 2.2, f"时期 2\n{trt[1]}", ha="center", fontsize=6.6, va="bottom")
        ax.text((x0 + x1) / 2, -40.5, f"顺序 {s}（{c.sum()} 人）", ha="center", fontsize=7)
    ax.plot([0.18, 1.0, 1.0, 1.82], [-6, -6, -15, -15], color=sp.BLUE, lw=0.8, ls=(0, (2, 1.5)))
    ax.text(1.0, -17.2, "顺序 1 中没有\n“异常→正常”的人\n（抽样零）", fontsize=6.0, color=sp.BLUE, ha="center", va="top",
            bbox=dict(fc="white", ec="none", pad=0.5))
    ax.set_xlim(-0.8, 6.0); ax.set_ylim(-49, 7); ax.axis("off")
    ax.set_title("(a) 黑块：ECG 异常；白块：正常", fontsize=8.0)
    ax.text(2.6, -43, "灰带：两期相同（55 人）；橙带：只在用药期异常（10 人）\n蓝带：只在安慰剂期异常（2 人）",
            fontsize=6.0, color=sp.INK2, ha="center", va="top")
    ax = axes[1]
    obs = np.array([CNT.n[(CNT.y1 + CNT.y2) == k].sum() for k in (0, 1, 2)]) / 67
    beta_f, s2_f, ll_f = ecg_fit()
    print("ch16-ecg-data: 自由拟合 beta", np.round(beta_f, 4), "g11", round(s2_f, 4), "logLik", round(ll_f, 4))
    nseq = np.array([34, 33])[:, None]
    def s_dist(beta, s2):
        p = ecg_pattern_probs(beta, s2)
        tot = (p * nseq).sum(0) / 67               # (1,1),(1,0),(0,1),(0,0)
        return np.array([tot[3], tot[1] + tot[2], tot[0]])
    xs = np.arange(3); w = 0.2
    ax.bar(xs - 1.5 * w, obs, w, color=sp.INK, label="观测（表 16.1）")
    for k, (s2v, c) in enumerate([(1.0, sp.SKY), (4.0, sp.GREEN), (s2_f, sp.ORANGE)]):
        bb, vv, ll = (beta_f, s2_f, ll_f) if s2v == s2_f else ecg_fit(s2v)
        sd = s_dist(bb, vv)
        ax.bar(xs - 0.5 * w + k * w, sd, w, color=c, label=f"$g_{{11}}={vv:.1f}$" + ("（ML）" if s2v == s2_f else "") + f"，对数似然 {ll:.1f}")
        print(f"ch16-ecg-data: g11={vv:.2f} beta={np.round(bb, 3)} logLik={ll:.3f} S 分布 {np.round(sd, 3)}")
    ax.set_xticks(xs); ax.set_xticklabels(["0 次", "1 次", "2 次"]); ax.set_xlabel("每人异常 ECG 次数 $S_i$")
    ax.set_ylabel("患者比例"); ax.set_ylim(0, 0.78)
    ax.set_title("(b) $S_i$ 的分布：观测与模型拟合", fontsize=8.0)
    ax.legend(fontsize=5.8, loc="upper right", frameon=False)
    fig.tight_layout(w_pad=0.2); sp.save(fig, OUT / "ch16-ecg-data")
    print("ch16-ecg-data: 观测 S 分布", np.round(obs, 3))


# ---- 心电图：每位患者的比值比与总体的比值比（16.5 节） ----
if want("ch16-ecg-probs"):
    b1, b2, g11 = -4.0816, 1.8631, 24.4345
    m1, m2 = -1.2433, 0.5689
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.8))
    for ax, scale in zip(axes, ["logit", "prob"]):
        f = (lambda x: x) if scale == "logit" else expit
        for q in qs:
            bq = stats.norm.ppf(q) * np.sqrt(g11)
            y = [f(b1 + bq), f(b1 + b2 + bq)]
            ax.plot([0, 1], y, "o-", color=sp.CONTEXT, lw=0.9, ms=3)
            if scale == "logit" or q > 0.3:
                ax.text(1.06, y[1], f"{int(q * 100)}%", fontsize=6, va="center", color=sp.INK2)
        pa = pa_prob(np.array([b1, b1 + b2]), g11)
        yg = [f(m1), f(m1 + m2)]
        ax.plot([0, 1], yg, "s-", color=sp.VERMILLION, lw=1.5, ms=3.6, label="边际模型（表 16.2）")
        yp = [f(logit(pa[0])), f(logit(pa[1]))]
        ax.plot([0, 1], yp, "--", color=sp.BLUE, lw=1.2, label="把混合效应模型的个体平均")
        if scale == "prob":
            ax.text(1.06, 0.0, "5%、25%", fontsize=6, va="center", color=sp.INK2)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["安慰剂", "药物"]); ax.set_xlim(-0.2, 1.3)
    axes[0].set_ylabel("时期 1 异常 ECG 的 logit"); axes[1].set_ylabel("时期 1 异常 ECG 的概率")
    axes[0].set_title("(a) logit 尺度：灰线互相平行，间距 1.86", fontsize=7.8)
    axes[1].set_title("(b) 概率尺度：两头的患者几乎不变", fontsize=7.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.6, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); sp.save(fig, OUT / "ch16-ecg-probs")
    pa = pa_prob(np.array([b1, b1 + b2]), g11)
    print("ch16-ecg-probs: GLMM 平均概率", np.round(pa, 3), "边际 OR", round(float(np.exp(logit(pa[1]) - logit(pa[0]))), 3),
          " GEE 概率", np.round(expit(np.array([m1, m1 + m2])), 3), " 分位数患者概率",
          [(round(float(expit(b1 + stats.norm.ppf(q) * np.sqrt(g11))), 4), round(float(expit(b1 + b2 + stats.norm.ppf(q) * np.sqrt(g11))), 4)) for q in qs])


# ---- 心电图：抽样零格加 eps 时三种估计的变化（16.5 节） ----
if want("ch16-ecg-eps"):
    d = pd.read_csv(DAT / "ecg_eps.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axes[0]
    ee = np.linspace(0.02, 1, 300)
    ax.plot(ee, 0.5 * np.log(12 / ee), color=sp.GREEN, lw=1.3, label="条件 ML：$\\frac{1}{2}\\log(12/\\varepsilon)$")
    ax.plot(d.eps, d.glmm, "o-", color=sp.BLUE, lw=1.3, ms=3, label="随机截距 logistic（100 点求积）")
    ax.plot(d.eps, d.gee, "s-", color=sp.VERMILLION, lw=1.3, ms=3, label="边际模型（GEE）")
    ax.axvline(0.25, color=sp.CONTEXT, lw=0.7, ls="--")
    ax.plot([0.25] * 3, [0.55, 1.64, 1.94], "x", color=sp.INK, ms=5, mew=1.0, label="原书 $\\varepsilon=1/4$ 的结果")
    ax.set_xlabel("加到顺序 1 中 (1,0) 格的数 $\\varepsilon$"); ax.set_ylabel("处理效应估计值（对数比值比）")
    ax.set_ylim(0, 3.2); ax.set_xlim(-0.03, 1.03)
    ax.legend(fontsize=6.0, loc="upper right", frameon=False)
    ax = axes[1]
    ax.plot(d.eps, d.g11, "o-", color=sp.BLUE, lw=1.3, ms=3)
    ax.axvline(0.25, color=sp.CONTEXT, lw=0.7, ls="--")
    ax.set_xlabel("$\\varepsilon$"); ax.set_ylabel("$\\widehat g_{11}$")
    ax.set_title("随机截距方差的估计值", fontsize=8.0)
    fig.tight_layout(); sp.save(fig, OUT / "ch16-ecg-eps")
    print("ch16-ecg-eps:\n", d.round(3).to_string(index=False))
