"""第 20 章补充图。本章没有数据集，图都用原书例子的参数算出；模拟结果由 code/ch20_sim.R 导出到 code/ch20_data/。
在 3_Fitzmaurice 目录下运行：python3 code/supfig_ch20.py [图名 ...]（不给图名则全部重画）"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DAT = HERE / "code" / "ch20_data"
WANT = set(sys.argv[1:])
ZA, ZG = 1.96, 1.282
Phi = stats.norm.cdf
expit = lambda x: 1 / (1 + np.exp(-x))
logit = lambda p: np.log(p / (1 - p))


def want(name):
    return not WANT or name in WANT


def ss_t(n, tau):
    """等距测量时 sum (t_j - tbar)^2 = tau^2 n (n+1) / {12 (n-1)}。"""
    n = np.asarray(n, float)
    return tau ** 2 * n * (n + 1) / (12 * (n - 1))


def pow_slope(N, n, tau=2.0, s2e=7.0, g22=2.0, delta=1.2, pi=0.5):
    sb2 = s2e / ss_t(n, tau) + g22
    return Phi(np.sqrt(N * pi * (1 - pi) * delta ** 2 / sb2) - ZA)


def minus(s):
    """FandolHei 没有 Unicode 负号：刻度用连字符。"""
    return s.replace("−", "-")


# ---- 1. 两类错误与样本量公式（20.2 节） ----
if want("ch20-errors"):
    fig, ax = plt.subplots(figsize=(5.6, 2.3))
    shift = ZA + ZG                     # 效能 90% 时，备择分布中心在 1.96 + 1.282 处
    x = np.linspace(-3.6, 6.8, 600)
    f0, f1 = stats.norm.pdf(x), stats.norm.pdf(x - shift)
    ax.plot(x, f0, color=sp.INK2, lw=1.2); ax.plot(x, f1, color=sp.BLUE, lw=1.4)
    ax.fill_between(x, f0, where=x >= ZA, color=sp.VERMILLION, alpha=0.55, lw=0)
    ax.fill_between(x, f0, where=x <= -ZA, color=sp.VERMILLION, alpha=0.55, lw=0)
    ax.fill_between(x, f1, where=x <= ZA, color=sp.BLUE, alpha=0.22, lw=0)
    ax.axvline(ZA, color=sp.INK, lw=0.8, ls="--")
    ax.text(0, 0.415, "H$_0$ 成立：$Z\\sim N(0,1)$", ha="center", fontsize=7.5, color=sp.INK2)
    ax.text(shift, 0.415, "H$_0$ 不成立：$Z\\sim N(\\delta/\\sqrt{\\mathrm{Var}(\\widehat\\delta)},\\,1)$",
            ha="center", fontsize=7.5, color=sp.BLUE)
    ax.annotate("$\\alpha/2=0.025$", xy=(2.25, 0.012), xytext=(2.6, 0.12), fontsize=7.2, color=sp.VERMILLION,
                arrowprops=dict(arrowstyle="-", color=sp.VERMILLION, lw=0.6))
    ax.annotate("$\\alpha/2$", xy=(-2.25, 0.012), xytext=(-3.2, 0.12), fontsize=7.2, color=sp.VERMILLION,
                arrowprops=dict(arrowstyle="-", color=sp.VERMILLION, lw=0.6))
    ax.annotate("$\\gamma=0.10$（第二类错误）", xy=(1.55, 0.035), xytext=(-1.2, 0.30), fontsize=7, color=sp.BLUE,
                ha="center", arrowprops=dict(arrowstyle="-", color=sp.BLUE, lw=0.6))
    ax.text(4.3, 0.17, "效能 $1-\\gamma=0.90$", fontsize=7.2, color=sp.BLUE)
    yb = -0.075
    ax.annotate("", xy=(0, yb), xytext=(ZA, yb), arrowprops=dict(arrowstyle="<->", color=sp.INK, lw=0.7),
                annotation_clip=False)
    ax.annotate("", xy=(ZA, yb), xytext=(shift, yb), arrowprops=dict(arrowstyle="<->", color=sp.INK, lw=0.7),
                annotation_clip=False)
    ax.text(ZA / 2, yb - 0.045, "$Z_{(1-\\alpha/2)}=1.96$", ha="center", fontsize=7, va="top")
    ax.text((ZA + shift) / 2, yb - 0.045, "$Z_{(1-\\gamma)}=1.282$", ha="center", fontsize=7, va="top")
    ax.set_ylim(-0.17, 0.46); ax.set_xlim(-3.6, 6.8)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks([0, ZA, shift]); ax.set_xticklabels(["0", "1.96", "3.242"])
    ax.spines["bottom"].set_position(("data", 0))
    fig.tight_layout(); sp.save(fig, OUT / "ch20-errors")
    print("ch20-errors: 中心距", round(shift, 3), "= 1.96 + 1.282；平方", round(shift ** 2, 4))

# ---- 2. sigma_beta^2 的两个成分随 n、tau 的变化（20.3.2 节） ----
if want("ch20-var-decomp"):
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.4), sharey=True)
    ns = np.arange(2, 11)
    within = 7 / ss_t(ns, 2)
    ax = axes[0]
    ax.bar(ns, np.full(ns.shape, 2.0), color=sp.LIGHT, width=0.65, label="个体间 $g_{22}=2$")
    ax.bar(ns, within, bottom=2.0, color=sp.BLUE, width=0.65, label="个体内 $\\sigma_\\epsilon^2/\\sum(t_j-\\bar t)^2$")
    for n_, w_ in zip(ns, within):
        ax.text(n_, 2 + w_ + 0.25, f"{2 + w_:.1f}", ha="center", fontsize=6.3, color=sp.INK2)
    ax.set_xticks(ns); ax.set_xlabel("测量次数 $n$（$\\tau=2$ 年）"); ax.set_ylabel("$\\sigma_\\beta^2$")
    ax.set_title("固定研究时长，增加测量次数", fontsize=8.5)
    ax.legend(fontsize=6.6, loc="upper right")
    taus = np.array([1, 1.5, 2, 2.5, 3, 4])
    w2 = 7 / ss_t(5, taus)
    ax = axes[1]
    ax.bar(np.arange(len(taus)), np.full(taus.shape, 2.0), color=sp.LIGHT, width=0.65)
    ax.bar(np.arange(len(taus)), w2, bottom=2.0, color=sp.BLUE, width=0.65)
    for i, w_ in enumerate(w2):
        ax.text(i, 2 + w_ + 0.25, f"{2 + w_:.1f}", ha="center", fontsize=6.3, color=sp.INK2)
    ax.set_xticks(np.arange(len(taus))); ax.set_xticklabels([f"{t:g}" for t in taus])
    ax.set_xlabel("研究时长 $\\tau$（年，$n=5$）"); ax.set_title("固定测量次数，延长研究", fontsize=8.5)
    ax.set_ylim(0, 14.2)
    fig.tight_layout(); sp.save(fig, OUT / "ch20-var-decomp")
    print("ch20-var-decomp: n=2..10 个体内", np.round(within, 2), "；tau", taus, np.round(w2, 2))

# ---- 3. 固定 N 时效能随 n 的上限（20.3.2 节） ----
if want("ch20-power-ceiling"):
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ns = np.arange(2, 31)
    cols = [sp.GREEN, sp.BLUE, sp.PURPLE]
    for col, N in zip(cols, [40, 80, 120]):
        p = pow_slope(N, ns)
        cap = float(Phi(np.sqrt(N * 0.25 * 1.44 / 2.0) - ZA))
        ax.plot(ns, p, color=col, lw=1.4, marker="o", ms=2.2)
        ax.axhline(cap, color=col, lw=0.8, ls=":")
        ax.text(30.6, cap, f"上限 {cap:.3f}", va="center", fontsize=6.5, color=col)
        ax.text(1.6, float(p[0]), f"$N={N}$", ha="right", va="center", fontsize=6.8, color=col)
    ax.axhline(0.9, color=sp.VERMILLION, lw=0.7, ls="--"); ax.text(-2.6, 0.9, "0.90", va="center", fontsize=6.5, color=sp.VERMILLION)
    ax.set_xlim(-3, 35.5); ax.set_ylim(0.3, 1.02); ax.set_xticks([2, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("测量次数 $n$（$\\tau=2$ 年内等距）"); ax.set_ylabel("效能")
    fig.tight_layout(); sp.save(fig, OUT / "ch20-power-ceiling")
    print("ch20-power-ceiling: 上限", [round(float(Phi(np.sqrt(N * 0.36 / 2) - ZA)), 3) for N in [40, 80, 120]],
          "；N=40 n=30", round(float(pow_slope(40, 30)), 3))

# ---- 4. 时间平均响应：t 检验、变化值与 ANCOVA 所需样本量（20.3.3–20.3.4 节、表 20.2） ----
if want("ch20-ancova"):
    rho = np.linspace(0, 0.95, 200)
    K = (ZA + ZG) ** 2 * 4 / 1.0
    s2_t = 8 / 4 * (1 + 3 * rho)                              # 基线后 4 次的均值
    s2_ch = 8 * ((1 + 3 * rho) / 4 + 1 - 2 * rho)             # 基线后均值 - 基线
    s2_an = 8 / 4 * (1 - rho) * (1 + 4 * rho)                 # ANCOVA
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    ax.plot(rho, K * s2_t, color=sp.INK2, lw=1.4, label="$t$ 检验：基线后均值")
    ax.plot(rho, K * s2_ch, color=sp.ORANGE, lw=1.4, ls="--", label="$t$ 检验：基线后均值 $-$ 基线")
    ax.plot(rho, K * s2_an, color=sp.BLUE, lw=1.6, label="ANCOVA：以基线为协变量")
    r5 = np.array([.4, .5, .6, .7, .8])
    ax.plot(r5, [186, 212, 236, 262, 286], "o", color=sp.INK2, ms=3.5)
    ax.plot(r5, [132, 128, 116, 96, 72], "o", color=sp.BLUE, ms=3.5, label="表 20.2")
    ax.axvspan(0.4, 0.8, color=sp.GRID, alpha=0.6, lw=0)
    ax.set_xlabel("两两相关 $\\rho$"); ax.set_ylabel("总样本量 $N$")
    ax.set_xlim(0, 0.95); ax.set_ylim(0, 340)
    ax.legend(fontsize=6.6, loc="upper left")
    fig.tight_layout(); sp.save(fig, OUT / "ch20-ancova")
    i5 = np.argmin(abs(rho - 0.5))
    print("ch20-ancova: rho=0.5 时 N（均值/变化值/ANCOVA）", round(K * s2_t[i5], 1), round(K * s2_ch[i5], 1),
          round(K * s2_an[i5], 1))

# ---- 5. 低估随机斜率方差的后果（20.3.4 节） ----
if want("ch20-misspec"):
    g = np.linspace(0, 4, 200)
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    for N, col, lab in [(82, sp.VERMILLION, "按 $g_{22}=0$ 设计：$N=82$"), (142, sp.BLUE, "按 $g_{22}=2$ 设计：$N=142$")]:
        ax.plot(g, pow_slope(N, 5, g22=g), color=col, lw=1.5, label=lab)
    ax.axhline(0.9, color=sp.INK2, lw=0.7, ls="--")
    ax.plot([0, 2], [pow_slope(82, 5, g22=0), pow_slope(82, 5, g22=2)], "o", color=sp.VERMILLION, ms=3.5)
    ax.plot([2], [pow_slope(142, 5, g22=2)], "o", color=sp.BLUE, ms=3.5)
    ax.annotate(f"{pow_slope(82, 5, g22=2):.2f}", xy=(2, pow_slope(82, 5, g22=2)), xytext=(2.25, 0.62),
                fontsize=7, color=sp.VERMILLION, arrowprops=dict(arrowstyle="-", lw=0.5, color=sp.VERMILLION))
    ax.set_xlabel("真实的斜率方差 $g_{22}$"); ax.set_ylabel("实际效能")
    ax.set_ylim(0.4, 1.0); ax.legend(fontsize=6.8, loc="lower left")
    fig.tight_layout(); sp.save(fig, OUT / "ch20-misspec")
    print("ch20-misspec: N=82 在 g22=1,2,3 时", [round(float(pow_slope(82, 5, g22=x)), 3) for x in (1, 2, 3)])

# ---- 6. 二分类例子：假定的均值曲线与 rho 的敏感性（20.4.3 节） ----
if want("ch20-binary"):
    tt = np.array([0, .5, 1, 1.5, 2])
    b1, d2 = logit(.3), (logit(.15) - logit(.3)) / 2
    mu1, mu2 = expit(b1 + d2 * tt), np.full(5, .3)

    def nu_wi(mu, rho):
        s = np.sqrt(mu * (1 - mu)); tb = np.sum(s ** 2 * tt) / np.sum(s ** 2)
        R = np.full((5, 5), rho); np.fill_diagonal(R, 1)
        u = s * (tt - tb)
        return u @ R @ u / np.sum(s ** 2 * (tt - tb) ** 2) ** 2

    def nu_mb(mu, rho):
        s = np.sqrt(mu * (1 - mu)); D = np.column_stack([s, tt * s])
        R = np.full((5, 5), rho); np.fill_diagonal(R, 1)
        return np.linalg.inv(D.T @ np.linalg.solve(R, D))[1, 1]

    rmax = np.sqrt(.15 * .7 / (.3 * .85))
    rr = np.linspace(0, 0.9, 181)
    Nw = np.array([(ZA + ZG) ** 2 * (nu_wi(mu1, r) + nu_wi(mu2, r)) / 0.5 / d2 ** 2 for r in rr])
    Nm = np.array([(ZA + ZG) ** 2 * (nu_mb(mu1, r) + nu_mb(mu2, r)) / 0.5 / d2 ** 2 for r in rr])
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axes[0]
    tf = np.linspace(0, 2, 100)
    ax.plot(tf, expit(b1 + d2 * tf), color=sp.BLUE, lw=1.4, label="组 1（积极治疗）")
    ax.plot(tf, np.full_like(tf, .3), color=sp.INK2, lw=1.4, label="组 2（对照）")
    ax.plot(tt, mu1, "o", color=sp.BLUE, ms=3.5); ax.plot(tt, mu2, "o", color=sp.INK2, ms=3.5)
    for t_, m_ in zip(tt[1:4], mu1[1:4]):
        ax.text(t_, m_ - 0.022, f"{m_:.3f}", ha="center", va="top", fontsize=6.3, color=sp.BLUE)
    ax.set_xlabel("时间 $t_j$（年）"); ax.set_ylabel("响应概率 $\\mu_j^{(g)}$")
    ax.set_ylim(0.1, 0.35); ax.set_xticks(tt); ax.legend(fontsize=6.6, loc="lower left")
    ax.set_title("logit 上线性，概率上略弯", fontsize=8.2)
    ax = axes[1]
    ok = rr <= rmax
    ax.plot(rr[ok], Nw[ok], color=sp.BLUE, lw=1.5, label="(20.9) 工作独立")
    ax.plot(rr[ok], Nm[ok], color=sp.ORANGE, lw=1.2, ls="--", label="(20.8) 工作相关 $=R$")
    ax.plot(rr[~ok], Nw[~ok], color=sp.BLUE, lw=1.0, ls=":")
    ax.axvspan(rmax, 0.9, color=sp.GRID, lw=0)
    ax.text(rmax + 0.015, 380, f"$\\rho>{rmax:.3f}$\n对 0.15 与 0.30\n不可能", fontsize=6.4, color=sp.INK2)
    for r_, N_ in [(0.3, 327.91), (0.5, 237.05)]:
        ax.plot(r_, N_, "o", color=sp.INK, ms=3.5)
        ax.text(r_ + 0.02, N_ + 6, f"{int(np.ceil(N_ / 2) * 2)}", fontsize=6.8)
    ax.set_xlabel("两两相关 $\\rho$（可交换）"); ax.set_ylabel("总样本量 $N$")
    ax.set_xlim(0, 0.9); ax.set_ylim(50, 520); ax.legend(fontsize=6.4, loc="upper right")
    ax.set_title("所需样本量对 $\\rho$ 敏感", fontsize=8.2)
    fig.tight_layout(); sp.save(fig, OUT / "ch20-binary")
    print("ch20-binary: rmax", round(rmax, 4), "；rho=0 时 N", round(Nw[0], 1), "；rho=0.6 时", round(Nw[120], 1),
          "；(20.8)-(20.9) 最大相对差", round(float(np.max(abs(Nm[ok] - Nw[ok]) / Nw[ok])), 5))

# ---- 7. 模拟检查：公式效能与 Monte Carlo 效能（ch20_sim.R） ----
if want("ch20-sim"):
    c = pd.read_csv(DAT / "sim_cont.csv"); b = pd.read_csv(DAT / "sim_bin.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.4), sharey=True)
    ax = axes[0]
    Ng = np.linspace(20, 220, 200)
    ax.plot(Ng, pow_slope(Ng, 5), color=sp.BLUE, lw=1.4, label="公式 (20.3)")
    ax.plot(Ng, pow_slope(Ng, 5, g22=0), color=sp.CONTEXT, lw=1.0, ls="--", label="(20.4)，即令 $g_{22}=0$")
    se = np.sqrt(c.sim * (1 - c.sim) / 4000) * 1.96
    ax.errorbar(c.N, c.sim, yerr=se, fmt="o", color=sp.VERMILLION, ms=3.5, capsize=2, lw=0.8, label="模拟（4000 次）")
    ax.set_xlabel("总样本量 $N$"); ax.set_ylabel("效能"); ax.set_title("连续响应（20.3.4 节）", fontsize=8.5)
    ax.legend(fontsize=6.4, loc="lower right"); ax.set_ylim(0.2, 1.02)
    ax = axes[1]
    Nb = np.linspace(60, 340, 200)
    d2 = (logit(.15) - logit(.3)) / 2
    ax.plot(Nb, Phi(np.sqrt(Nb * d2 ** 2 / 4.44) - ZA), color=sp.BLUE, lw=1.4, label="公式（$\\rho=0.5$）")
    seb = np.sqrt(b.sim_ind * (1 - b.sim_ind) / 1000) * 1.96
    ax.errorbar(b.N, b.sim_ind, yerr=seb, fmt="o", color=sp.VERMILLION, ms=3.5, capsize=2, lw=0.8,
                label="工作独立 GEE（1000 次）")
    ex = b.dropna(subset=["sim_exch"])
    ax.plot(ex.N + 6, ex.sim_exch, "s", color=sp.GREEN, ms=3.5, label="可交换 GEE")
    ax.set_xlabel("总样本量 $N$"); ax.set_title("二分类响应（20.4.3 节）", fontsize=8.5)
    ax.legend(fontsize=6.4, loc="lower right")
    fig.tight_layout(); sp.save(fig, OUT / "ch20-sim")
    print("ch20-sim:", c.round(3).to_dict("list"), b.round(3).to_dict("list"))
