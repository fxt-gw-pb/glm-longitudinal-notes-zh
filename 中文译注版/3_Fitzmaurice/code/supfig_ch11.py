"""第 11 章补充图。数据：code/ch11_data/（ch11_export.R 导出）。
在 3_Fitzmaurice 目录下运行：python3 code/supfig_ch11.py [图名 ...]"""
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
DAT = HERE / "code" / "ch11_data"
only = set(sys.argv[1:])
def want(name): return not only or name in only
expit = lambda x: 1 / (1 + np.exp(-x))
def plain_log(axis, ticks):
    from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
    axis.set_major_locator(FixedLocator(ticks)); axis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    axis.set_minor_locator(NullLocator())


# ---- 11.3.1 节 BPD：分组观测比例与拟合曲线；同一模型在 logit 尺度上是直线 ----
if want("bpd-fit"):
    g = pd.read_csv(DAT / "bpd_groups.csv"); f = pd.read_csv(DAT / "bpd_fit.csv")
    lo, hi = f.eta - 1.96 * f.se, f.eta + 1.96 * f.se
    w = 100 * f.bw
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.6))
    ax = axs[0]
    ax.fill_between(w, expit(lo), expit(hi), color=sp.BLUE, alpha=0.15, lw=0)
    ax.plot(w, f.p, color=sp.BLUE, lw=1.5)
    ax.scatter(100 * g["mid"], g.y / g.n, s=6 + 1.6 * g.n, facecolor="white", edgecolor=sp.VERMILLION, lw=1.1, zorder=3)
    ax.plot(w, f.lpm, color=sp.GREEN, lw=1.1, ls="--")
    ax.axhspan(-0.2, 0, color=sp.LIGHT, alpha=0.5, lw=0)
    ax.text(420, -0.185, "虚线：线性概率模型，1630 克以上概率 < 0", ha="left", va="bottom", fontsize=7, color=sp.GREEN)
    ax.set_ylim(-0.2, 1.03); ax.set_xlabel("出生体重（克）"); ax.set_ylabel("BPD 的概率")
    ax.set_title("(a) 概率尺度：S 形曲线", loc="left")
    ax = axs[1]
    el = np.log((g.y + 0.5) / (g.n - g.y + 0.5))
    ax.fill_between(w, lo, hi, color=sp.BLUE, alpha=0.15, lw=0)
    ax.plot(w, f.eta, color=sp.BLUE, lw=1.5)
    ax.scatter(100 * g["mid"], el, s=6 + 1.6 * g.n, facecolor="white", edgecolor=sp.VERMILLION, lw=1.1, zorder=3)
    ax.set_xlabel("出生体重（克）"); ax.set_ylabel("BPD 的对数比值（logit）")
    ax.set_title("(b) logit 尺度：直线", loc="left")
    for x0 in (750, 1000, 1250):          # 每差 250 克：logit 等距下降，概率降幅不等
        e0 = 4.0343 - 0.4229 * x0 / 100
        axs[0].plot([x0, x0], [-0.2, expit(e0)], color=sp.CONTEXT, lw=0.7, ls=":")
        axs[1].plot([x0, x0], [axs[1].get_ylim()[0], e0], color=sp.CONTEXT, lw=0.7, ls=":")
    axs[0].text(0.97, 0.97, "750 克：0.70\n1000 克：0.45\n1250 克：0.22", transform=axs[0].transAxes, ha="right", va="top",
                fontsize=7.5, color=sp.INK2, linespacing=1.4)
    axs[1].text(0.97, 0.97, "每差 250 克，logit 都降 1.06", transform=axs[1].transAxes, ha="right", va="top", fontsize=7.5, color=sp.INK2)
    fig.tight_layout(); sp.save(fig, OUT / "ch11-bpd-fit")

# ---- 11.3.2 节：人年与偏移量——病例数要除以人年；对数尺度上等率线是斜率为 1 的平行线 ----
CELL = {(0, 0): (sp.SKY, "o", "B 型、血压正常"), (0, 1): (sp.BLUE, "s", "B 型、高血压"),
        (1, 0): (sp.ORANGE, "^", "A 型、血压正常"), (1, 1): (sp.VERMILLION, "D", "A 型、高血压")}
if want("offset"):
    d = pd.read_csv(DAT / "chd.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.8))
    T = np.linspace(1, 6000, 300)
    for r in (5, 10, 20, 40):
        for ax in axs:
            ax.plot(T, r * T / 1000, color=sp.LIGHT, lw=0.9, zorder=1)
        axs[0].text(min(6000, 45000 / r) * 0.98, min(6000, 45000 / r) * r / 1000, f"{r}", fontsize=7, color=sp.INK2, ha="right", va="bottom")
        xt = min(6500, 60000 / r); axs[1].text(xt * 1.08, xt * r / 1000, f"{r}", fontsize=7, color=sp.INK2, ha="left", va="center")
    for (b, p), sub in d.groupby(["behavior", "bp"]):
        c, mk, nm = CELL[(b, p)]
        for ax in axs:
            ax.scatter(sub.pyrs, sub.chd, s=22, color=c, marker=mk, zorder=3, label=nm, edgecolor="white", lw=0.4)
    for (sm, b, p), xy in [((0, 0, 0), (4500, 8)), ((30, 1, 1), (2900, 36))]:
        r = d[(d.smoke == sm) & (d.behavior == b) & (d.bp == p)].iloc[0]
        axs[0].annotate(f"{int(r.chd)} 例／{r.pyrs:.0f} 人年\n= 每千人年 {r.rate:.1f} 例", (r.pyrs, r.chd), xytext=xy,
                        fontsize=7, color=sp.INK2, arrowprops=dict(arrowstyle="-", color=sp.CONTEXT, lw=0.6), ha="center")
    axs[0].set_xlim(0, 6000); axs[0].set_ylim(0, 47)
    axs[0].set_xlabel("随访人年 $T_i$"); axs[0].set_ylabel("CHD 例数 $Y_i$"); axs[0].set_title("(a) 原尺度：等率线是过原点的射线", loc="left")
    axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlim(120, 9000); axs[1].set_ylim(1.5, 80)
    plain_log(axs[1].xaxis, [200, 500, 1000, 2000, 5000]); plain_log(axs[1].yaxis, [2, 5, 10, 20, 50])
    axs[1].set_xlabel("随访人年 $T_i$（对数刻度）"); axs[1].set_ylabel("CHD 例数（对数刻度）")
    axs[1].set_title("(b) 对数尺度：斜率都是 1 的平行线", loc="left")
    axs[1].legend(fontsize=6.5, frameon=False, loc="lower right", handletextpad=0.1, borderaxespad=0.2)
    fig.tight_layout(); sp.save(fig, OUT / "ch11-offset")

# ---- 11.5 节：过度离散从哪里来——只按吸烟分组时同组 4 个格子差别很大；加入血压和行为类型后落回 Poisson 范围 ----
if want("overdisp"):
    d = pd.read_csv(DAT / "chd.csv")
    order = [(0, 0), (1, 0), (0, 1), (1, 1)]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
    for ax, col, ttl in [(axs[0], "fit_a", "(a) 只含吸烟：$\\hat\\phi = 7.45$"), (axs[1], "fit", "(b) 加入血压、行为类型：$\\hat\\phi = 1.85$")]:
        for gi, sm in enumerate([0, 10, 20, 30]):
            for ci, (b, p) in enumerate(order):
                r = d[(d.smoke == sm) & (d.behavior == b) & (d.bp == p)].iloc[0]
                x = gi * 5 + ci; c, mk, nm = CELL[(b, p)]
                mu = r.fit_a if col == "fit_a" else r.fit * r.pyrs / 1000
                fr = 1000 * mu / r.pyrs; half = 1000 * 1.96 * np.sqrt(mu) / r.pyrs
                ax.plot([x, x], [max(fr - half, 0), fr + half], color=sp.CONTEXT, lw=2.6, alpha=0.6, solid_capstyle="butt")
                ax.plot([x - 0.35, x + 0.35], [fr, fr], color=sp.INK2, lw=1)
                ax.scatter(x, r.rate, color=c, marker=mk, s=22, zorder=3, edgecolor="white", lw=0.4, label=nm if gi == 0 else None)
        ax.set_xticks([1.5, 6.5, 11.5, 16.5]); ax.set_xticklabels(["0", "10", "20", "30"])
        ax.set_xlabel("吸烟（支／天）"); ax.set_title(ttl, loc="left")
    axs[0].set_ylabel("CHD 发病率（每 1000 人年）"); axs[0].set_ylim(0, 60)
    axs[1].legend(fontsize=6.5, frameon=False, loc="upper left", handletextpad=0.1)
    fig.tight_layout(); sp.save(fig, OUT / "ch11-overdisp")

# ---- 11.5 节：表 11.7 四种模型下“每天 20 支”的率比与 95% 置信区间 ----
if want("chd-forest"):
    t = pd.read_csv(DAT / "chd_models.csv")
    lab = ["(a) Poisson，$\\phi=1$", "(b) Poisson，估计 $\\phi$", "(c) Poisson-正态", "(d) 负二项"]
    fig, ax = plt.subplots(figsize=(4.6, 1.9))
    y = np.arange(4)[::-1]
    ax.errorbar(t.rr, y, xerr=[t.rr - t.lo, t.hi - t.rr], fmt="o", color=sp.BLUE, mfc="white", mew=1.2, ms=5, capsize=2.5, lw=1.2)
    for yi, r in zip(y, t.itertuples()):
        ax.text(9.3, yi, f"{r.rr:.2f}（{r.lo:.2f}, {r.hi:.2f}）", va="center", fontsize=7.5, color=sp.INK2)
    ax.axvline(1, color=sp.CONTEXT, lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_xlim(0.8, 22); ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(["1", "2", "4", "8"])
    ax.set_yticks(y); ax.set_yticklabels(lab); ax.set_ylim(-0.6, 3.6)
    ax.set_xlabel("每天 20 支与不吸烟相比的 CHD 率比（对数刻度）")
    fig.tight_layout(); sp.save(fig, OUT / "ch11-chd-forest")

# ---- 11.5 节：只含吸烟的模型 (a) 下，16 个格子的残差平方 vs 拟合均值，与三种方差函数 ----
if want("mean-var"):
    d = pd.read_csv(DAT / "chd.csv")
    mu = d.fit_a; r2 = (d.chd - mu) ** 2
    m = np.geomspace(mu.min() * 0.8, mu.max() * 1.25, 200)
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    ax.plot(m, m, color=sp.BLUE, lw=1.3, label="Poisson：$\\mathrm{Var}=\\mu$")
    ax.plot(m, 7.45 * m, color=sp.GREEN, lw=1.3, ls="--", label="过度离散：$\\mathrm{Var}=7.45\\,\\mu$")
    ax.plot(m, m + 0.2942 * m ** 2, color=sp.ORANGE, lw=1.3, ls="-.", label="负二项：$\\mathrm{Var}=\\mu+0.29\\,\\mu^2$")
    ax.scatter(mu, r2.clip(lower=0.3), s=14, facecolor="white", edgecolor=sp.VERMILLION, lw=1.1, zorder=3, label="$(y-\\hat\\mu)^2$，16 个格子")
    mc = 6.45 / 0.2942
    ax.plot([mc], [7.45 * mc], "o", color=sp.INK, ms=3.5, zorder=4)
    ax.annotate(f"$\\mu \\approx {mc:.0f}$ 处相交", (mc, 7.45 * mc), xytext=(mc * 1.3, 7.45 * mc * 0.35), fontsize=7, color=sp.INK2,
                arrowprops=dict(arrowstyle="-", color=sp.CONTEXT, lw=0.6))
    ax.set_xscale("log"); ax.set_yscale("log"); plain_log(ax.xaxis, [2, 5, 10, 20, 50]); plain_log(ax.yaxis, [1, 10, 100, 1000])
    ax.set_xlabel("拟合的期望例数 $\\hat\\mu$（模型 (a)）"); ax.set_ylabel("方差（对数刻度）")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); sp.save(fig, OUT / "ch11-mean-var")

# ---- 11.4.4 节 关节炎：观测的累积比例与比例优势模型；logit 尺度上两组近似平行 ----
if want("arth-cum"):
    d = pd.read_csv(DAT / "arthritis_cum.csv")
    lg = lambda p: np.log(p / (1 - p))
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.5))
    for t, c, nm in [(0, sp.BLUE, "安慰剂"), (1, sp.VERMILLION, "auranofin")]:
        s = d[d.trt == t]
        axs[0].plot(s.k, s.fit, color=c, lw=1.2, label=f"{nm}：模型")
        axs[0].plot(s.k, s.cum, "o", color=c, mfc="white", mew=1.2, ms=4.5, label=f"{nm}：观测")
        axs[1].plot(s.k, lg(s.fit), color=c, lw=1.2)
        axs[1].plot(s.k, lg(s.cum), "o", color=c, mfc="white", mew=1.2, ms=4.5)
    for ax in axs:
        ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(["$\\leq 1$", "$\\leq 2$", "$\\leq 3$", "$\\leq 4$"])
        ax.set_xlabel("第 6 个月的评分 $Y\\leq k$")
    axs[0].set_ylabel("累积比例 $\\Pr(Y\\leq k)$"); axs[0].set_title("(a) 概率尺度", loc="left")
    axs[1].set_ylabel("累积 logit"); axs[1].set_title("(b) logit 尺度：两条线相差 0.61", loc="left")
    axs[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); sp.save(fig, OUT / "ch11-arth-cum")

# ---- 11.4.2 节：潜变量表述——切点固定，协变量平移 L 的分布（用表 11.6 的估计，年龄取均值 50.4 岁） ----
if want("latent"):
    al = np.array([-1.2118, 0.5251, 2.1494, 4.1364]); bage, btrt, age10 = -0.2048, 0.6079, 5.04
    x = np.linspace(-6, 8, 600)
    fig, ax = plt.subplots(figsize=(5.6, 2.5))
    for t, c, nm in [(0, sp.BLUE, "安慰剂"), (1, sp.VERMILLION, "auranofin")]:
        loc = -(bage * age10 + btrt * t)           # 原书 logit Pr(Y<=k) = alpha_k + x'beta，对应 L = -x'beta + e
        dens = stats.logistic.pdf(x, loc=loc)
        ax.plot(x, dens, color=c, lw=1.4, label=f"{nm}（均值 {loc:.2f}）")
        ax.fill_between(x, 0, dens, where=x <= al[1], color=c, alpha=0.13, lw=0)
    for k, a in enumerate(al, 1):
        ax.axvline(a, color=sp.INK2, lw=0.8, ls="--")
        ax.text(a, 0.268, f"$\\alpha_{k}$", ha="center", fontsize=8, color=sp.INK2)
    for j, xm in enumerate([-3.6, -0.34, 1.34, 3.14, 5.6], 1):
        ax.text(xm, 0.012, f"$Y={j}$", ha="center", fontsize=7.5, color=sp.INK)
    ax.set_ylim(0, 0.285); ax.set_xlim(-6, 8)
    ax.set_xlabel("潜变量 $L$"); ax.set_ylabel("密度")
    ax.legend(fontsize=7, frameon=False, loc="center right")
    fig.tight_layout(); sp.save(fig, OUT / "ch11-latent")
