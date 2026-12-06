"""第 8 章补充图。数据由 code/ch8_check.R 导出到 code/ch8_data/，
在 3_Fitzmaurice 目录下运行：python3 code/supfig_ch8.py [图名 ...]（不给图名则全部重画）"""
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
DAT = HERE / "code" / "ch8_data"
WANT = set(sys.argv[1:])


def want(name):
    return not WANT or name in WANT


# ---- 1. 随机截距 + 随机斜率导出的边际方差与相关（8.3 节；数值取原书表 8.3） ----
if want("ch8-implied-cov"):
    g11, g12, g22, s2 = 1.2207e-2, -0.0435e-2, 0.0050e-2, 0.3629e-2
    age = np.linspace(7, 18, 200)
    between = g11 + 2 * g12 * age + g22 * age ** 2
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.6))
    ax = axes[0]
    ax.fill_between(age, 0, s2 * 100, color=sp.SKY, alpha=0.6, lw=0, label="个体内：$\\sigma^2$")
    ax.fill_between(age, s2 * 100, (between + s2) * 100, color=sp.BLUE, alpha=0.35, lw=0,
                    label="个体间：$g_{11}+2g_{12}t+g_{22}t^2$")
    ax.plot(age, (between + s2) * 100, color=sp.BLUE, lw=1.4, label="边际方差 $\\mathrm{Var}(Y_{ij})$")
    tmin = -g12 / g22
    ax.axvline(tmin, color=sp.INK2, lw=0.6, ls=":")
    ax.annotate(f"最低点 $t=-g_{{12}}/g_{{22}}\\approx{tmin:.1f}$ 岁", (tmin, 1.21), xytext=(8, -26), textcoords="offset points",
                fontsize=7, va="center", arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.5))
    ax.set_xlim(7, 18); ax.set_ylim(0, 1.9)
    ax.set_xlabel("年龄 $t$（岁）"); ax.set_ylabel("方差（×100）")
    ax.legend(fontsize=6.6, loc="upper left"); ax.set_title("方差随年龄的二次函数变化", fontsize=8.5)
    ax = axes[1]
    ages = np.arange(7, 19)
    Z = np.column_stack([np.ones(12), ages]); G = np.array([[g11, g12], [g12, g22]])
    V = Z @ G @ Z.T + s2 * np.eye(12); D = 1 / np.sqrt(np.diag(V)); R = D[:, None] * V * D[None, :]
    for a0, col in [(7, sp.VERMILLION), (10, sp.GREEN), (13, sp.ORANGE)]:
        i0 = a0 - 7; m = ages > a0
        ax.plot(ages[m] - a0, R[i0, m], marker="o", ms=3, color=col, label=f"{a0} 岁与之后各年")
    ax.set_xlabel("两次测量相隔的年数"); ax.set_ylabel("边际相关")
    ax.set_ylim(0.5, 0.8); ax.set_xticks(range(1, 12))
    ax.legend(fontsize=7, loc="lower left"); ax.set_title("相关随间隔缓慢下降，不趋于 0", fontsize=8.5)
    fig.tight_layout(w_pad=2); sp.save(fig, OUT / "ch8-implied-cov")
    print("ch8-implied-cov: Var at 7,12,18 (x100):", np.round(np.diag(V)[[0, 5, 11]] * 100, 2), "tmin", round(tmin, 1))


# ---- 2. 边界上的似然比检验：50:50 卡方混合分布（8.5 节） ----
if want("ch8-mixture"):
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.5))
    for ax, q in zip(axes, [0, 1]):
        x = np.linspace(0.01, 10, 400)
        if q == 0:
            tail_mix = 0.5 * stats.chi2.sf(x, 1)
            crit_mix = stats.chi2.isf(0.10, 1)
            lab_mix = "$\\frac{1}{2}\\chi^2_0+\\frac{1}{2}\\chi^2_1$"
        else:
            tail_mix = 0.5 * stats.chi2.sf(x, q) + 0.5 * stats.chi2.sf(x, q + 1)
            from scipy.optimize import brentq
            crit_mix = brentq(lambda c: 0.5 * stats.chi2.sf(c, q) + 0.5 * stats.chi2.sf(c, q + 1) - 0.05, 0.1, 20)
            lab_mix = f"$\\frac{{1}}{{2}}\\chi^2_{q}+\\frac{{1}}{{2}}\\chi^2_{q + 1}$"
        tail_naive = stats.chi2.sf(x, q + 1)
        crit_naive = stats.chi2.isf(0.05, q + 1)
        ax.plot(x, tail_naive, color=sp.INK2, lw=1.2, ls="--", label=f"通常用的 $\\chi^2_{q + 1}$")
        ax.plot(x, tail_mix, color=sp.VERMILLION, lw=1.5, label=f"正确的 {lab_mix}")
        ax.axhline(0.05, color=sp.INK2, lw=0.5, ls=":")
        for c, col, ha, dx in [(crit_naive, sp.INK2, "left", 3), (crit_mix, sp.VERMILLION, "right", -3)]:
            ax.plot([c, c], [0, 0.05], color=col, lw=0.8)
            ax.annotate(f"{c:.2f}", (c, 0.05), xytext=(dx, 12), textcoords="offset points", ha=ha, fontsize=7.5, color=col,
                        bbox=dict(fc="white", ec="none", pad=0.6), arrowprops=dict(arrowstyle="-", color=col, lw=0.5))
        ax.set_ylim(0, 0.5); ax.set_xlim(0, 10)
        ax.set_xlabel("似然比统计量 $G^2$"); ax.set_ylabel("$P$（统计量 $>$ 横轴值）")
        ttl = "比较“无随机效应”与“随机截距”（$q=0$）" if q == 0 else "比较“随机截距”与“随机截距 + 斜率”（$q=1$）"
        ax.set_title(ttl, fontsize=7.8); ax.legend(fontsize=7, loc="upper right")
        print(f"ch8-mixture q={q}: naive {crit_naive:.2f} mixture {crit_mix:.2f}")
    fig.tight_layout(w_pad=2); sp.save(fig, OUT / "ch8-mixture")


# ---- 3. 收缩：权重随 n_i 与方差比变化；体脂数据中 OLS 斜率与经验 BLUP 斜率（8.6–8.7 节） ----
if want("ch8-shrink"):
    d = pd.read_csv(DAT / "fat.csv"); bl = pd.read_csv(DAT / "fat_blup.csv"); fx = pd.read_csv(DAT / "fat_fixef.csv")
    beta = fx.est.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.75))
    ax = axes[0]
    n = np.arange(1, 13)
    for ratio, col in [(0.25, sp.SKY), (1, sp.BLUE), (4, sp.INK)]:
        w = n * ratio / (n * ratio + 1)
        ax.plot(n, w, marker="o", ms=2.8, color=col, label=f"$\\sigma_b^2/\\sigma^2={ratio:g}$")
    ax.set_ylim(0, 1); ax.set_xticks([1, 2, 4, 6, 8, 10, 12]); ax.set_xlabel("该个体的观测次数 $n_i$"); ax.set_ylabel("个体自身数据所占权重")
    ax.set_title("随机截距模型：权重 $n_i\\sigma_b^2/(n_i\\sigma_b^2+\\sigma^2)$", fontsize=8)
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    rows = []
    for gid, g in d.groupby("id"):
        pre, post = (g.time < 0).sum(), (g.time > 0).sum()
        if pre >= 2 and post >= 2 and len(g) >= 4:
            X = np.column_stack([np.ones(len(g)), g.time, g.tplus])
            b = np.linalg.lstsq(X, g.pbf, rcond=None)[0]
            r = bl[bl.id == gid].iloc[0]
            rows.append((gid, len(g), b[1] + b[2], beta[1] + beta[2] + r.b2 + r.b3))
    rr = pd.DataFrame(rows, columns=["id", "n", "ols", "blup"])
    sc = ax.scatter(rr.ols, rr.blup, c=rr.n, cmap="viridis", s=12, lw=0, vmin=4, vmax=10)
    lim = [-9, 10]
    ax.plot(lim, lim, color=sp.INK2, lw=0.6, ls="--")
    ax.axhline(beta[1] + beta[2], color=sp.VERMILLION, lw=0.8)
    ax.text(lim[0] + 0.3, beta[1] + beta[2] + 0.4, f"总体斜率 {beta[1] + beta[2]:.2f}", ha="left", fontsize=7, color=sp.VERMILLION)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("每名女孩单独用 OLS 拟合的初潮后斜率"); ax.set_ylabel("经验 BLUP 的初潮后斜率")
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02); cb.set_label("$n_i$", fontsize=7.5); cb.ax.tick_params(labelsize=7)
    ax.set_title(f"体脂数据：{len(rr)} 名女孩的斜率被拉向总体", fontsize=8)
    fig.tight_layout(w_pad=1.5); sp.save(fig, OUT / "ch8-shrink")
    print("ch8-shrink: girls", len(rr), "OLS sd", round(rr.ols.std(), 2), "BLUP sd", round(rr.blup.std(), 2),
          "OLS range", round(rr.ols.min(), 1), round(rr.ols.max(), 1))


# ---- 4. 体脂数据：三种协方差模型导出的相关随时间间隔的变化（8.8 节，表 8.8–8.9） ----
if want("ch8-serial"):
    # 混合模型：表 8.7 的 G 与 sigma^2（原书值）；混合模型（hybrid）：code/ch8_check.out 中的 REML 估计
    G = np.array([[45.9413, 2.5263, -6.1096], [2.5263, 1.6311, -1.7505], [-6.1096, -1.7505, 2.7497]]); s2 = 9.4732
    tt = np.arange(-4, 5); Z = np.column_stack([np.ones(9), tt, np.maximum(tt, 0)])
    V = Z @ G @ Z.T + s2 * np.eye(9); D = 1 / np.sqrt(np.diag(V)); R = D[:, None] * V * D[None, :]
    hyb = {"指数": (28.76, 17.01, 2.60, 2.366, "exp"), "Gauss": (31.79, 10.90, 5.78, 1.963, "gaus")}
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    lag = np.linspace(0, 8, 200)
    for (nm, (vb, vu, ve, rg, kind)), col in zip(hyb.items(), [sp.BLUE, sp.GREEN]):
        rho = np.exp(-lag / rg) if kind == "exp" else np.exp(-(lag / rg) ** 2)
        tot = vb + vu + ve
        cor = (vb + vu * rho) / tot
        ax.plot(lag[1:], cor[1:], color=col, lw=1.4, label=f"随机截距 + {nm}序列相关 + 测量误差")
        ax.plot([0], [1], marker="o", color=col, ms=3)
        ax.axhline(vb / tot, color=col, lw=0.6, ls=":")
        ax.text(8.1, vb / tot, f"{vb / tot:.2f}", color=col, fontsize=6.5, va="center")
    for i0, mk in [(0, "o"), (4, "s")]:
        ax.plot(tt[i0 + 1:] - tt[i0], R[i0, i0 + 1:], ls="none", marker=mk, ms=3.5, color=sp.VERMILLION,
                label=f"随机截距与两个斜率（表 8.8，从 {tt[i0]} 年起）")
    ax.set_xlabel("两次测量相隔的年数"); ax.set_ylabel("相关"); ax.set_ylim(0.3, 1.02); ax.set_xlim(-0.3, 8.6)
    ax.legend(fontsize=6.5, loc="lower left")
    fig.tight_layout(); sp.save(fig, OUT / "ch8-serial")
    print("ch8-serial: hybrid asymptote", {k: round(v[0] / (v[0] + v[1] + v[2]), 2) for k, v in hyb.items()})


# ---- 5. 体脂数据：初潮前后个体斜率的分布（8.8 节，表 8.6–8.7 的数字） ----
if want("ch8-fat-slopes"):
    b2, b23 = 0.4171, 0.4171 + 2.0471
    v2, v23 = 1.6311, 1.6311 + 2.7497 - 2 * 1.7505
    x = np.linspace(-4, 6, 400)
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for m, v, col, lab in [(b2, v2, sp.BLUE, "初潮前"), (b23, v23, sp.VERMILLION, "初潮后")]:
        sd = np.sqrt(v); y = stats.norm.pdf(x, m, sd)
        ax.plot(x, y, color=col, lw=1.4)
        ax.fill_between(x, 0, y, where=x > 0, color=col, alpha=0.15, lw=0)
        lo, hi = m - 1.96 * sd, m + 1.96 * sd
        p = stats.norm.sf(0, m, sd)
        pos = (-3.9, 0.55) if lab == "初潮前" else (3.25, 0.55)
        ax.text(*pos, f"{lab}：均值 {m:.2f}，方差 {v:.2f}\n95% 的女孩在 {lo:.2f} 到 {hi:.2f} 之间\n斜率 > 0 的比例 {p:.1%}",
                fontsize=6.8, color=col, va="top")
    ax.axvline(0, color=sp.INK2, lw=0.6, ls=":")
    ax.set_xlabel("个体斜率（体脂百分比每年的变化）"); ax.set_ylabel("密度"); ax.set_ylim(0, 0.57); ax.set_xlim(-4, 6)
    fig.tight_layout(); sp.save(fig, OUT / "ch8-fat-slopes")
    print("ch8-fat-slopes:", round(v23, 2), round(stats.norm.sf(0, b2, np.sqrt(v2)), 3), round(stats.norm.sf(0, b23, np.sqrt(v23)), 4))


# ---- 6. ACTG：分段线性模型的拟合均值与各时段观测均值（8.8 节，表 8.12） ----
if want("ch8-cd4-fit"):
    c = pd.read_csv(DAT / "cd4.csv")
    b = dict(b1=2.9415, b2=-0.0073, b3=-0.0120, b4=0.0269, b5=-0.0277)
    t = np.linspace(0, 40, 200); t16 = np.maximum(t - 16, 0)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    bins = [-0.5, 4, 12, 20, 28, 36, 41]
    for g, col, lab, mk in [(0, sp.BLUE, "二联治疗（第 1–3 组）", "o"), (1, sp.VERMILLION, "三联治疗（第 4 组）", "s")]:
        mu = b["b1"] + (b["b2"] + g * b["b4"]) * t + (b["b3"] + g * b["b5"]) * t16
        ax.plot(t, mu, color=col, lw=1.5, label=f"{lab}：模型拟合的均值")
        sub = c[c.triple == g].copy(); sub["bin"] = pd.cut(sub.week, bins)
        m = sub.groupby("bin", observed=True).agg(w=("week", "mean"), y=("logcd4", "mean"), n=("logcd4", "size"),
                                                  s=("logcd4", "std"))
        ax.errorbar(m.w, m.y, yerr=1.96 * m.s / np.sqrt(m.n), fmt=mk, ms=3.5, color=col, capsize=2, lw=0.8,
                    label=f"{lab}：各时段观测均值 ± 2SE")
    ax.axvline(16, color=sp.INK2, lw=0.6, ls=":"); ax.text(17.2, 3.35, "结点：第 16 周", fontsize=7, color=sp.INK2)
    ax.set_xlabel("时间（周）"); ax.set_ylabel("log(CD4 + 1)"); ax.set_xticks(range(0, 41, 8)); ax.set_ylim(2.3, 3.42)
    ax.legend(fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig.tight_layout(); sp.save(fig, OUT / "ch8-cd4-fit")
    print("ch8-cd4-fit: change 0-16 dual", round(16 * b["b2"], 3), "triple", round(16 * (b["b2"] + b["b4"]), 3))


# ---- 8. 六城市 Topeka 数据：纵向效应与横断面效应（8.8 节，表 8.2；CI 由 code/ch8_lx.R 算出） ----
if want("ch8-long-cross"):
    d = pd.read_csv(DAT / "fev1_longcross.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 1.75))
    for ax, var, unit in [(axes[0], "年龄", "每岁"), (axes[1], "log(身高)", "每单位")]:
        sub = d[d["var"] == var].reset_index(drop=True)
        for k, r in sub.iterrows():
            col = sp.BLUE if r["type"] == "纵向" else sp.VERMILLION
            y = 1 - k
            ax.errorbar(r.est, y, xerr=1.96 * r.se, fmt="o", ms=4, color=col, capsize=2.5, lw=1.1)
            ax.text(r.est, y + 0.28, f"{r.est:.4f}" if var == "年龄" else f"{r.est:.2f}", ha="center", fontsize=7, color=col)
        ax.set_yticks([1, 0]); ax.set_yticklabels(["纵向（个体内）", "横断面（入组时）"])
        ax.set_ylim(-0.6, 1.7); ax.set_title(f"{var}的系数", fontsize=8.5)
        ax.set_xlabel(f"log(FEV$_1$) 的变化（{unit}）")
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    fig.tight_layout(); sp.save(fig, OUT / "ch8-long-cross")
    print(d.assign(lo=d.est - 1.96 * d.se, hi=d.est + 1.96 * d.se).round(4).to_string())
