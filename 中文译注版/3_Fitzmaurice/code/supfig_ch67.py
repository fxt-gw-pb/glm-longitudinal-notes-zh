"""第 6–7 章补充图。数据：code/ch67_data/（ch67_export.R 导出）。
在 3_Fitzmaurice 目录下运行：python3 code/supfig_ch67.py"""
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
DAT = HERE / "code" / "ch67_data"
only = set(sys.argv[1:])
def want(name): return not only or name in only


# ---- 6.2 节：Time 与 Time² 的共线性，中心化之后消失 ----
if want("centering"):
    t = np.arange(0, 11)
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.45))
    for ax, x, ttl in [(axs[0], t, "(a) 未中心化"), (axs[1], t - t.mean(), "(b) 减去均值 5 之后")]:
        r = np.corrcoef(x, x ** 2)[0, 1]
        ax.plot(x, x ** 2, "o", color=sp.BLUE, ms=4.5, mfc="white", mew=1.2)
        ax.set_title(ttl, loc="left")
        ax.text(0.04, 0.93, f"相关系数 = {r:.3f}", transform=ax.transAxes, va="top", fontsize=8, color=sp.VERMILLION)
    axs[0].set_xlabel(r"$\mathrm{Time}_j$"); axs[0].set_ylabel(r"$\mathrm{Time}_j^2$")
    axs[1].set_xlabel(r"$\mathrm{Time}_j-5$"); axs[1].set_ylabel(r"$(\mathrm{Time}_j-5)^2$")
    fig.tight_layout(); sp.save(fig, OUT / "ch6-centering")

# ---- 6.3 节：截断线函数与单结点线性样条 ----
if want("spline-basis"):
    x = np.linspace(0, 5, 201); ts = 2.0
    pos = np.clip(x - ts, 0, None)
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.35), sharex=True)
    axs[0].plot(x, x, color=sp.BLUE); axs[0].set_title(r"(a) $\mathrm{Time}$", loc="left")
    axs[1].plot(x, pos, color=sp.VERMILLION); axs[1].set_title(r"(b) $(\mathrm{Time}-t^*)_+$", loc="left")
    axs[1].axvline(ts, color=sp.CONTEXT, lw=0.8, ls=":"); axs[1].text(ts, 2.9, r" $t^*$", fontsize=8, color=sp.INK2)
    b1, b2, b3 = 1.0, 0.4, 0.8
    y = b1 + b2 * x + b3 * pos
    axs[2].plot(x, y, color=sp.INK, lw=1.6)
    axs[2].plot(x, b1 + b2 * x, color=sp.BLUE, lw=0.9, ls="--")
    axs[2].axvline(ts, color=sp.CONTEXT, lw=0.8, ls=":")
    xe = np.linspace(0, ts, 50)
    axs[2].plot(xe, (b1 - b3 * ts) + (b2 + b3) * xe, color=sp.INK, lw=0.8, ls=":")
    axs[2].plot(0, b1 - b3 * ts, "o", color=sp.INK, ms=3)
    axs[2].text(0.18, b1 - b3 * ts - 0.12, r"$\beta_1-\beta_3t^*$", fontsize=7, color=sp.INK, va="top")
    axs[2].text(0.75, b1 + b2 * 0.75 + 0.6, r"斜率 $\beta_2$", fontsize=7.5, color=sp.BLUE, ha="center")
    axs[2].text(3.5, 4.6, r"斜率 $\beta_2+\beta_3$", fontsize=7.5, color=sp.INK, ha="right", va="bottom")
    axs[2].set_title(r"(c) $\beta_1+\beta_2\mathrm{Time}+\beta_3(\mathrm{Time}-t^*)_+$", loc="left", fontsize=8)
    for ax in axs: ax.set_xlabel("Time"); ax.set_xticks([0, 1, 2, 3, 4, 5])
    axs[0].set_ylim(-0.2, 5.2); axs[1].set_ylim(-0.2, 3.2); axs[2].set_ylim(-1.5, 5.6)
    fig.tight_layout(); sp.save(fig, OUT / "ch6-spline-basis")

# ---- 6.5 节 TLC：三种均值模型的拟合曲线与观测均值 ----
if want("tlc-fits"):
    g = pd.read_csv(DAT / "tlc_fits.csv"); o = pd.read_csv(DAT / "tlc_obs.csv")
    m2 = pd.read_csv(DAT / "tlc_m2ml.csv").set_index("model").m2ML
    styles = [("linear", "线性趋势", sp.CONTEXT, ":"), ("quadratic", "二次趋势", sp.ORANGE, "--"),
              ("spline", "分段线性（结点在第 1 周）", sp.BLUE, "-")]
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.75), sharey=True)
    for ax, grp, ttl in [(axs[0], 1, "(a) succimer 组"), (axs[1], 0, "(b) 安慰剂组")]:
        d = g[g.grp == grp]
        for m, lab, col, ls in styles:
            ax.plot(d.week, d[m], color=col, ls=ls, lw=1.5, label=f"{lab}（$-2$ ML 对数似然 {m2[m]:.1f}）")
        od = o[o.grp == grp]
        ax.plot(od.week, od.y, "o", color=sp.VERMILLION, ms=5, mfc="white", mew=1.3, label="观测均值", zorder=5)
        ax.set_xticks([0, 1, 4, 6]); ax.set_xlabel("周"); ax.set_title(ttl, loc="left")
    axs[0].set_ylabel(r"平均血铅（$\mu$g/dL）")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); sp.save(fig, OUT / "ch6-tlc-fits")

# ---- 6.5 节 TLC：均值拟合不好时，误差被“记到”方差里 ----
if want("var-inflation"):
    v = pd.read_csv(DAT / "tlc_var.csv"); r = pd.read_csv(DAT / "tlc_meanres.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
    w = 0.26; x = np.arange(4)
    for k, (c, lab, col) in enumerate([("profile", "响应剖面模型（第 5 章，均值不加限制）", sp.CONTEXT),
                                       ("spline", "分段线性模型", sp.BLUE), ("linear", "线性趋势模型（表 6.6）", sp.VERMILLION)]):
        a1.bar(x + (k - 1) * w, v[c], width=w, color=col, label=lab)
    a1.set_xticks(x, ["0", "1", "4", "6"]); a1.set_xlabel("周"); a1.set_ylabel("估计的方差")
    a1.legend(fontsize=7, loc="upper left"); a1.set_ylim(0, 172)
    a1.set_title("(a) 非结构化协方差的对角线", loc="left")
    for grp, col, lab in [(1, sp.VERMILLION, "succimer"), (0, sp.BLUE, "安慰剂")]:
        d = r[r.grp == grp].sort_values("week")
        a2.plot(d.week, d.res_lin, "o-", color=col, ms=4, label=lab)
    a2.axhline(0, color=sp.INK2, lw=0.8)
    a2.set_xticks([0, 1, 4, 6]); a2.set_xlabel("周"); a2.set_ylabel("平均残差（观测值－拟合值）")
    a2.legend(fontsize=7.5); a2.set_title("(b) 线性趋势模型的平均残差", loc="left")
    fig.tight_layout(); sp.save(fig, OUT / "ch6-var-inflation")

# ---- 7.6 节：运动疗法试验每名受试者的肌力轨迹 ----
if want("exercise-spaghetti"):
    e = pd.read_csv(DAT / "exercise_long.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
    for ax, (gv, col, ttl) in zip(axs, [(1, sp.BLUE, "(a) 处理 1（增加重复次数）"), (2, sp.VERMILLION, "(b) 处理 2（增加重量）")]):
        d = e[e.group == gv]
        for _, s in d.groupby("id"):
            s = s.dropna(subset=["y"])
            ax.plot(s.day, s.y, color=col, lw=0.7, alpha=0.55, marker="o", ms=2)
        m = d.groupby("day").y.mean()
        ax.plot(m.index, m.values, color=sp.INK, lw=2.0)
        ax.set_xticks([0, 4, 6, 8, 12]); ax.set_xlabel("天"); ax.set_title(f"{ttl}，{d.id.nunique()} 人", loc="left", fontsize=8)
    axs[0].set_ylabel("肌力")
    fig.tight_layout(); sp.save(fig, OUT / "ch7-exercise-spaghetti")

# ---- 7.6 节：相关随时间间隔的变化——非结构化估计 vs AR(1)、指数模型 ----
if want("corr-lag"):
    days = np.array([0, 4, 6, 8, 12])
    R = np.array([[1, .9237, .8847, .8437, .8102], [.9237, 1, .9597, .9494, .9017], [.8847, .9597, 1, .9577, .9113],
                  [.8437, .9494, .9577, 1, .9394], [.8102, .9017, .9113, .9394, 1]])   # 表 7.2
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(6.5, 2.6), gridspec_kw={"width_ratios": [1.1, 1, 0.9]})
    iu = np.triu_indices(5, 1)
    lagd = np.abs(days[iu[0]] - days[iu[1]]); lago = iu[1] - iu[0]; r = R[iu]
    # (a) 按天数间隔
    a1.plot(lagd, r, "o", color=sp.INK, ms=5, mfc="white", mew=1.2, label="非结构化（表 7.2）")
    dd = np.linspace(0, 12, 200)
    a1.plot(dd, 0.9786 ** dd, color=sp.GREEN, lw=1.5, label=r"指数：$0.98^{|t_j-t_k|}$（表 7.4）")
    a1.set_xlabel("两次测量相隔的天数"); a1.set_ylabel("相关系数"); a1.set_xticks([0, 2, 4, 6, 8, 12])
    a1.set_title("(a) 按实际间隔（天）", loc="left"); a1.legend(fontsize=6.5, loc="lower left")
    # (b) 按时点序号之差
    a2.plot(lago, r, "o", color=sp.INK, ms=5, mfc="white", mew=1.2, label="非结构化（表 7.2）")
    kk = np.arange(0, 5)
    a2.plot(kk, 0.9402 ** kk, color=sp.ORANGE, lw=1.5, marker="s", ms=3, label=r"AR(1)：$0.94^{|j-k|}$（表 7.3）")
    a2.set_xlabel("两次测量相隔几个时点"); a2.set_xticks(kk)
    a2.set_title("(b) 按相隔的时点数", loc="left"); a2.legend(fontsize=6.5, loc="lower left")
    a1.set_ylim(0.74, 1.01); a2.set_ylim(0.74, 1.01)
    # (c) 方差：非结构化（表 7.1 对角线）与 AR(1)、指数模型的共同方差 11.87
    v = [9.668, 12.550, 10.642, 13.990, 13.944]
    a3.plot(days, v, "o-", color=sp.INK, ms=4, mfc="white", mew=1.2, lw=1, label="非结构化（表 7.1）")
    a3.axhline(11.87, color=sp.GREEN, lw=1.5, label=r"AR(1)、指数：$\widehat\sigma^2=11.87$")
    a3.set_xticks(days); a3.set_xlabel("天"); a3.set_ylabel("方差"); a3.set_ylim(8, 15.5)
    a3.set_title("(c) 各时点的方差", loc="left"); a3.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout(); sp.save(fig, OUT / "ch7-corr-lag")

# ---- 7.5 节：检验方差为 0 时，似然比统计量的零分布是 χ²₀ 与 χ²₁ 各半的混合 ----
if want("boundary"):
    G2 = pd.read_csv(DAT / "boundary_sim.csv").G2.values
    zero = np.mean(G2 < 1e-6)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw={"width_ratios": [1.2, 1]})
    pos = G2[G2 >= 1e-6]
    a1.hist(pos, bins=np.arange(0, 8.01, 0.4), weights=np.full(pos.size, 1 / G2.size / 0.4),
            color=sp.SKY, edgecolor="white", lw=0.5, label="模拟（$G^2>0$ 的部分）")
    xx = np.linspace(0.05, 8, 300)
    a1.plot(xx, 0.5 * stats.chi2.pdf(xx, 1), color=sp.BLUE, lw=1.5, label=r"$\frac{1}{2}\chi^2_1$ 的密度")
    a1.set_ylim(0, 1.0)
    a1.annotate(f"恰好为 0：{zero:.1%}", xy=(0.05, 0.93), xytext=(1.6, 0.85), fontsize=7.5, color=sp.VERMILLION,
                arrowprops=dict(arrowstyle="->", color=sp.VERMILLION, lw=0.8))
    a1.set_xlabel("$G^2$（REML 似然比统计量）"); a1.set_ylabel("密度")
    a1.set_title(r"(a) $H_0:\ \sigma_b^2=0$ 下 1000 次模拟", loc="left"); a1.legend(fontsize=7, loc="center right")
    c = np.linspace(0, 6, 300)
    a2.plot(c, stats.chi2.sf(c, 1), color=sp.VERMILLION, lw=1.5, label=r"按 $\chi^2_1$ 算的 P 值")
    a2.plot(c, 0.5 * stats.chi2.sf(c, 1), color=sp.BLUE, lw=1.5, label=r"按 50:50 混合算的 P 值")
    emp = [(G2 >= cc).mean() for cc in c]
    a2.plot(c, emp, color=sp.INK, lw=0.9, ls="--", label="模拟中的实际比例")
    a2.axhline(0.05, color=sp.CONTEXT, lw=0.8, ls=":")
    for q, col in [(stats.chi2.ppf(0.95, 1), sp.VERMILLION), (stats.chi2.ppf(0.90, 1), sp.BLUE)]:
        a2.axvline(q, color=col, lw=0.8, ls=":")
        a2.text(q + 0.05, 0.55, f"{q:.2f}", color=col, fontsize=7.5)
    a2.set_xlabel("$G^2$ 的观测值"); a2.set_ylabel(r"$P(G^2\geq$ 观测值$)$")
    a2.set_title("(b) 两种参考分布给出的 P 值", loc="left"); a2.legend(fontsize=6.8, loc="upper right")
    fig.tight_layout(); sp.save(fig, OUT / "ch7-boundary")

# ---- 6.1 节：参数曲线的检验何时效能更高（示意：2 组 × 5 个等间隔时点，复合对称） ----
if want("power"):
    t = np.arange(5.0); n = len(t); Ng = 40; rho = 0.6
    Sig = (1 - rho) * np.eye(n) + rho * np.ones((n, n)); Si = np.linalg.inv(Sig)
    def design(kind, g):
        cols = {"linear": [np.ones(n), t], "quad": [np.ones(n), t, t ** 2]}
        if kind == "profile":
            base = np.eye(n); return np.hstack([base, g * base])          # 每组每时点一个均值
        B = np.column_stack(cols[kind]); return np.hstack([B, g * B])
    def Lmat(kind):
        if kind == "profile":                                               # 交互作用：组间差在各时点相同
            L = np.zeros((n - 1, 2 * n))
            for j in range(1, n): L[j - 1, n + j] = 1; L[j - 1, n] = -1
            return L
        k = 2 if kind == "linear" else 3
        L = np.zeros((k - 1, 2 * k))
        for j in range(1, k): L[j - 1, k + j] = 1
        return L
    def power(kind, delta):
        X0, X1 = design(kind, 0), design(kind, 1)
        I = Ng * (X0.T @ Si @ X0 + X1.T @ Si @ X1); V = np.linalg.inv(I)
        b = V @ (Ng * (X0.T @ Si @ np.zeros(n) + X1.T @ Si @ delta))     # GLS 的极限（模型可能误设）
        L = Lmat(kind); Lb = L @ b
        lam = float(Lb @ np.linalg.solve(L @ V @ L.T, Lb)); df = L.shape[0]
        return stats.ncx2.sf(stats.chi2.ppf(0.95, df), df, lam) if lam > 1e-12 else 0.05
    ds = np.linspace(0, 0.8, 81)
    shapes = [(lambda d: d * t / 4, "(a) 真实组间差随时间线性扩大", "末次测量时的组间差（以标准差为单位）"),
              (lambda d: -d * t * (4 - t) / 4, "(b) 真实组间差呈 U 形（先降后回）", "U 形谷底的深度（以标准差为单位）")]
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.8), sharey=True)
    for ax, (f, ttl, xl) in zip(axs, shapes):
        for kind, lab, col, ls in [("profile", "响应剖面分析（4 个自由度）", sp.CONTEXT, "-"),
                                   ("quad", "二次趋势（2 个自由度）", sp.ORANGE, "--"),
                                   ("linear", "线性趋势（1 个自由度）", sp.BLUE, "-")]:
            ax.plot(ds, [power(kind, f(d)) for d in ds], color=col, ls=ls, lw=1.6, label=lab)
        ax.axhline(0.05, color=sp.INK2, lw=0.6, ls=":")
        ins = ax.inset_axes([0.06, 0.62, 0.26, 0.3]); ins.plot(t, f(1.0), "o-", color=sp.VERMILLION, ms=2.5, lw=1)
        ins.plot(t, 0 * t, color=sp.BLUE, lw=1); ins.set_xticks([]); ins.set_yticks([]); ins.grid(False)
        ax.set_title(ttl, loc="left", fontsize=8); ax.set_xlabel(xl)
    axs[0].set_ylabel("检验效能"); axs[0].set_ylim(0, 1.02)
    axs[0].legend(fontsize=7, loc="lower right", bbox_to_anchor=(1, 0.07))
    fig.tight_layout(); sp.save(fig, OUT / "ch6-power")

# ---- 6.5 节 Vlagtwedde：观测均值（±2 标准误）、线性与二次拟合，各时点测量人数 ----
if want("fev1-fits"):
    d = pd.read_csv(DAT / "fev1_long.csv"); g = pd.read_csv(DAT / "fev1_fits.csv")
    st = d.groupby(["smoker", "time"]).fev1.agg(["mean", "std", "count"]).reset_index()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.4, 3.9), sharex=True, gridspec_kw={"height_ratios": [2.6, 1]})
    for sm, col, lab, dx in [(0, sp.BLUE, "既往吸烟", -0.18), (1, sp.VERMILLION, "当前吸烟", 0.18)]:
        o = st[st.smoker == sm]; gg = g[g.smoker == sm]
        a1.errorbar(o.time + dx, o["mean"], yerr=2 * o["std"] / np.sqrt(o["count"]), fmt="o", color=col, ms=3.5,
                    mfc="white", capsize=2, lw=0.9, label=f"{lab}：观测均值 ± 2 标准误")
        a1.plot(gg.time, gg.linear, color=col, lw=1.6, label=f"{lab}：线性趋势（表 6.1）")
        a1.plot(gg.time, gg.quadratic, color=col, lw=1.0, ls="--")
        a2.bar(o.time + dx * 1.6, o["count"], width=0.55, color=col, alpha=0.85)
    a1.plot([], [], color=sp.INK2, lw=1.0, ls="--", label="二次趋势（虚线）")
    a1.set_ylabel(r"平均 FEV$_1$（升）"); a1.legend(fontsize=6.5, ncol=2, loc="lower left")
    a1.set_ylim(2.2, 3.85)
    a2.set_ylabel("测量人数"); a2.set_xlabel("时间（年）"); a2.set_xticks([0, 3, 6, 9, 12, 15, 19])
    fig.tight_layout(h_pad=0.4); sp.save(fig, OUT / "ch6-fev1-fits")

# ---- 7.5 节：每多一个协方差参数，-2 对数似然至少要降多少（LRT、AIC、BIC），以及表 7.5 的拆分 ----
if want("ic"):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.7), gridspec_kw={"width_ratios": [1.1, 1]})
    N = np.linspace(10, 500, 400)
    a1.plot(N, np.log(N), color=sp.VERMILLION, lw=1.6, label=r"BIC：$\log N^*$")
    a1.axhline(stats.chi2.ppf(0.95, 1), color=sp.GREEN, lw=1.4, ls="--", label=r"似然比检验（$\alpha=0.05$）：3.84")
    a1.axhline(stats.chi2.ppf(0.90, 1), color=sp.GREEN, lw=1.0, ls=":", label=r"似然比检验（$\alpha=0.1$）：2.71")
    a1.axhline(2, color=sp.BLUE, lw=1.6, label="AIC：2")
    a1.set_xscale("log"); a1.set_xticks([10, 20, 50, 100, 200, 500], ["10", "20", "50", "100", "200", "500"])
    a1.set_xlabel(r"研究对象数 $N^*$"); a1.set_ylabel(r"$-2$ 对数似然至少要降低")
    a1.axvline(37, color=sp.CONTEXT, lw=0.8, ls=":"); a1.text(39, 0.3, "运动疗法数据\n37 人", fontsize=6.5, color=sp.INK2)
    a1.set_ylim(0, 6.8); a1.legend(fontsize=6.5, loc="upper left")
    a1.set_title("(a) 多估计 1 个参数的“门槛”", loc="left")
    m = ["非结构化\n15 个参数", "自回归\n2 个参数", "指数\n2 个参数"]
    fit = np.array([597.3, 621.1, 618.5]) - 597.3; pen = 2 * np.array([15, 2, 2])
    x = np.arange(3)
    a2.bar(x, fit, color=sp.INK2, width=0.55, label=r"拟合损失：比非结构化多出的 $-2$ 对数似然")
    a2.bar(x, pen, bottom=fit, color=sp.SKY, width=0.55, label=r"AIC 罚分：$2\times$ 参数个数")
    for xi, tot, aic in zip(x, fit + pen, [627.3, 625.1, 622.5]):
        a2.text(xi, tot + 0.8, f"AIC {aic}", ha="center", fontsize=7.5)
    a2.set_xticks(x, m, fontsize=7.5); a2.set_ylabel(r"相对非结构化的增量"); a2.set_ylim(0, 40)
    a2.legend(fontsize=6.3, loc="upper right"); a2.set_title("(b) 表 7.5 的 AIC 拆开看", loc="left")
    fig.tight_layout(); sp.save(fig, OUT / "ch7-ic")
