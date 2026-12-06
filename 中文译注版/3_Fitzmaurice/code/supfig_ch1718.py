"""第 17–18 章补充图。数据由 code/ch1718_check.R 导出到 code/ch1718_data/，
在 3_Fitzmaurice 目录下运行：python3 code/supfig_ch1718.py [图名 ...]（不给图名则全部重画）"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DAT = HERE / "code" / "ch1718_data"
WANT = set(sys.argv[1:])
expit = lambda x: 1 / (1 + np.exp(-x))


def want(name):
    return not WANT or name in WANT


def save(fig, name):
    sp.save(fig, str(OUT / name))
    plt.close(fig)
    print("画好", name)


# ---- 1. 模拟：斜率估计随脱落依赖强度的变化（17.4 节，表 17.2 的设定） ----
if want("ch17-bias-sweep"):
    sw = pd.read_csv(DAT / "sim_sweep.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.6), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1]})
    for ax, typ, ttl, xl in [(axes[0], "MAR", "(a) MAR：依赖上一次的值", r"$\theta_2$（$\theta_3=0$）"),
                             (axes[1], "NMAR", "(b) NMAR：依赖当前的值", r"$\theta_3$（$\theta_2=0$）")]:
        for rho, ls in [(0.7, "-"), (0.9, "--")]:
            d = sw[(sw.type == typ) & (sw.rho == rho)]
            ax.plot(d.strength, d.ml_b2, ls, color=sp.BLUE, marker="o", ms=3, label=f"ML，$\\rho={rho}$")
            ax.plot(d.strength, d.gee_b2, ls, color=sp.VERMILLION, marker="s", ms=3, label=f"OLS／GEE，$\\rho={rho}$")
        ax.axhline(0.25, color=sp.INK2, lw=0.8)
        ax.text(1.0, 0.244, "真值 0.25", fontsize=7, color=sp.INK2, va="top", ha="right")
        ax.set_title(ttl); ax.set_xlabel(xl); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax = axes[2]
    rr = pd.read_csv(DAT / "sim_rho.csv")
    for typ, ls in [("MAR", ":"), ("NMAR", "-")]:
        d = rr[rr.type == typ]
        ax.plot(d.rho, d.ml_b2, ls, color=sp.BLUE, marker="o", ms=2.5)
        ax.plot(d.rho, d.gee_b2, ls, color=sp.VERMILLION, marker="s", ms=2.5)
    ax.axhline(0.25, color=sp.INK2, lw=0.8)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], ls="-", color=sp.INK2), Line2D([], [], ls=":", color=sp.INK2)],
              [r"NMAR（$\theta_3=0.5$）", r"MAR（$\theta_2=0.5$）"], fontsize=6.2, loc="lower left")
    ax.set_title(r"(c) 改变 $\rho$（$\theta_2$ 或 $\theta_3=0.5$）"); ax.set_xlabel(r"相邻两次的相关 $\rho$")
    ax.set_xticks([0, 0.3, 0.6, 0.9])
    axes[0].set_ylabel(r"斜率估计 $\hat\beta_2$ 的平均值")
    axes[0].legend(fontsize=6.2, loc="lower left")
    fig.tight_layout()
    save(fig, "ch17-bias-sweep")

# ---- 2. LVCF 在 MCAR 下的偏倚：两组变化相同，只是脱落比例不同（17.6 节） ----
if want("ch17-lvcf-bias"):
    g1, pi0, pi1 = -4.0, 0.8, 0.5       # 两组均值都下降 4；对照组 80% 完成随访，处理组 50%
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for grp, pi, col, dy in [("对照组", pi0, sp.BLUE, 0.15), ("处理组", pi1, sp.VERMILLION, -0.15)]:
        ax.plot([0, 1], [20 + dy, 20 + g1 + dy], "-", color=col, lw=1.6)
        ax.plot([0, 1], [20 + dy, 20 + pi * g1 + dy], "--", color=col, lw=1.2)
        ax.text(1.04, 20 + g1 + dy, f"{grp}：真实均值", color=col, fontsize=7, va="center")
        ax.text(1.04, 20 + pi * g1 + dy, f"{grp}：LVCF 均值（完成 {int(pi * 100)}%）", color=col, fontsize=7, va="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["基线", "随访结束"]); ax.set_xlim(-0.1, 2.0)
    ax.set_ylabel("平均响应"); ax.set_title("(a) 两组真实变化相同（$\\gamma_1=-4$，$\\gamma_2=0$）")
    ax.grid(False)
    ax = axes[1]
    d = np.linspace(-0.5, 0.5, 101)
    for g, col in [(-4, sp.BLUE), (-2, sp.SKY), (2, sp.ORANGE), (4, sp.VERMILLION)]:
        ax.plot(d, d * g, color=col, label=f"$\\gamma_1={g}$")
    ax.axhline(0, color=sp.INK2, lw=0.6); ax.axvline(0, color=sp.INK2, lw=0.6)
    ax.plot([pi1 - pi0], [(pi1 - pi0) * g1], "o", color=sp.INK, ms=4)
    ax.annotate("(a) 的情形", ((pi1 - pi0), (pi1 - pi0) * g1), xytext=(-0.45, 1.6), fontsize=7,
                arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.6))
    ax.set_xlabel(r"$\pi_1-\pi_0$（两组完成比例之差）"); ax.set_ylabel(r"$\delta_{\mathrm{LVCF}}-\delta$")
    ax.set_title("(b) MCAR 且 $\\gamma_2=0$ 时 LVCF 的偏倚"); ax.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    save(fig, "ch17-lvcf-bias")

# ---- 3. 闭经：只看留下的人、按逆概率加权、LVCF 三种“各时点闭经比例”（18.4 节，表 18.6 的权重） ----
if want("ch18-ipw-means"):
    a = pd.read_csv(DAT / "amenorrhea_weights.csv").sort_values(["id", "time"])
    a["y_lvcf"] = a.groupby("id")["y"].ffill()
    o = a.dropna(subset=["y"])
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.4), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for ax, d, ttl in [(axes[0], 0, "(a) 100 mg"), (axes[1], 1, "(b) 150 mg")]:
        od = o[o.trt == d]; ad = a[a.trt == d]
        mon = np.array([3, 6, 9, 12])
        raw = od.groupby("time").y.mean().values
        ipw = od.groupby("time").apply(lambda g: np.average(g.y, weights=g.w), include_groups=False).values
        lv = ad.groupby("time").y_lvcf.mean().values
        ax.plot(mon, lv, "-", marker="^", ms=3.5, color=sp.CONTEXT, label="LVCF 补全后")
        ax.plot(mon, raw, "-", marker="o", ms=3.5, mfc="white", color=sp.BLUE, label="只用观测到的人")
        ax.plot(mon, ipw, "-", marker="o", ms=3.5, color=sp.VERMILLION, label="逆概率加权")
        n = od.groupby("time").size().values
        for x, y, k in zip(mon, lv, n):
            ax.text(x, 0.13, f"n={k}", fontsize=6, ha="center", color=sp.INK2)
        ax.set_xticks(mon); ax.set_xlabel("注射后月数"); ax.set_ylim(0.1, 0.6); ax.set_title(ttl)
    axes[0].set_ylabel("闭经比例"); axes[0].legend(fontsize=6.3, loc="upper left")
    ax = axes[2]
    for t, col in [(2, sp.SKY), (3, sp.BLUE), (4, sp.INK)]:
        w = o[(o.time == t)].w
        ax.hist(w, bins=np.arange(1.0, 2.2, 0.05), histtype="step", lw=1.2, color=col, label=f"第 {t} 次（{3 * t} 个月）")
    ax.set_xlabel(r"估计权重 $\widehat{w}_{ij}$"); ax.set_ylabel("观测数"); ax.set_title("(c) 观测值的权重分布")
    ax.legend(fontsize=6.3)
    fig.tight_layout()
    save(fig, "ch18-ipw-means")

# ---- 4. 闭经：五种处理脱落方法下两剂量组闭经率之差（表 18.5 与表 18.7，原书数字） ----
if want("ch18-methods-forest"):
    diff = {"CC": [-0.021, 0.059, 0.094, 0.038], "AD": [0.017, 0.089, 0.111, 0.055], "LVCF": [0.017, 0.081, 0.103, 0.061],
            "IPW": [0.017, 0.084, 0.104, 0.049], "MI": [0.016, 0.089, 0.113, 0.061]}
    se = {"CC": [0.027, 0.028, 0.033, 0.037], "AD": [0.023, 0.025, 0.030, 0.036], "LVCF": [0.023, 0.024, 0.027, 0.029],
          "IPW": [0.023, 0.026, 0.031, 0.037], "MI": [0.026, 0.026, 0.030, 0.033]}
    lab = {"CC": "完整病例", "AD": "可用数据", "LVCF": "LVCF", "IPW": "IPW-GEE", "MI": "多重插补"}
    cols = {"CC": sp.CONTEXT, "AD": sp.BLUE, "LVCF": sp.ORANGE, "IPW": sp.VERMILLION, "MI": sp.GREEN}
    fig, axes = plt.subplots(1, 4, figsize=(6.6, 2.2), sharey=True)
    for k, (ax, mon) in enumerate(zip(axes, [3, 6, 9, 12])):
        for i, m in enumerate(diff):
            e, s = diff[m][k], se[m][k]
            ax.errorbar(e, -i, xerr=1.96 * s, fmt="o", ms=3.5, color=cols[m], capsize=2, lw=1)
        ax.axvline(0, color=sp.INK2, lw=0.6)
        ax.set_title(f"{mon} 个月"); ax.set_xlim(-0.09, 0.19); ax.set_xticks([0, 0.1])
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(-np.arange(5)); axes[0].set_yticklabels([lab[m] for m in diff])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.55, 0.02, "150 mg 与 100 mg 闭经率之差（95% 置信区间）", fontsize=8, ha="center")
    save(fig, "ch18-methods-forest")

# ---- 5. 预测均值匹配：TLC 数据 Succimer 组，用基线血铅预测第 6 周（18.2.1 节） ----
if want("ch18-pmm"):
    rng = np.random.default_rng(518)
    d = pd.read_csv(DAT / "tlcmiss_long.csv")
    w = d.pivot(index=["id", "grp"], columns="week", values="y").reset_index()
    s = w[w.grp == 1]
    obs, mis = s[s[6].notna()], s[s[6].isna()]
    X = np.column_stack([np.ones(len(obs)), obs[0]]); y = obs[6].values
    g, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    n, p = X.shape; s2 = res[0] / (n - p)
    s2s = s2 * (n - p) / rng.chisquare(n - p)                        # 从“后验分布”抽残差方差与回归参数
    gs = rng.multivariate_normal(g, s2s * np.linalg.inv(X.T @ X))
    pred_o = gs[0] + gs[1] * obs[0].values; pred_m = gs[0] + gs[1] * mis[0].values
    j = int(np.argsort(mis[0].values)[len(mis) // 2])                  # 取一个基线居中的缺失者作示范
    K = 5; donors = np.argsort(np.abs(pred_o - pred_m[j]))[:K]; pick = rng.choice(donors)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    ax = axes[0]
    xx = np.linspace(s[0].min() - 0.5, s[0].max() + 0.5, 50)
    ax.plot(xx, gs[0] + gs[1] * xx, color=sp.INK2, lw=1)
    ax.plot(obs[0], y, "o", ms=3.5, mfc="white", color=sp.BLUE, label=f"第 6 周有观测（{len(obs)} 人）")
    ax.plot(obs[0].values[donors], y[donors], "o", ms=4, color=sp.VERMILLION, label=f"供体（预测值最接近的 K={K} 人）")
    for x in mis[0]:
        ax.axvline(x, ymin=0, ymax=0.04, color=sp.CONTEXT, lw=0.8)
    ax.axvline(mis[0].values[j], color=sp.GREEN, lw=1, ls="--")
    ax.text(mis[0].values[j] + 0.15, 33, "缺失者的基线", color=sp.GREEN, fontsize=6.5)
    ax.set_xlabel(r"基线血铅（$\mu$g/dL）"); ax.set_ylabel(r"第 6 周血铅（$\mu$g/dL）")
    ax.set_title("(a) Succimer 组：回归线与供体"); ax.legend(fontsize=6.3, loc="upper left")
    ax = axes[1]
    order = np.argsort(pred_o)
    ax.plot(pred_o[order], y[order], "o", ms=3.5, mfc="white", color=sp.BLUE)
    ax.plot(pred_o[donors], y[donors], "o", ms=4, color=sp.VERMILLION)
    ax.axvline(pred_m[j], color=sp.GREEN, lw=1, ls="--")
    ax.annotate("随机取一个供体的\n观测值作插补值", (pred_o[pick], y[pick]), xytext=(pred_m[j] + 1.2, y.max() - 2),
                fontsize=6.5, arrowprops=dict(arrowstyle="->", color=sp.INK2, lw=0.7))
    ax.set_xlabel(r"预测均值 $\widehat{Y}=Z'\gamma^*$"); ax.set_ylabel("第 6 周血铅观测值")
    ax.set_title("(b) 按预测均值找“最近邻”")
    fig.tight_layout()
    save(fig, "ch18-pmm")

# ---- 6. TLC 多重插补：数据扩充链的轨迹（预烧期与间隔抽取）和 50 个估计值的 Rubin 合并（18.4 节） ----
if want("ch18-tlc-mi"):
    tr = pd.read_csv(DAT / "tlc_da_trace.csv")
    mi = pd.read_csv(DAT / "tlc_mi_estimates.csv")
    burn, thin, m = 5000, 500, len(mi)
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5), gridspec_kw={"width_ratios": [1.3, 0.8, 1]})
    ax = axes[0]
    x = tr.mu_week6_succimer.values
    ax.plot(tr.iter[:1000], x[:1000], lw=0.5, color=sp.BLUE)
    ax.axhline(x[burn:].mean(), color=sp.INK2, lw=0.7, ls="--")
    ax.set_xlabel("迭代次数（前 1000 次）"); ax.set_ylabel(r"Succimer 组第 6 周均值 $\mu_4$")
    ax.set_title("(a) 数据扩充链的轨迹")
    ax = axes[1]
    xc = x[burn:] - x[burn:].mean(); lags = np.arange(0, 21)
    acf = [1.0] + [np.dot(xc[:-k], xc[k:]) / np.dot(xc, xc) for k in lags[1:]]
    ax.bar(lags, acf, width=0.6, color=sp.SKY)
    ax.axhline(0, color=sp.INK2, lw=0.6)
    ax.set_xlabel("相隔的迭代次数"); ax.set_ylabel("自相关"); ax.set_title("(b) 相邻抽样的自相关")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax = axes[2]
    est, se = mi["wf6.grp"].values, mi["wf6.grp.1"].values
    o = np.argsort(est); y = np.arange(m)
    ax.errorbar(est[o], y, xerr=1.96 * se[o], fmt="o", ms=2, lw=0.5, color=sp.BLUE, ecolor=sp.SKY, capsize=0)
    W, B = np.mean(se ** 2), np.var(est, ddof=1); T = W + (1 + 1 / m) * B; bar = est.mean()
    ax.axvspan(bar - 1.96 * np.sqrt(T), bar + 1.96 * np.sqrt(T), color=sp.GREEN, alpha=0.15, lw=0)
    ax.axvline(bar, color=sp.GREEN, lw=1.2)
    ax.text(0.98, 0.02, f"$W$={W:.2f}，$B$={B:.2f}\n合并 SE={np.sqrt(T):.2f}",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=6.3, color=sp.INK)
    ax.set_yticks([]); ax.set_xlabel("组别×第 6 周（$\\pm1.96$ SE）")
    ax.set_xlim(-8, 7.5); ax.set_xticks([-6, -3, 0, 3, 6])
    ax.set_title(f"(c) {m} 个补全数据集的估计")
    fig.tight_layout()
    save(fig, "ch18-tlc-mi")

# ---- 7. TLC：协方差设错时，ML 对第 6 周缺失儿童“补”的是什么（表 18.4） ----
if want("ch18-tlc-implicit"):
    pr = pd.read_csv(DAT / "tlc_implicit_pred.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    ax.plot(pr.y0, pr.true6, "o", ms=3.8, color=sp.INK, mfc="white", label="真实值（完整数据中）")
    ax.plot(pr.y0, pr.pred_un, "o", ms=3.2, color=sp.BLUE, label="非结构化协方差：条件均值")
    ax.axhline(pr.pred_ind.iloc[0], color=sp.VERMILLION, lw=1.2, label="独立假定：第 6 周留下者的均值")
    for x, a, b in zip(pr.y0, pr.true6, pr.pred_un):
        ax.plot([x, x], [a, b], color=sp.CONTEXT, lw=0.5, zorder=0)
    ax.set_xlabel("基线血铅（$\\mu$g/dL）"); ax.set_ylabel("第 6 周血铅（$\\mu$g/dL）")
    ax.set_title(f"(a) Succimer 组第 6 周缺失的 {len(pr)} 名儿童"); ax.legend(fontsize=6.2, loc="upper left")
    ax = axes[1]
    lab = ["完整数据 ML(C)", "非结构化 ML(UN)", "独立 ML(IND)", "多重插补 ML(MI)"]
    e = [-3.152, -2.937, -4.669, -3.030]; s = [1.257, 1.532, 2.021, 1.542]
    cols = [sp.INK, sp.BLUE, sp.VERMILLION, sp.GREEN]
    for i, (a, b, c) in enumerate(zip(e, s, cols)):
        ax.errorbar(a, -i, xerr=1.96 * b, fmt="o", ms=4, color=c, capsize=2, lw=1)
    ax.axvline(-3.152, color=sp.CONTEXT, lw=0.7, ls="--")
    ax.set_yticks(-np.arange(4)); ax.set_yticklabels(lab)
    ax.set_xlabel("组别×第 6 周（95% 置信区间）"); ax.set_title("(b) 表 18.4 第 6 周的估计")
    fig.tight_layout()
    save(fig, "ch18-tlc-implicit")

# ---- 8. NMAR 无法用数据检验：观测部分完全相同的两个“世界”（17.3 节） ----
if want("ch17-nmar-twins"):
    rng = np.random.default_rng(173)
    n = 160
    y1 = rng.normal(0, 1, n); e = rng.normal(0, 0.7, n)
    obs = rng.random(n) > expit(-0.6 + 1.2 * y1)                        # 第一次的值越高，第二次越容易缺失
    y2_obs = 0.7 * y1[obs] + e[obs]
    y2_A = 0.7 * y1[~obs] + e[~obs]                                     # 世界 A：缺失者与同样 Y1 的观测者同分布（MAR）
    y2_B = y2_A - 1.2                                                   # 世界 B：缺失者比同样 Y1 的观测者低 1.2（NMAR）
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.7), sharey=True)
    b1, b0 = np.polyfit(y1[obs], y2_obs, 1)
    mar_est = (b0 + b1 * y1).mean()                                     # 按 MAR 用 Y1 回归补缺失者后的均值（两世界相同）
    for ax, ym, ttl in [(axes[0], y2_A, "(a) 世界 A：MAR"), (axes[1], y2_B, "(b) 世界 B：NMAR")]:
        ax.plot(y1[obs], y2_obs, "o", ms=3, color=sp.BLUE, label="观测到的 $Y_{i2}$（两图相同）")
        ax.plot(y1[~obs], ym, "o", ms=3, mfc="white", color=sp.VERMILLION, label="缺失的 $Y_{i2}$（看不到）")
        allm = np.concatenate([y2_obs, ym]).mean()
        ax.axhline(allm, color=sp.INK, lw=1.0)
        ax.axhline(mar_est, color=sp.GREEN, lw=1.2, ls="--")
        ax.text(2.5, -2.95, f"全体的真实均值 {allm:.2f}\nMAR 分析的估计 {mar_est:.2f}", ha="right", va="bottom",
                fontsize=6.5, color=sp.INK)
        ax.set_title(ttl); ax.set_xlabel("$Y_{i1}$（都观测到）"); ax.set_xlim(-2.6, 2.6)
    axes[0].set_ylabel("$Y_{i2}$"); axes[0].legend(fontsize=6.3, loc="upper left")
    print(f"NMAR twins: 观测 {obs.sum()} 人；观测均值 {y2_obs.mean():.3f}；MAR 估计 {mar_est:.3f}；A 全体 {np.r_[y2_obs, y2_A].mean():.3f}；B 全体 {np.r_[y2_obs, y2_B].mean():.3f}")
    fig.tight_layout()
    save(fig, "ch17-nmar-twins")

# ---- 9. “恰当”插补：三种回归插补的标准误与覆盖率（18.2 节；数据由 code/ch1718_proper_sim.py 模拟） ----
if want("ch18-proper-mi"):
    import json
    res = {k: (m_, sd, se, cov) for k, m_, sd, se, cov in json.load(open(DAT / "proper_mi_sim.json"))}
    keys = ["single", "improper", "proper"]
    lab = ["单一插补\n（填预测值）", "多重插补\n（只加残差）", "恰当插补\n（参数也抽样）"]
    cols = [sp.CONTEXT, sp.ORANGE, sp.GREEN]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4))
    ax = axes[0]; x = np.arange(3)
    ax.bar(x, [res[k][2] for k in keys], width=0.55, color=cols)
    ax.axhline(res["proper"][1], color=sp.INK, lw=1, ls="--")
    ax.text(2.45, res["proper"][1] + 0.002, "估计值的实际标准差", ha="right", va="bottom", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7); ax.set_ylabel("报告的标准误（平均）")
    ax.set_title("(a) 标准误"); ax.set_ylim(0, 0.15)
    ax = axes[1]
    cv = [res[k][3] for k in keys]
    ax.bar(x, cv, width=0.55, color=cols)
    for xi, c in zip(x, cv):
        ax.text(xi, c - 0.008, f"{c:.0%}", ha="center", va="top", fontsize=7.5, color="white")
    ax.axhline(0.95, color=sp.INK, lw=1, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7); ax.set_ylabel("95% 置信区间的覆盖率")
    ax.set_ylim(0.7, 1.0); ax.set_title("(b) 覆盖率")
    fig.tight_layout()
    save(fig, "ch18-proper-mi")
