"""第 4–5 章补充图。数据：code/ch45_data/（ch5_check.R、ch4_mar_sim.R 导出）。
在 3_Fitzmaurice 目录下运行：python3 code/supfig_ch45.py"""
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
DAT = HERE / "code" / "ch45_data"
WEEKS = [0, 1, 4, 6]

# ---- 1. ML 与 REML 估计 σ² 的偏倚（4.5 节，K 个观测、p 个回归参数的线性回归） ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
K, p, s2 = 12, 4, 1.0
x = np.linspace(0.001, 3.2, 400)
df = K - p
ml = stats.chi2.pdf(x * K / s2, df) * K / s2           # σ̂²_ML = RSS/K，RSS/σ² ~ χ²_{K-p}
reml = stats.chi2.pdf(x * df / s2, df) * df / s2       # σ̂²_REML = RSS/(K-p)
a1.plot(x, ml, color=sp.VERMILLION, lw=1.6, label=f"ML：残差平方和 / {K}")
a1.plot(x, reml, color=sp.BLUE, lw=1.6, label=f"REML：残差平方和 / ({K}－{p})")
a1.axvline(s2 * df / K, color=sp.VERMILLION, ls="--", lw=1)
a1.axvline(s2, color=sp.BLUE, ls="--", lw=1)
a1.text(s2 * df / K - 0.04, 1.62, f"ML 的平均值\n{df}/{K}≈{df / K:.2f}", fontsize=7.5, color=sp.VERMILLION, va="top", ha="right")
a1.text(s2 + 0.04, 1.62, "REML 的平均值\n= 真值 1", fontsize=7.5, color=sp.BLUE, va="top")
a1.set_xlabel(r"$\sigma^2$ 的估计值（真值 $\sigma^2=1$）"); a1.set_ylabel("抽样分布的密度")
a1.set_ylim(0, 1.7); a1.legend(fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.45))
a1.set_title(f"(a) K = {K} 个观测、p = {p} 个回归参数", loc="left")
Ks = np.arange(5, 101)
for pp, col in [(2, sp.GREEN), (8, sp.PURPLE)]:
    a2.plot(Ks[Ks > pp], (Ks[Ks > pp] - pp) / Ks[Ks > pp], color=col, lw=1.6, label=f"p = {pp}")
a2.axhline(1, color=sp.BLUE, lw=1, ls="--"); a2.text(100, 1.02, "REML（无偏）", ha="right", va="bottom", fontsize=7.5, color=sp.BLUE)
a2.set_xlabel("观测个数 K"); a2.set_ylabel(r"$E(\widehat\sigma^2_{\mathrm{ML}})/\sigma^2=(K-p)/K$")
a2.set_ylim(0, 1.13); a2.legend(fontsize=7.5, loc="lower right")
a2.set_title("(b) 偏倚随 K 增大而消失", loc="left")
fig.tight_layout(); sp.save(fig, OUT / "ch4-reml-bias")

# ---- 2. MAR 脱落：可得观测的均值有偏，ML 估计无偏（4.3 节，模拟） ----
m = pd.read_csv(DAT / "mar_sim.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.85), sharey=True)
for ax, (g, col) in zip(axs, [("安慰剂", sp.BLUE), ("succimer", sp.VERMILLION)]):
    d = m[m.group == g].sort_values("week")
    ax.plot(d.week, d.truth, color=sp.INK, lw=1.2, ls="--", label="真实均值")
    ax.plot(d.week, d.available, color=col, lw=1.4, marker="o", ms=4, mfc="white", label="可得观测的样本均值")
    ax.errorbar(d.week + 0.12, d.ml, yerr=1.96 * d.ml_se, color=col, lw=1.4, marker="s", ms=3.5, capsize=2,
                label="ML 估计（95% 置信区间）")
    ax.axvspan(2.5, 6.6, color=sp.LIGHT, alpha=0.18, lw=0)
    ax.text(4.5, 27.6, "约 28% 已脱落", ha="center", fontsize=7.5, color=sp.INK2)
    ax.set_xticks(WEEKS); ax.set_xlabel("周"); ax.set_title("(a) 安慰剂组" if g == "安慰剂" else "(b) succimer 组", loc="left")
axs[0].set_ylabel("平均血铅（μg/dL）"); axs[0].set_ylim(12, 28.6)
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, fontsize=7.5, loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); sp.save(fig, OUT / "ch4-mar-dropout")

# ---- 3. 调整基线的四种分析：各周组间差的点估计与 95% 置信区间（5.6–5.7 节，表 5.5、5.7、5.8、5.9） ----
g = pd.read_csv(DAT / "group_effects.csv")
g["analysis"] = g.analysis.replace({"变化量（表 5.8）": "原始变化得分（表 5.8）", "协方差分析（表 5.9）": "调整变化得分（表 5.9）"})
order = list(dict.fromkeys(g.analysis))
cols = [sp.INK2, sp.GREEN, sp.ORANGE, sp.PURPLE]
fig, ax = plt.subplots(figsize=(5.6, 2.7))
for k, (a, col) in enumerate(zip(order, cols)):
    d = g[g.analysis == a]
    y = np.array([0, 1, 2]) * 5.5 + k
    ax.errorbar(d.est, y, xerr=1.96 * d.se, fmt="o", color=col, ms=4, capsize=2, lw=1.3, label=a)
    for yy, (e, s) in zip(y, zip(d.est, d.se)):
        ax.text(1.2, yy, f"{e:.2f}（{s:.2f}）", va="center", fontsize=7, color=col)
ax.set_yticks(np.array([0, 1, 2]) * 5.5 + 1.5, ["第 1 周", "第 4 周", "第 6 周"])
ax.invert_yaxis(); ax.axvline(0, color=sp.LIGHT, lw=0.8)
ax.set_xlim(-14.5, 5.5); ax.set_xlabel("各周的处理效应：succimer 组减安慰剂组（μg/dL）")
ax.text(1.2, -1.3, "估计值（标准误）", fontsize=7, color=sp.INK2)
ax.legend(fontsize=7, loc="lower left", frameon=True)
fig.tight_layout(); sp.save(fig, OUT / "ch5-baseline-forest")

# ---- 4. 设计矩阵与拟合均值（5.3–5.4 节，表 5.5 的参照组参数化） ----
cols = ["截距", "组别 S", "第 1 周", "第 4 周", "第 6 周", "S×第 1 周", "S×第 4 周", "S×第 6 周"]
beta = np.array([26.272, 0.268, -1.612, -2.202, -2.626, -11.406, -8.824, -3.152])
def X(s):
    M = np.zeros((4, 8)); M[:, 0] = 1; M[:, 1] = s
    for j in (1, 2, 3):
        M[j, 1 + j] = 1; M[j, 4 + j] = s
    return M
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.45))
for ax, (s, title, col) in zip(axs, [(0, "(a) 安慰剂组儿童的 $X_i$", sp.BLUE), (1, "(b) succimer 组儿童的 $X_i$", sp.VERMILLION)]):
    M = X(s)
    ax.imshow(M, cmap=plt.matplotlib.colors.ListedColormap(["white", sp.LIGHT]), vmin=0, vmax=1, aspect="auto")
    for i in range(4):
        for j in range(8):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8, color=sp.INK if M[i, j] else sp.CONTEXT)
        ax.text(8.0, i, f"{M[i] @ beta:.2f}", ha="left", va="center", fontsize=8, color=col)
    ax.set_xticks(range(8), [f"{c}\n{b:.3f}" for c, b in zip(cols, beta)], fontsize=6.3, rotation=90)
    ax.set_yticks(range(4), ["基线", "第 1 周", "第 4 周", "第 6 周"], fontsize=7.5)
    ax.tick_params(length=0); ax.grid(False)
    for sp_ in ax.spines.values(): sp_.set_visible(False)
    ax.set_xlim(-0.5, 9.3)
    ax.text(8.0, -0.85, r"$X_i\widehat\beta$", fontsize=8, color=col)
    ax.set_title(title, loc="left", fontsize=8.5)
fig.tight_layout(); sp.save(fig, OUT / "ch5-design-matrix")

# ---- 5. 剖面似然与 Wald 区间（4.4 节）：(a) 均值参数几乎重合；(b) 方差参数不对称 ----
from matplotlib.patches import Ellipse
pr = pd.read_csv(DAT / "profile_int1.csv"); ps = pd.read_csv(DAT / "profile_int1_summary.csv").iloc[0]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.7))
a1.plot(pr.b, pr.lp, color=sp.BLUE, lw=1.8, label="剖面对数似然")
bb = np.linspace(pr.b.min(), pr.b.max(), 200)
a1.plot(bb, -(bb - ps.bhat) ** 2 / (2 * ps.se ** 2), color=sp.VERMILLION, lw=1.2, ls="--", label="Wald 的二次近似")
a1.axhline(-1.92, color=sp.INK2, lw=0.8, ls=":"); a1.text(pr.b.min(), -1.80, "最大值下降 3.84/2 = 1.92", fontsize=7, color=sp.INK2)
a1.plot([ps.lo, ps.hi], [-4.6, -4.6], color=sp.BLUE, lw=3, solid_capstyle="butt")
a1.plot([ps.bhat - 1.96 * ps.se, ps.bhat + 1.96 * ps.se], [-5.1, -5.1], color=sp.VERMILLION, lw=3, solid_capstyle="butt")
a1.text(ps.hi + 0.15, -4.6, f"似然区间 ({ps.lo:.2f}, {ps.hi:.2f})", fontsize=7, va="center", color=sp.BLUE)
a1.text(ps.hi + 0.15, -5.1, f"Wald 区间 ({ps.bhat - 1.96 * ps.se:.2f}, {ps.bhat + 1.96 * ps.se:.2f})", fontsize=7, va="center", color=sp.VERMILLION)
a1.set_ylim(-7.2, 0.4); a1.set_xlabel(r"S×第 1 周 的系数 $\beta_k$"); a1.set_ylabel(r"$l_p(\beta_k)-l_p(\widehat\beta_k)$")
a1.legend(fontsize=7, loc="upper left"); a1.set_title("(a) 回归参数：两种区间几乎重合", loc="left")
tlc = pd.read_csv(HERE / "code" / "ch12_data" / "tlc.csv"); y0 = tlc.loc[tlc.trt == "Placebo", "y0"].to_numpy()
N = len(y0); rss = ((y0 - y0.mean()) ** 2).sum(); s2h = rss / N; se2 = s2h * np.sqrt(2 / N)
s = np.linspace(12, 48, 400)
lp = -N / 2 * np.log(s) - rss / (2 * s); lp -= lp.max()
a2.plot(s, lp, color=sp.BLUE, lw=1.8, label="剖面对数似然")
a2.plot(s, -(s - s2h) ** 2 / (2 * se2 ** 2), color=sp.VERMILLION, lw=1.2, ls="--", label="Wald 的二次近似")
a2.axhline(-1.92, color=sp.INK2, lw=0.8, ls=":")
from scipy.optimize import brentq
f = lambda x: -N / 2 * np.log(x) - rss / (2 * x) - (-N / 2 * np.log(s2h) - N / 2) + 1.92
lo, hi = brentq(f, 5, s2h), brentq(f, s2h, 100)
a2.plot([lo, hi], [-4.6, -4.6], color=sp.BLUE, lw=3, solid_capstyle="butt")
a2.plot([s2h - 1.96 * se2, s2h + 1.96 * se2], [-5.1, -5.1], color=sp.VERMILLION, lw=3, solid_capstyle="butt")
a2.text(14.4, -6.05, f"似然区间 ({lo:.1f}, {hi:.1f})：右侧更长", fontsize=7, color=sp.BLUE, va="center")
a2.text(14.4, -6.65, f"Wald 区间 ({s2h - 1.96 * se2:.1f}, {s2h + 1.96 * se2:.1f})：对称", fontsize=7, color=sp.VERMILLION, va="center")
a2.set_ylim(-7.2, 0.4); a2.set_xlim(12, 48); a2.set_xlabel(r"安慰剂组基线血铅的方差 $\sigma^2$")
a2.set_title(f"(b) 方差参数（N = {N}，ML 估计 {s2h:.1f}）", loc="left")
fig.tight_layout(); sp.save(fig, OUT / "ch4-profile-wald")
print(f"方差：ML {s2h:.2f}，似然区间 {lo:.2f}–{hi:.2f}，Wald {s2h - 1.96 * se2:.2f}–{s2h + 1.96 * se2:.2f}")

# ---- 6. 参照组参数化的几何意义（5.4 节，表 5.5）：假想的平行线与交互作用 ----
P = np.array([26.272, 24.660, 24.070, 23.646]); S = np.array([26.540, 13.522, 15.514, 20.762])
fig, ax = plt.subplots(figsize=(5.4, 3.0))
ax.plot(WEEKS, P, color=sp.BLUE, marker="o", ms=4, lw=1.6, label="安慰剂组")
ax.plot(WEEKS, S, color=sp.VERMILLION, marker="o", ms=4, lw=1.6, label="succimer 组")
par = P + 0.268
ax.plot(WEEKS, par, color=sp.VERMILLION, ls="--", lw=1.0, alpha=0.8, label="若两组平行（无交互作用）")
for w, a, b, lab in zip(WEEKS[1:], par[1:], S[1:], ["-11.406", "-8.824", "-3.152"]):
    ax.annotate("", (w, b), (w, a), arrowprops=dict(arrowstyle="-|>", color=sp.INK, lw=0.9))
    ax.text(w + 0.12, (a + b) / 2, f"S×第 {w} 周\n{lab}", fontsize=7, va="center")
ax.text(0.15, 27.3, "组别 S = 0.268：基线时的组间差\n（表 5.5，Z = 0.27）", fontsize=7, color=sp.INK2)
avg = np.mean(S - P)
ax.text(1.6, 11.2, f"表 5.4 的“组别”检验比较的是四个时点组间差的平均：{avg:.2f}（$\\chi^2$ = 25.43）", fontsize=7, color=sp.INK2)
ax.set_xticks(WEEKS); ax.set_xlabel("周"); ax.set_ylabel("平均血铅（μg/dL）"); ax.set_ylim(10, 29.5); ax.set_xlim(-0.3, 7.1)
ax.legend(fontsize=7, loc="upper right")
fig.tight_layout(); sp.save(fig, OUT / "ch5-parallel-anatomy")
print("四个时点组间差的平均", round(avg, 3))

# ---- 7. Lord 悖论（5.6 节，婴儿体重例子；组内标准差与相关为示意取值） ----
sd, rho = 2.0, 0.65
grp = [("男孩", np.array([22.5, 27.75]), sp.BLUE), ("女孩", np.array([21.0, 26.25]), sp.VERMILLION)]
fig, (b1, b2) = plt.subplots(1, 2, figsize=(6.4, 2.9))
xs = np.linspace(15, 29, 50)
for name, m, col in grp:
    C = sd ** 2 * np.array([[1, rho], [rho, 1]])
    val, vec = np.linalg.eigh(C); ang = np.degrees(np.arctan2(vec[1, 1], vec[0, 1])); k = np.sqrt(5.991)
    b1.add_patch(Ellipse(m, 2 * k * np.sqrt(val[1]), 2 * k * np.sqrt(val[0]), angle=ang, fill=False, ec=col, lw=1.3))
    b1.plot(xs, m[1] + rho * (xs - m[0]), color=col, lw=1.4, label=f"{name}：组内回归线")
    A = np.array([[1, 0], [-1, 1]]); C2 = A @ C @ A.T; m2 = A @ m
    val, vec = np.linalg.eigh(C2); ang = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    b2.add_patch(Ellipse((m2[0], m2[1]), 2 * k * np.sqrt(val[1]), 2 * k * np.sqrt(val[0]), angle=ang, fill=False, ec=col, lw=1.3))
    b2.plot(xs, m2[1] + (rho - 1) * (xs - m[0]), color=col, lw=1.4)
    b1.plot(*m, "o", color=col, ms=4); b2.plot(m2[0], m2[1], "o", color=col, ms=4)
b1.plot(xs, xs + 5.25, color=sp.CONTEXT, ls="--", lw=1)
x0 = 21.75
for b in (b1, b2):
    b.axvspan(x0 - 0.25, x0 + 0.25, color=sp.LIGHT, alpha=0.5, lw=0)
gap = (1 - rho) * 1.5
y_g, y_b = 26.25 + rho * (x0 - 21.0), 27.75 + rho * (x0 - 22.5)
b1.annotate("", (x0 + 0.5, y_b), (x0 + 0.5, y_g), arrowprops=dict(arrowstyle="<->", color=sp.INK, lw=0.8))
b1.annotate(f"相同基线下\n男孩高 {gap:.2f} 磅", (x0 + 0.5, (y_b + y_g) / 2), xytext=(24.0, 20.2), fontsize=7, arrowprops=dict(arrowstyle="-", color=sp.INK, lw=0.6))
b1.set_xlim(15, 29); b1.set_ylim(19, 35); b1.set_aspect("equal")
b1.set_xlabel("12 月龄体重（磅）"); b1.set_ylabel("24 月龄体重（磅）"); b1.legend(fontsize=6.6, loc="upper left")
b1.set_title("(a) 协方差分析：在同一基线处纵向切开比较", loc="left", fontsize=8)
b2.axhline(5.25, color=sp.CONTEXT, ls="--", lw=1); b2.text(15.3, 0.5, "虚线：两组平均增重都是 5.25 磅", fontsize=7, color=sp.INK2)
b2.set_xlim(15, 29); b2.set_ylim(0, 10.5)
b2.set_xlabel("12 月龄体重（磅）"); b2.set_ylabel("12 个月增重（磅）")
b2.set_title("(b) 变化得分：比较两组的平均增重", loc="left", fontsize=8)
fig.tight_layout(); sp.save(fig, OUT / "ch5-lord-paradox")

# ---- 8. 式 (5.3)：协方差分析相对于“减去基线”的相对效率（5.6 节，复合对称） ----
r = np.linspace(0, 1, 101)
fig, ax = plt.subplots(figsize=(4.4, 2.7))
for n_, col in zip([2, 3, 4, 5, 10], sp.CATEGORICAL):
    ax.plot(r, (1 + (n_ - 1) * r) / n_, color=col, lw=1.5, label=f"n = {n_}")
ax.plot(0.4, 0.52, "o", color=sp.INK, ms=5); ax.annotate("原书的例子：n = 5，ρ = 0.4\n方差比 0.52", (0.4, 0.52), xytext=(0.47, 0.25),
            fontsize=7, arrowprops=dict(arrowstyle="-", color=sp.INK, lw=0.6))
ax.axhline(1, color=sp.LIGHT, lw=0.8, ls="--")
ax.set_xlabel("重复测量之间的共同相关 ρ"); ax.set_ylabel("相对效率\n（协方差分析的方差 / 减基线的方差）")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.05); ax.legend(fontsize=7, loc="upper left", title="测量次数（含基线）", title_fontsize=7)
fig.tight_layout(); sp.save(fig, OUT / "ch5-relative-efficiency")
print("done")
