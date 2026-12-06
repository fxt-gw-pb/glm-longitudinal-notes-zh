"""第 3 章补充图。数据由 code/ch3_check.R 导出到 code/ch3_data/，
在 3_Fitzmaurice 目录下运行：python3 code/supfig_ch3.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from statsmodels.nonparametric.smoothers_lowess import lowess

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DAT = HERE / "code" / "ch3_data"
tlc = pd.read_csv(DAT / "tlc.csv")
fev = pd.read_csv(DAT / "fev1.csv")
WEEKS = [0, 1, 4, 6]
Y = ["y0", "y1", "y4", "y6"]
pla = tlc[tlc.trt == "Placebo"][Y]


def ellipse(ax, mu, S, d2, **kw):
    """标准化距离 (y-mu)' S^{-1} (y-mu) = d2 的等高椭圆。"""
    val, vec = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    w, h = 2 * np.sqrt(d2 * val[1]), 2 * np.sqrt(d2 * val[0])
    ax.add_patch(Ellipse(mu, w, h, angle=ang, fill=False, **kw))


# ---- 1. 标准化距离：同样远的两个点，标准化距离可以差很多（3.2 节，多元正态分布） ----
d = pla[["y0", "y1"]].to_numpy()
mu = d.mean(0); S = np.cov(d.T); Si = np.linalg.inv(S)
r = S[0, 1] / np.sqrt(S[0, 0] * S[1, 1])
pts = {"A": mu + np.array([5.0, 5.0]), "B": mu + np.array([5.0, -5.0])}
fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.9))
for ax, (S_use, title) in zip(axes, [(S, f"按样本协方差（相关 {r:.2f}）"),
                                    (np.diag(np.diag(S)), "假装两次测量不相关（相关 0）")]):
    Siu = np.linalg.inv(S_use)
    ax.scatter(d[:, 0], d[:, 1], s=7, color=sp.CONTEXT, lw=0, label="安慰剂组儿童")
    for k, d2 in enumerate([1, 4, 9]):
        ellipse(ax, mu, S_use, d2, color=sp.BLUE, lw=0.9, ls=["-", "--", ":"][k])
    ax.plot(*mu, marker="+", color=sp.INK, ms=8, mew=1.2)
    for name, p in pts.items():
        dm = (p - mu) @ Siu @ (p - mu)
        ax.plot(*p, marker="o", ms=5, color=sp.VERMILLION)
        ax.plot([mu[0], p[0]], [mu[1], p[1]], color=sp.VERMILLION, lw=0.8)
        ax.annotate(f"{name}：标准化距离 {dm:.1f}", p, xytext=(5, 4 if name == "A" else -10),
                    textcoords="offset points", color=sp.VERMILLION, fontsize=7.5)
    ax.set_title(title)
    ax.set_xlabel("基线血铅（$\\mu$g/dL）"); ax.set_xlim(14, 40); ax.set_ylim(10, 40)
    ax.set_aspect("equal", adjustable="box")
axes[0].set_ylabel("第 1 周血铅（$\\mu$g/dL）")
fig.tight_layout(); sp.save(fig, OUT / "ch3-mahalanobis")
print("ch3-mahalanobis: mu", mu.round(2), "S", S.round(1).tolist(), "r", round(r, 3),
      {k: round(float((p - mu) @ Si @ (p - mu)), 2) for k, p in pts.items()})


# ---- 2. lowess 的一个窗口，以及窗口宽度（带宽）的影响（3.3 节） ----
x = fev.age.to_numpy(); y = fev.lr.to_numpy()
keep = y > -0.5          # 去掉 1 个极端低值（-0.89，原书图 3.6 的纵轴也只到 -0.25 附近）
x, y = x[keep], y[keep]
fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.7), sharey=True)
ax = axes[0]
t0, frac = 12.0, 0.3
dist = np.abs(x - t0); h = np.sort(dist)[int(np.ceil(frac * len(x))) - 1]
w = np.clip(1 - (dist / h) ** 3, 0, None) ** 3       # 三次方权重（tricube）
inw = w > 0
ax.scatter(x[~inw], y[~inw], s=3, color=sp.LIGHT, lw=0)
sc = ax.scatter(x[inw], y[inw], s=4, c=w[inw], cmap="viridis_r", vmin=0, vmax=1, lw=0)
b = np.polyfit(x[inw], y[inw], 1, w=np.sqrt(w[inw]))
xx = np.array([t0 - h, t0 + h])
ax.plot(xx, np.polyval(b, xx), color=sp.VERMILLION, lw=1.4)
ax.plot(t0, np.polyval(b, t0), marker="o", color=sp.VERMILLION, ms=5)
ax.axvspan(t0 - h, t0 + h, color=sp.ORANGE, alpha=0.08, lw=0)
ax.axvline(t0, color=sp.INK2, lw=0.6, ls=":")
ax.annotate(f"t = {t0:.0f} 岁处的估计", (t0, np.polyval(b, t0)), xytext=(-62, 34), textcoords="offset points",
            fontsize=7.5, color=sp.VERMILLION, arrowprops=dict(arrowstyle="-", color=sp.VERMILLION, lw=0.6))
ax.set_title(f"一个窗口（宽 {2 * h:.1f} 岁，含 {frac:.0%} 的观测）")
cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02); cb.set_label("权重", fontsize=7.5)
ax.set_xlabel("年龄（岁）"); ax.set_ylabel("log(FEV$_1$/身高)")
ax = axes[1]
ax.scatter(x, y, s=2.5, color=sp.LIGHT, lw=0)
for f, col, lw, lab in [(0.01, sp.ORANGE, 0.8, "窗口很窄（1%）"), (0.3, sp.VERMILLION, 1.6, "中等（30%）")]:
    z = lowess(y, x, frac=f, it=3)
    ax.plot(z[:, 0], z[:, 1], color=col, lw=lw, label=lab)
bl = np.polyfit(x, y, 1); xx = np.array([x.min(), x.max()])
ax.plot(xx, np.polyval(bl, xx), color=sp.BLUE, lw=1.2, ls="--", label="无限宽（即直线回归）")
ax.set_title("不同窗口宽度的 lowess 曲线")
ax.set_xlabel("年龄（岁）"); ax.legend(loc="lower right", fontsize=7.5)
fig.tight_layout(); sp.save(fig, OUT / "ch3-lowess")
print("ch3-lowess: h =", round(h, 2), "fit at 12 =", round(float(np.polyval(b, t0)), 3))


# ---- 3. 边际正态不等于联合正态；TLC 残差的两两散点图（3.2 节，多元正态性的图示检查） ----
rng = np.random.default_rng(3)
n = 700
z1 = rng.standard_normal(n); s = np.where(rng.random(n) < 0.5, 0.93, -0.93)
z2 = s * z1 + np.sqrt(1 - 0.93 ** 2) * rng.standard_normal(n)   # 两个二元正态（相关 ±0.93）各半混合：边际仍为 N(0,1)
fig, axes = plt.subplots(1, 3, figsize=(6.0, 2.35), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
ax = axes[0]
ax.scatter(z1, z2, s=4, color=sp.BLUE, alpha=0.55, lw=0)
g = np.linspace(-3.3, 3.3, 200); phi = np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi)
ax.fill_between(g, -3.3, -3.3 + 1.6 * phi, color=sp.LIGHT, lw=0)
ax.fill_betweenx(g, -3.3, -3.3 + 1.6 * phi, color=sp.LIGHT, lw=0)
ax.text(1.2, -3.15, "$e_1$ 的分布：正态", fontsize=7, color=sp.INK2)
ax.text(-3.15, 2.75, "$e_2$ 的分布：正态", fontsize=7, color=sp.INK2)
ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3); ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("$e_1$"); ax.set_ylabel("$e_2$", labelpad=0)
ax.set_title("分量都正态，联合却呈 X 形", fontsize=8.5)
res = (pla - pla.mean()).to_numpy()
for a, (i, j) in zip(axes[1:], [(0, 1), (0, 3)]):
    a.scatter(res[:, i], res[:, j], s=7, color=sp.VERMILLION, alpha=0.7, lw=0)
    rr = np.corrcoef(res[:, i], res[:, j])[0, 1]
    a.set_xlabel(f"第 {WEEKS[i]} 周残差"); a.set_ylabel(f"第 {WEEKS[j]} 周残差", labelpad=0)
    a.set_xlim(-14, 16); a.set_ylim(-14, 16); a.set_aspect("equal", adjustable="box")
    a.set_title(f"TLC 安慰剂组（r = {rr:.2f}）", fontsize=8.5)
fig.tight_layout(w_pad=1.2); sp.save(fig, OUT / "ch3-mvn-check")
print("ch3-mvn-check: corr(z1,z2) =", round(np.corrcoef(z1, z2)[0, 1], 2), "sd z2", round(z2.std(), 2))


# ---- 4. 3.2 节示例模型的三个参数在图上是什么（示意数值，不是估计值） ----
b1, b2, b3 = 26.0, -0.4, -1.1
fig, ax = plt.subplots(figsize=(4.6, 2.7))
tt = np.linspace(0, 6, 50)
ax.plot(tt, b1 + b2 * tt, color=sp.BLUE, lw=1.6, label="安慰剂组：$E(Y_{ij}|X_{ij}) = \\beta_1 + \\beta_2 t_j$")
ax.plot(tt, b1 + (b2 + b3) * tt, color=sp.VERMILLION, lw=1.6,
        label="succimer 组：$E(Y_{ij}|X_{ij}) = \\beta_1 + (\\beta_2 + \\beta_3) t_j$")
ax.plot(0, b1, marker="o", color=sp.INK, ms=4)
ax.annotate("共同截距 $\\beta_1$（第 0 周的均值）", (0, b1), xytext=(10, 8), textcoords="offset points", fontsize=7.5)
# 斜率三角形
for x0, sl, col, txt in [(1.0, b2, sp.BLUE, "$\\beta_2$"), (1.0, b2 + b3, sp.VERMILLION, "$\\beta_2+\\beta_3$")]:
    y0 = b1 + sl * x0
    ax.plot([x0, x0 + 1, x0 + 1], [y0, y0, y0 + sl], color=col, lw=0.7, ls=":")
    ax.text(x0 + 1.06, y0 + sl / 2, txt, color=col, fontsize=7.5, va="center")
ax.text(1.5, b1 + b2 * 1 + 0.35, "1 周", fontsize=6.8, color=sp.INK2, ha="center")
# 第 6 周两线之差 = 6 β3
ya, yb = b1 + b2 * 6, b1 + (b2 + b3) * 6
ax.annotate("", (6.15, yb), (6.15, ya), arrowprops=dict(arrowstyle="<->", color=sp.INK2, lw=0.8))
ax.text(6.25, (ya + yb) / 2, "$6\\beta_3$", fontsize=7.5, va="center")
ax.set_xticks(WEEKS); ax.set_xlim(-0.3, 7); ax.set_ylim(14, 28)
ax.set_xlabel("时间 $t_j$（周）"); ax.set_ylabel("平均血铅水平"); ax.legend(fontsize=7, loc="lower left")
fig.tight_layout(); sp.save(fig, OUT / "ch3-design")


# ---- 5. 图 3.3 的 50 个 0/1 摊开：千层饼图与各周比例（3.3 节） ----
s = tlc[tlc.trt == "Succimer"][Y].to_numpy() > 10
pat = ["".join("1" if v else "0" for v in r) for r in s]
order = sorted(range(len(s)), key=lambda i: (-pat.count(pat[i]), pat[i]))
M = s[order].astype(float)
fig, axes = plt.subplots(1, 2, figsize=(5.6, 3.0), gridspec_kw=dict(width_ratios=[1, 1.25]))
ax = axes[0]
from matplotlib.colors import ListedColormap
ax.imshow(M, aspect="auto", cmap=ListedColormap([sp.SKY, sp.VERMILLION]), interpolation="nearest")
ax.set_xticks(range(4)); ax.set_xticklabels([f"第 {w} 周" for w in WEEKS])
ax.set_yticks([]); ax.set_ylabel("50 名儿童（按模式排序）"); ax.grid(False)
for y in np.arange(-0.5, 50, 1):
    ax.axhline(y, color="white", lw=0.3)
ax.set_title("每行一名儿童", fontsize=8.5)
y0 = 0
for pt in sorted(set(pat), key=lambda p: (-pat.count(p), p)):
    k = pat.count(pt)
    if k >= 4:
        ax.text(3.62, y0 + k / 2 - 0.5, f"{pt}：{k} 人", va="center", fontsize=6.8, color=sp.INK2)
    y0 += k
ax.set_xlim(-0.5, 3.5)
ax = axes[1]
pr = s.mean(0)
ax.plot(WEEKS, pr * 100, marker="o", color=sp.VERMILLION, lw=1.3)
for w, p_, k in zip(WEEKS, pr, s.sum(0)):
    ax.annotate(f"{k}/50", (w, p_ * 100), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.5)
ax.set_ylim(0, 110); ax.set_xticks(WEEKS); ax.set_xlabel("时间（周）"); ax.set_ylabel("血铅 > 10 $\\mu$g/dL 的比例（%）")
ax.set_title("各周的比例", fontsize=8.5)
import matplotlib.patches as mpatches
axes[1].legend(handles=[mpatches.Patch(color=sp.VERMILLION, label="> 10（记为 1）"), mpatches.Patch(color=sp.SKY, label="$\\leq$ 10（记为 0）")],
               loc="lower right", fontsize=7)
fig.tight_layout(w_pad=4); sp.save(fig, OUT / "ch3-lasagna")
print("ch3-lasagna: patterns", {p: pat.count(p) for p in sorted(set(pat), key=lambda p: -pat.count(p))})


# ---- 6. 协方差的三种处理：非结构化、复合对称、相关随间隔衰减；参数个数（3.5 节） ----
C = pla.corr().to_numpy(); V = pla.var().to_numpy()
iu = np.triu_indices(4, 1)
cs = np.full((4, 4), C[iu].mean()); np.fill_diagonal(cs, 1)
lag = np.abs(np.subtract.outer(WEEKS, WEEKS)).astype(float)
grid = np.linspace(0.80, 0.999, 2000)
rho = grid[np.argmin([((r ** lag[iu] - C[iu]) ** 2).sum() for r in grid])]
ar = rho ** lag
fig = plt.figure(figsize=(6.6, 2.4))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.05], wspace=0.45, left=0.07, right=0.99, bottom=0.2, top=0.86)
labs = [f"第{w}周" for w in WEEKS]
for k, (Mx, ttl) in enumerate([(C, "非结构化（样本）\n10 个参数"), (cs, "复合对称\n2 个参数"),
                               (ar, f"相关随间隔衰减\n2 个参数（ρ = {rho:.3f}）")]):
    a = fig.add_subplot(gs[0, k])
    a.imshow(Mx, cmap="viridis", vmin=0.6, vmax=1)
    for i in range(4):
        for j in range(4):
            a.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=6,
                   color="white" if Mx[i, j] < 0.85 else sp.INK)
    a.set_xticks(range(4)); a.set_xticklabels(labs, fontsize=6, rotation=45); a.set_yticks(range(4))
    a.set_yticklabels(labs if k == 0 else [], fontsize=6); a.grid(False); a.set_title(ttl, fontsize=7.5)
a = fig.add_subplot(gs[0, 3])
nn = np.arange(2, 13)
a.plot(nn, nn * (nn + 1) / 2, marker="o", ms=3, color=sp.BLUE, label="非结构化")
a.plot(nn, np.full_like(nn, 2), color=sp.ORANGE, lw=1.3, label="复合对称、衰减")
for n_, txt, off in [(4, "n = 4：10 个", (14, -2)), (10, "n = 10：55 个", (-58, 12))]:
    a.annotate(txt, (n_, n_ * (n_ + 1) / 2), xytext=off, textcoords="offset points", fontsize=6.5,
               arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.5))
a.set_xlabel("测量时点数 n"); a.set_ylabel("参数个数", labelpad=2); a.legend(fontsize=6.2, loc="upper left", handlelength=1.2)
a.set_ylim(0, 95); a.set_xticks([2, 4, 6, 8, 10, 12])
a.set_title("参数个数随 n 增长", fontsize=7.5)
sp.save(fig, OUT / "ch3-cov")
print("ch3-cov: CS corr", round(C[iu].mean(), 3), "rho", round(rho, 3), "vars", V.round(1))


# ---- 7. 汇总指标的两个盲区：AUC 相同、轨迹不同；不平衡数据下个体斜率的方差不等（3.6 节） ----
fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.7))
ax = axes[0]
for cid, col, mk in [(83, sp.BLUE, "o"), (22, sp.VERMILLION, "s")]:
    r = tlc[tlc.id == cid].iloc[0]; v = r[Y].to_numpy(float)
    auc = np.trapezoid(v, WEEKS)
    grp = "安慰剂组" if r.trt == "Placebo" else "succimer 组"
    ax.plot(WEEKS, v, marker=mk, ms=4, color=col, label=f"{grp}一名儿童：AUC = {auc:.1f}")
    ax.fill_between(WEEKS, 0, v, color=col, alpha=0.10, lw=0)
ax.set_xticks(WEEKS); ax.set_ylim(0, 35); ax.set_xlabel("时间（周）"); ax.set_ylabel("血铅水平（$\\mu$g/dL）")
ax.legend(fontsize=7, loc="lower center"); ax.set_title("两条轨迹，几乎相同的 AUC", fontsize=8.5)
ax = axes[1]
rows = []
for k, g in fev.groupby("id"):
    if len(g) >= 2:
        rows.append((len(g), np.polyfit(g.age, g.lr, 1)[0]))
rr = pd.DataFrame(rows, columns=["n", "b"])
jit = np.random.default_rng(5).uniform(-0.25, 0.25, len(rr))
ax.scatter(rr.n + jit, rr.b, s=5, color=sp.BLUE, alpha=0.6, lw=0)
sd = rr.groupby("n").b.std()
ax.plot(sd.index, rr.b.median() + 2 * sd.values, color=sp.INK2, lw=0.8, ls="--", label="中位数 ± 2 × 各组标准差")
ax.plot(sd.index, rr.b.median() - 2 * sd.values, color=sp.INK2, lw=0.8, ls="--")
ax.set_ylim(-0.15, 0.35); ax.set_xticks(range(2, 13))
ax.set_xlabel("该女孩的测量次数 $n_i$"); ax.set_ylabel("个体斜率（每岁）", labelpad=1)
ax.legend(fontsize=7, loc="upper right"); ax.set_title(f"Topeka 女孩各自的斜率（{len(rr)} 人）", fontsize=8.5)
fig.tight_layout(); sp.save(fig, OUT / "ch3-summary")
print("ch3-summary: n girls", len(rr), "sd by n", sd.round(3).to_dict(), "clipped", int(((rr.b < -0.15) | (rr.b > 0.35)).sum()))
