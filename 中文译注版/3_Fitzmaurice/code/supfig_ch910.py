"""第 9–10 章补充图。数据：code/ch910_data/（ch9_check.R、ch10_check.R 导出）。
在 3_Fitzmaurice 目录下运行：python3 code/supfig_ch910.py"""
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
DAT = HERE / "code" / "ch910_data"

# ---- 1. 两种信息来源（9.5–9.6 节，fev1）：个体间（各女孩的均值）与个体内（减去本人均值） ----
gm = pd.read_csv(DAT / "fev1_subject_means.csv"); ce = pd.read_csv(DAT / "fev1_centered.csv")
sm = pd.read_csv(DAT / "fev1_summary.csv").iloc[0]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.8))
a1.scatter(gm.age, gm.y, s=7, color=sp.BLUE, alpha=0.6, lw=0)
xs = np.linspace(gm.age.min(), gm.age.max(), 10)
a1.plot(xs, gm.y.mean() + sm.bC / 100 * (xs - gm.age.mean()), color=sp.VERMILLION, lw=1.6)
a1.text(0.03, 0.95, f"斜率 ×100 = {sm.bC:.3f}（横断面）", transform=a1.transAxes, fontsize=7.5, va="top", color=sp.VERMILLION)
a1.set_xlabel("该女孩各次测量的平均年龄（岁）"); a1.set_ylabel("该女孩 log(FEV$_1$/身高$^2$) 的均值")
a1.set_title(f"(a) 个体间：299 名女孩各一个点", loc="left")
a2.scatter(ce.agedev, ce.ydev, s=4, color=sp.BLUE, alpha=0.35, lw=0)
xs = np.linspace(ce.agedev.min(), ce.agedev.max(), 10)
a2.plot(xs, sm.bL / 100 * xs, color=sp.VERMILLION, lw=1.6)
a2.text(0.03, 0.95, f"斜率 ×100 = {sm.bL:.3f}（纵向）", transform=a2.transAxes, fontsize=7.5, va="top", color=sp.VERMILLION)
a2.set_xlabel("年龄减去本人平均年龄（岁）"); a2.set_ylabel("减去本人均值后的 log(FEV$_1$/身高$^2$)")
a2.set_title("(b) 个体内：1993 次测量各一个点", loc="left")
fig.tight_layout(); sp.save(fig, OUT / "ch9-between-within")

# ---- 2. 随机效应估计量给个体间信息的权重 w（9.3、9.6 节的公式） ----
def w(n, ry, rx):
    return (1 - ry) * rx / ((1 - ry) + n * ry * (1 - rx))
n = np.linspace(1, 15, 200)
fig, ax = plt.subplots(figsize=(5.6, 2.8))
for ry, col in zip([0.1, 0.3, 0.5, 0.69, 0.9], sp.CATEGORICAL):
    ax.plot(n, w(n, ry, sm.rx), color=col, lw=1.5, label=f"ρ$_y$ = {ry}")
ax.plot(sm.nbar, sm.w, "o", color=sp.INK, ms=5)
ax.annotate(f"肺功能数据：$\\bar{{n}}$ = {sm.nbar:.2f}，ρ$_y$ = {sm.ry:.2f}\nw = {sm.w:.3f}", (sm.nbar, sm.w), xytext=(6.0, 0.125),
            fontsize=7.5, arrowprops=dict(arrowstyle="-", color=sp.INK, lw=0.6))
ax.set_xlabel("每名研究对象的平均测量次数 n"); ax.set_ylabel("个体间信息所占的权重 w")
ax.set_title(f"协变量的个体间变异比例 ρ$_x$ = {sm.rx:.3f}（年龄）", loc="left", fontsize=8)
ax.set_xlim(1, 15); ax.set_ylim(0, None); ax.legend(fontsize=7, title="响应的个体间\n变异比例", title_fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig.tight_layout(); sp.save(fig, OUT / "ch9-weight-w")

# ---- 3. Cholesky 变换去掉了残差之间的相关（10.3 节，fat 数据表 10.1 的模型） ----
r = pd.read_csv(DAT / "fat_resid_m1.csv")
r["k"] = r.groupby("id").cumcount()
nx = r.groupby("id").shift(-1)
pr = pd.DataFrame({"r0": r.r, "r1": nx.r, "s0": r.rs, "s1": nx.rs}).dropna()
fig, (b1, b2) = plt.subplots(1, 2, figsize=(6.0, 2.9))
c1 = np.corrcoef(pr.r0, pr.r1)[0, 1]; c2 = np.corrcoef(pr.s0, pr.s1)[0, 1]
b1.scatter(pr.r0, pr.r1, s=5, color=sp.BLUE, alpha=0.45, lw=0)
b1.set_xlabel("第 j 次测量的残差 $r_{ij}$"); b1.set_ylabel("同一女孩第 j+1 次的残差")
b1.set_title(f"(a) 未变换的残差：相关系数 {c1:.2f}", loc="left")
b2.scatter(pr.s0, pr.s1, s=5, color=sp.VERMILLION, alpha=0.45, lw=0)
b2.set_xlabel("第 j 个变换残差 $r^*_{ij}$"); b2.set_ylabel("同一女孩第 j+1 个变换残差")
b2.set_title(f"(b) 变换残差：相关系数 {c2:.2f}", loc="left")
for b in (b1, b2):
    b.axhline(0, color=sp.LIGHT, lw=0.6); b.axvline(0, color=sp.LIGHT, lw=0.6)
fig.tight_layout(); sp.save(fig, OUT / "ch10-chol-lag1")
print(f"相邻残差对 {len(pr)} 对；相关：未变换 {c1:.3f}，变换后 {c2:.3f}")

# ---- 4. 每名女孩的马氏距离与卡方参照分布（10.6 节） ----
m = pd.read_csv(DAT / "fat_mahal.csv")
fig, ax = plt.subplots(figsize=(4.8, 2.9))
jit = np.random.default_rng(1).uniform(-0.18, 0.18, len(m))
ax.scatter(m.n + jit, m.d, s=9, color=sp.BLUE, alpha=0.6, lw=0)
nn = np.arange(m.n.min(), m.n.max() + 1)
ax.step(nn, stats.chi2.ppf(0.95, nn), where="mid", color=sp.ORANGE, lw=1.2, label="卡方分布 95% 分位数（P = 0.05）")
ax.step(nn, stats.chi2.ppf(0.99, nn), where="mid", color=sp.VERMILLION, lw=1.2, label="卡方分布 99% 分位数（P = 0.01）")
for _, row in m[m.p < 0.01].iterrows():
    ax.annotate(f"id {int(row.id)}", (row.n, row.d), xytext=(row.n + 0.7, row.d), fontsize=7.5, va="center",
                arrowprops=dict(arrowstyle="-", color=sp.INK, lw=0.6))
ax.set_xlabel("该女孩的测量次数 $n_i$（卡方分布的自由度）"); ax.set_ylabel("Mahalanobis 距离 $d_i = r_i^{*\\prime} r_i^*$")
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout(); sp.save(fig, OUT / "ch10-mahalanobis")
print("P<0.05:", (m.p < 0.05).sum(), "P<0.01:", list(m.id[m.p < 0.01]), "n_i 范围", m.n.min(), m.n.max())

# ---- 5. 固定效应与随机效应估计量的偏倚与方差（9.3 节；模拟，参数为示意） ----
def sim(gamma, R=4000, N=50, n=4, beta=1.0, seed=7):
    rng = np.random.default_rng(seed)
    fe = np.empty(R); re_ = np.empty(R)
    for k in range(R):
        mu = rng.normal(0, 1, N)                              # 协变量的个体均值（个体间部分）
        x = mu[:, None] + rng.normal(0, 1, (N, n))            # 协变量：个体间方差 1，个体内方差 1
        a = gamma * mu + rng.normal(0, np.sqrt(1 - gamma**2 * 1), N) if gamma else rng.normal(0, 1, N)
        y = a[:, None] + beta * x + rng.normal(0, 1, (N, n))
        xd = x - x.mean(1, keepdims=True); yd = y - y.mean(1, keepdims=True)
        fe[k] = (xd * yd).sum() / (xd ** 2).sum()
        s2e = ((yd - fe[k] * xd) ** 2).sum() / (N * n - N - 1)               # 个体内残差方差
        xb, yb = x.mean(1), y.mean(1); bb = np.polyfit(xb, yb, 1)
        s2b = max(np.var(yb - np.polyval(bb, xb), ddof=2) - s2e / n, 0)    # 个体间方差（矩估计）
        th = 1 - np.sqrt(s2e / (s2e + n * s2b))
        xs = x - th * xb[:, None]; ys = y - th * yb[:, None]
        X = np.column_stack([np.full(N * n, 1 - th), xs.ravel()])
        re_[k] = np.linalg.lstsq(X, ys.ravel(), rcond=None)[0][1]
    return fe, re_
res = {g: sim(g) for g in (0.0, 0.6)}
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
bins = np.linspace(0.55, 1.45, 46)
for ax, g, ttl in zip(axs, (0.0, 0.6), ("(a) 个体效应与协变量无关", "(b) 个体效应与协变量的个体均值相关")):
    fe, re_ = res[g]
    ax.hist(fe, bins=bins, density=True, color=sp.BLUE, histtype="step", lw=1.5, label="固定效应估计量")
    ax.hist(re_, bins=bins, density=True, color=sp.VERMILLION, histtype="step", lw=1.5, label="随机效应估计量")
    ax.axvline(1, color=sp.INK, lw=1, ls="--")
    ax.set_title(ttl, loc="left", fontsize=8); ax.set_xlabel("β 的估计值（真值 1）")
    txt = "均值（标准差）\n" + "\n".join(f"{nm} {v.mean():.3f}（{v.std():.3f}）" for nm, v in (("固定效应", fe), ("随机效应", re_)))
    ax.text(0.02, 0.97, txt, transform=ax.transAxes, fontsize=6.8, va="top")
    print(ttl, f"FE {fe.mean():.3f} ({fe.std():.3f})  RE {re_.mean():.3f} ({re_.std():.3f})")
axs[0].set_ylabel("密度"); axs[1].legend(fontsize=7, loc="upper right")
fig.tight_layout(); sp.save(fig, OUT / "ch9-fe-re-bias")

# ---- 6. 去个体均值消去时不变混杂（9.2 节；示意数据） ----
rng = np.random.default_rng(3)
xbar = np.array([1.0, 2.0, 3.0, 4.0, 5.0]); off = np.array([-0.75, -0.25, 0.25, 0.75])
alpha = -2.0 * xbar + rng.normal(0, 0.2, 5)                    # 个体效应与协变量的个体均值负相关
X = xbar[:, None] + off[None, :]; Y = 12 + alpha[:, None] + 1.0 * X + rng.normal(0, 0.15, X.shape)
bp = np.polyfit(X.ravel(), Y.ravel(), 1)[0]
Xd = X - X.mean(1, keepdims=True); Yd = Y - Y.mean(1, keepdims=True); bfe = (Xd * Yd).sum() / (Xd ** 2).sum()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.7))
for i in range(5):
    c = sp.CATEGORICAL[i]
    a1.scatter(X[i], Y[i], s=14, color=c, zorder=3)
    a1.plot(X[i].mean(), Y[i].mean(), "o", mfc="white", mec=c, ms=8, mew=1.2, zorder=2)
    a2.scatter(Xd[i], Yd[i], s=14, color=c, zorder=3)
xs = np.linspace(0, 6, 10); a1.plot(xs, np.polyval(np.polyfit(X.ravel(), Y.ravel(), 1), xs), color=sp.INK2, ls="--", lw=1.2)
a1.text(0.97, 0.95, f"不分个体的最小二乘斜率 {bp:.2f}", transform=a1.transAxes, ha="right", va="top", fontsize=7.5, color=sp.INK2)
a1.set_title("(a) 原始数据：空心圈为各人的均值", loc="left"); a1.set_xlabel("$X_{ij}$"); a1.set_ylabel("$Y_{ij}$")
xs = np.linspace(-1, 1, 10); a2.plot(xs, bfe * xs, color=sp.INK, lw=1.3)
a2.text(0.03, 0.95, f"固定效应估计 {bfe:.2f}（真值 1）", transform=a2.transAxes, va="top", fontsize=7.5)
a2.set_title("(b) 减去各人均值之后", loc="left"); a2.set_xlabel("$X_{ij} - \\overline{X}_i$"); a2.set_ylabel("$Y_{ij} - \\overline{Y}_i$")
fig.tight_layout(); sp.save(fig, OUT / "ch9-demeaning")
print(f"去均值示意：合并斜率 {bp:.3f}，固定效应 {bfe:.3f}")

# ---- 7. 体脂数据：两个均值模型的拟合曲线与分段平均（10.6 节，表 10.1、10.2 的估计值） ----
r1 = pd.read_csv(DAT / "fat_resid_m1.csv"); r2 = pd.read_csv(DAT / "fat_resid_m2.csv")
r1["y"] = r1.r + r1.pred
edges = np.arange(-6, 5.01, 0.5); r1["bin"] = pd.cut(r1.time, edges); r2["bin"] = pd.cut(r2.time, edges)
g = r1.groupby("bin", observed=True)
mid = np.array([b.mid for b in g.y.mean().index]); mn = g.y.mean().values; se = (g.y.std() / np.sqrt(g.y.count())).values; cnt = g.y.count().values
keep = cnt >= 15
ts = np.linspace(-6, 4.6, 300); tp = np.maximum(ts, 0)
f1 = 21.3614 + 0.4171 * ts + 2.0471 * tp; f2 = 20.4201 - 0.0155 * ts + 4.8439 * tp - 0.6469 * tp ** 2
fig, c1 = plt.subplots(figsize=(4.6, 2.8))
c1.errorbar(mid[keep], mn[keep], yerr=1.96 * se[keep], fmt="o", ms=3, color=sp.CONTEXT, ecolor=sp.LIGHT, lw=1, zorder=1, label="每半年一段的观测均值")
c1.plot(ts, f1, color=sp.BLUE, lw=1.5, label="表 10.1：分段线性")
c1.plot(ts, f2, color=sp.VERMILLION, lw=1.5, label="表 10.2：初潮后加二次项")
c1.axvline(0, color=sp.LIGHT, lw=0.8); c1.set_xlabel("距初潮的时间（年）"); c1.set_ylabel("体脂百分比（%）")
c1.legend(fontsize=6.8, loc="upper left")
fig.tight_layout(); sp.save(fig, OUT / "ch10-mean-curves")
print("分段（每段至少 15 个观测）", keep.sum(), "段；最少", cnt[keep].min())

# ---- 8. 变换残差的半变异点云（10.5 节的告诫；体脂数据修正模型，对应图 10.11） ----
from statsmodels.nonparametric.smoothers_lowess import lowess
pairs = []
for i, d in r2.groupby("id"):
    v = d.rs.values; tt = d.times.values
    for j in range(len(v)):
        for k in range(j + 1, len(v)):
            pairs.append((i, abs(tt[j] - tt[k]), 0.5 * (v[j] - v[k]) ** 2))
P = pd.DataFrame(pairs, columns=["id", "h", "g"])
top = P.g.abs().idxmax(); idx = int(P.id[top])
fig, ax = plt.subplots(figsize=(5.8, 3.0))
cap = 6; inn = P.g <= cap
ax.scatter(P.h[inn], P.g[inn], s=3, color=sp.CONTEXT, alpha=0.35, lw=0, label=f"同一女孩的残差对（{len(P)} 对）")
o = P.id == idx
ax.scatter(P.h[o], np.minimum(P.g[o], cap), s=14, color=sp.VERMILLION, lw=0, zorder=3, label=f"涉及 id {idx} 的残差对（超出 {cap} 的画在顶端）")
L1 = lowess(P.g, P.h, frac=0.3, it=0); L2 = lowess(P.g[~o], P.h[~o], frac=0.3, it=0)   # it=0：普通均值平滑，不做稳健化
ax.plot(L1[:, 0], L1[:, 1], color=sp.BLUE, lw=1.6, label="全部残差对的 lowess 曲线")
ax.axhline(1, color=sp.INK, lw=0.8); ax.axhline(stats.chi2.ppf(0.5, 1) / 1, color=sp.INK2, lw=0.8, ls="--")
ax.text(1.0, 1.0, " 均值 1", transform=ax.get_yaxis_transform(), va="center", fontsize=7); ax.text(1.0, stats.chi2.ppf(0.5, 1), " 中位数 0.455", transform=ax.get_yaxis_transform(), va="center", fontsize=7, color=sp.INK2)
ax.set_ylim(0, cap + 0.2); ax.set_xlabel("两次测量变换时间之差的绝对值"); ax.set_ylabel("$\\frac{1}{2}(r^*_{ij} - r^*_{ik})^2$")
ax.legend(fontsize=6.6, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, frameon=False)
fig.tight_layout(); sp.save(fig, OUT / "ch10-semivariogram-cloud")
print(f"lowess 范围 {L1[:,1].min():.2f}–{L1[:,1].max():.2f}；去掉后 {L2[:,1].min():.2f}–{L2[:,1].max():.2f}"); print(f"半变异点云：{len(P)} 对，超出 {cap} 的 {(~inn).sum()} 对，最大值 {P.g.max():.1f} 来自 id {idx}（{o.sum()} 对）；均值 {P.g.mean():.3f}，中位数 {P.g.median():.3f}")

# ---- 9. 经验 BLUP 的直方图看不出随机效应的真实分布（10.5 节的告诫；模拟） ----
rng = np.random.default_rng(11)
N, n, se_ = 300, 4, 3.0
b = np.where(rng.random(N) < 0.5, -1.5, 1.5) + rng.normal(0, 0.3, N)
ybar = b + rng.normal(0, se_ / np.sqrt(n), N)
s2b = b.var(); k = s2b / (s2b + se_ ** 2 / n); blup = k * ybar
fig, (d1, d2) = plt.subplots(1, 2, figsize=(6.0, 2.6), sharex=True)
bins = np.linspace(-4.5, 4.5, 37)
d1.hist(b, bins=bins, color=sp.BLUE, alpha=0.75); d1.set_title(f"(a) 真实的随机截距（方差 {b.var():.2f}）", loc="left")
d2.hist(blup, bins=bins, color=sp.VERMILLION, alpha=0.75, density=False)
xx = np.linspace(-4.5, 4.5, 200); d2.plot(xx, len(blup) * (bins[1] - bins[0]) * stats.norm.pdf(xx, blup.mean(), blup.std()), color=sp.INK, lw=1)
d2.set_title(f"(b) 经验 BLUP（方差 {blup.var():.2f}）", loc="left")
for d in (d1, d2): d.set_xlabel("随机截距"); 
d1.set_ylabel("人数")
fig.tight_layout(); sp.save(fig, OUT / "ch10-blup-shrinkage")
print(f"BLUP 模拟：收缩系数 {k:.2f}，真实方差 {b.var():.2f}，BLUP 方差 {blup.var():.2f}，Shapiro P {stats.shapiro(blup).pvalue:.3f}（真实 b 的 {stats.shapiro(b).pvalue:.1e}）")

print("done")
