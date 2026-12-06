"""第 2 章补充图。运行：python3 code/supfig_ch2.py（在任意目录均可）"""
import sys
from pathlib import Path
import numpy as np
from scipy import stats
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"

# 表 2.1 数据
town = np.array([0, 1, 1, 0, 2, 3, 0, 1, 1, 1, 1, 2, 0, 1, 3, 0, 1, 2, 1, 3, 3, 4, 1, 3, 2, 0])
country = np.array([2, 0, 3, 0, 0, 1, 1, 1, 1, 0, 0, 2, 2, 0, 1, 2, 0, 0, 1, 1, 1, 0, 2])
th = np.concatenate([town, country]).mean()

# 表 2.3 数据
age_b = np.array([40, 38, 40, 35, 36, 37, 41, 40, 37, 38, 40, 38])
wt_b = np.array([2968, 2795, 3163, 2925, 2625, 2847, 3292, 3473, 2628, 3176, 3421, 2975])
age_g = np.array([40, 36, 40, 38, 42, 39, 40, 37, 36, 38, 39, 40])
wt_g = np.array([3317, 2729, 2935, 2754, 3210, 2817, 3126, 2539, 2412, 2991, 2875, 3231])

# 1. 慢性病：观测频率与两个模型的 Poisson 概率
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
v = np.arange(0, 5)
for ax, y, name in [(axes[0], town, "城镇组（$K_1=26$）"), (axes[1], country, "乡村组（$K_2=23$）")]:
    obs = np.array([(y == k).sum() for k in v]) / len(y)
    ax.bar(v, obs, width=0.6, color=sp.SKY, label="观测频率")
    ax.plot(v - 0.12, stats.poisson.pmf(v, th), "s", color=sp.ORANGE, ms=5,
            label=rf"模型 (2.1)：$\hat\theta={th:.3f}$")
    ax.plot(v + 0.12, stats.poisson.pmf(v, y.mean()), "o", color=sp.VERMILLION, ms=5,
            label=rf"模型 (2.2)：$\hat\theta_j={y.mean():.3f}$")
    ax.set_title(name, fontweight="normal")
    ax.set_xticks(v); ax.set_xlabel("慢性病个数 $y$")
    ax.legend(fontsize=7, loc="upper right")
axes[0].set_ylabel("比例或概率")
fig.tight_layout()
sp.save(fig, OUT / "ch2-chronic-fit")

# 2. 出生体重：模型 (2.6) 与 (2.7) 的拟合直线
X = np.r_[age_b, age_g]; Y = np.r_[wt_b, wt_g]; g = np.r_[np.zeros(12), np.ones(12)]
D6 = np.c_[1 - g, g, X]
c6, *_ = np.linalg.lstsq(D6, Y, rcond=None)
D7 = np.c_[1 - g, g, (1 - g) * X, g * X]
c7, *_ = np.linalg.lstsq(D7, Y, rcond=None)
S0 = ((Y - D6 @ c6) ** 2).sum(); S1 = ((Y - D7 @ c7) ** 2).sum()
xx = np.linspace(34.5, 42.5, 50)
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
for ax, title, lines, S, Sname in [
        (axes[0], "（a）模型 (2.6)：斜率相同", [(c6[0], c6[2]), (c6[1], c6[2])], S0, r"\hat S_0"),
        (axes[1], "（b）模型 (2.7)：斜率不同", [(c7[0], c7[2]), (c7[1], c7[3])], S1, r"\hat S_1")]:
    ax.scatter(age_b, wt_b, s=22, facecolors="none", edgecolors=sp.BLUE, lw=1, label="男孩")
    ax.scatter(age_g, wt_g, s=18, color=sp.VERMILLION, label="女孩")
    ax.plot(xx, lines[0][0] + lines[0][1] * xx, color=sp.BLUE, lw=1.2)
    ax.plot(xx, lines[1][0] + lines[1][1] * xx, color=sp.VERMILLION, lw=1.2, ls="--")
    ax.set_title(title, fontweight="normal"); ax.set_xlabel("胎龄（周）")
    ax.text(0.03, 0.95, rf"${Sname}={S:.1f}$", transform=ax.transAxes, va="top", fontsize=7.5)
axes[0].set_ylabel("出生体重（克）")
axes[1].legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
sp.save(fig, OUT / "ch2-bw-fits")

# 3. F 检验：F(1,20) 分布与观测值
Fv = (S0 - S1) / 1 / (S1 / 20)
p = stats.f.sf(Fv, 1, 20)
x = np.linspace(0.02, 6, 600)
fig, ax = plt.subplots(figsize=(5.2, 2.5))
ax.plot(x, stats.f.pdf(x, 1, 20), color=sp.BLUE, label="$F(1,20)$ 的密度")
xs = x[x >= Fv]
ax.fill_between(xs, stats.f.pdf(xs, 1, 20), color=sp.SKY, alpha=0.6, lw=0)
ax.axvline(Fv, color=sp.INK2, lw=0.9)
ax.text(Fv + 0.08, 1.6, rf"观测值 $F={Fv:.2f}$", fontsize=7.5, color=sp.INK)
ax.text(1.1, 0.35, f"右侧面积 = P 值 = {p:.2f}", fontsize=7.5, color=sp.BLUE)
crit = stats.f.ppf(0.95, 1, 20)
ax.axvline(crit, color=sp.VERMILLION, lw=0.9, ls="--")
ax.text(crit + 0.08, 1.2, f"5% 临界值 {crit:.2f}", fontsize=7.5, color=sp.VERMILLION)
ax.set_ylim(0, 2.0); ax.set_xlim(0, 6)
ax.set_xlabel("$F$"); ax.set_ylabel("密度")
fig.tight_layout()
sp.save(fig, OUT / "ch2-f-test")
print("done", round(S0, 2), round(S1, 2), round(Fv, 3), round(p, 3))

# 4. 两组均值的三种参数化（2.4.3 节）：同样两个均值，参数含义不同
m1, m2 = town.mean(), country.mean()
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7), sharey=True)
def base(ax, title):
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(0, 1.75)
    ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(["第 1 组\n（城镇）", "第 2 组\n（乡村）"])
    ax.plot([0.5], [m1], "o", color=sp.BLUE, ms=6); ax.plot([1.5], [m2], "o", color=sp.VERMILLION, ms=6)
    ax.set_title(title, fontweight="normal", fontsize=8.5); ax.grid(axis="x", visible=False)
def arrow(ax, x, y0, y1, text, color, dx=0.08, ha="left"):
    ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="->", color=color, lw=1.1))
    ax.text(x + (dx if ha == "left" else -dx), (y0 + y1) / 2, text, color=color, va="center", ha=ha, fontsize=8)
ax = axes[0]; base(ax, "（a）各组一个参数")
arrow(ax, 0.3, 0, m1, r"$\beta_1$", sp.BLUE, ha="right"); arrow(ax, 1.7, 0, m2, r"$\beta_2$", sp.VERMILLION)
ax = axes[1]; base(ax, "（c）角点参数化")
ax.axhline(m1, color=sp.CONTEXT, lw=0.7, ls=":")
arrow(ax, 0.3, 0, m1, r"$\mu$", sp.BLUE, ha="right"); arrow(ax, 1.7, m1, m2, r"$\alpha$", sp.VERMILLION)
ax.text(1.5, m1 + 0.06, "参照组的均值", fontsize=7, color=sp.INK2, ha="center")
ax = axes[2]; base(ax, "（d）和为零约束")
mid = (m1 + m2) / 2
ax.axhline(mid, color=sp.CONTEXT, lw=0.7, ls=":")
arrow(ax, 1.0, 0, mid, r"$\mu$", sp.INK, ha="left")
arrow(ax, 0.3, mid, m1, r"$+\alpha$", sp.BLUE, ha="right"); arrow(ax, 1.7, mid, m2, r"$-\alpha$", sp.VERMILLION)
ax.text(2.55, mid + 0.04, "两组均值的中点", fontsize=7, color=sp.INK2, ha="right", va="bottom")
axes[0].set_ylabel("组均值（慢性病个数）")
fig.tight_layout()
sp.save(fig, OUT / "ch2-param")
print("done4", round(m1, 3), round(m2, 3), round(m1 - m2, 3), round((m1 - m2) / 2, 3))

# 5. 慢性病：(theta1, theta2) 平面上的对数似然等高线与 H0 直线（2.2.1 节）
from scipy.special import gammaln
const = -gammaln(np.concatenate([town, country]) + 1).sum()
S1_, K1 = town.sum(), len(town); S2_, K2 = country.sum(), len(country)
def l1(t1, t2): return S1_ * np.log(t1) - K1 * t1 + S2_ * np.log(t2) - K2 * t2 + const
t1h, t2h = S1_ / K1, S2_ / K2; l1h = l1(t1h, t2h); l0h = l1(th, th)
g = np.linspace(0.45, 2.2, 300); T1, T2 = np.meshgrid(g, g)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw=dict(width_ratios=[1, 1.15]))
lev = [-8, -4, -2, l0h - l1h, -0.5]
cs = a1.contour(T1, T2, l1(T1, T2) - l1h, levels=sorted(lev), colors=[sp.CONTEXT] * 5, linewidths=0.7)
a1.clabel(cs, fmt=lambda v: f"{v:.2f}" if abs(v - (l0h - l1h)) < 1e-9 else f"{v:g}", fontsize=6.5, inline_spacing=2)
a1.plot(g, g, color=sp.BLUE, lw=1.2, label=r"$\mathrm{H}_0$：$\theta_1=\theta_2$")
a1.plot(t1h, t2h, "o", color=sp.VERMILLION, ms=6, label=rf"无约束的最高点 $(\hat\theta_1,\hat\theta_2)$")
a1.plot(th, th, "s", color=sp.BLUE, ms=6, label=rf"直线上的最高点 $(\hat\theta,\hat\theta)$")
a1.set_xlabel(r"$\theta_1$（城镇）"); a1.set_ylabel(r"$\theta_2$（乡村）")
a1.set_aspect("equal"); a1.set_xlim(0.45, 2.2); a1.set_ylim(0.45, 2.2)
a1.set_title("（a）等高线：相对于最高点的对数似然", fontweight="normal", fontsize=8)
a1.legend(fontsize=6.5, loc="upper left")
tt = np.linspace(0.6, 2.0, 300)
a2.plot(tt, l1(tt, tt), color=sp.BLUE)
a2.text(1.66, -71.2, r"$l_0(\theta)=l_1(\theta,\theta)$", fontsize=7.5, color=sp.BLUE)
a2.axhline(l1h, color=sp.VERMILLION, ls="--", lw=0.9)
a2.text(2.0, l1h + 0.12, rf"整个平面的最高处 $\hat l_1={l1h:.4f}$", fontsize=7.5, color=sp.VERMILLION, ha="right")
a2.plot(th, l0h, "s", color=sp.BLUE, ms=6)
a2.annotate("", xy=(th, l1h), xytext=(th, l0h), arrowprops=dict(arrowstyle="<->", color=sp.INK2, lw=0.9))
a2.text(th + 0.04, (l0h + l1h) / 2, rf"差 {l1h - l0h:.4f}", fontsize=7.5, color=sp.INK2, va="center")
a2.text(th, l0h - 1.3, rf"直线上的最高处" + "\n" + rf"$\hat l_0={l0h:.4f}$", fontsize=7.5, color=sp.BLUE, ha="center", va="top")
a2.set_ylim(l1h - 5, l1h + 0.8)
a2.set_xlabel(r"$\theta$"); a2.set_ylabel("对数似然")
a2.set_title(r"（b）沿 $\mathrm{H}_0$ 直线的剖面", fontweight="normal", fontsize=8)
fig.tight_layout()
sp.save(fig, OUT / "ch2-chronic-contour")
print("done5", round(l1h, 4), round(l0h, 4), round(l1h - l0h, 4))

# 6. 残差图里的四种“毛病”（2.3.4 节；模拟数据）
rng = np.random.default_rng(7)
fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.4))
n = 60
# (a) 正态概率图：右偏
r = rng.gamma(2.0, 1.0, n); r = (r - r.mean()) / r.std()
q = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
ax = axes[0, 0]; ax.plot(q, np.sort(r), "o", ms=3, color=sp.BLUE); ax.plot([-2.5, 2.5], [-2.5, 2.5], ls=":", color=sp.INK2, lw=0.9)
ax.set_title("（a）正态概率图：点系统地偏离直线（右偏）", fontweight="normal", fontsize=8)
ax.set_xlabel("正态分位数"); ax.set_ylabel("标准化残差")
# (b) 残差对解释变量：弯曲
x = np.sort(rng.uniform(0, 10, n)); r = 0.12 * (x - 5) ** 2 - 1.0 + rng.normal(0, 0.45, n); r = r / r.std()
ax = axes[0, 1]; ax.plot(x, r, "o", ms=3, color=sp.BLUE); ax.axhline(0, ls=":", color=sp.INK2, lw=0.9)
ax.set_title("（b）对解释变量：呈弯曲，提示缺少某一项", fontweight="normal", fontsize=8)
ax.set_xlabel("解释变量 $x$"); ax.set_ylabel("标准化残差")
# (c) 残差对拟合值：喇叭口
f = np.sort(rng.uniform(1, 10, n)); r = rng.normal(0, 1, n) * (0.25 + 0.22 * f); r = r / r.std()
ax = axes[1, 0]; ax.plot(f, r, "o", ms=3, color=sp.BLUE); ax.axhline(0, ls=":", color=sp.INK2, lw=0.9)
ax.set_title("（c）对拟合值：越往右越分散，方差不恒定", fontweight="normal", fontsize=8)
ax.set_xlabel("拟合值 $\\hat y$"); ax.set_ylabel("标准化残差")
# (d) 序列图：相邻残差相关
e = np.zeros(n); z = rng.normal(0, 1, n)
for i in range(1, n): e[i] = 0.85 * e[i - 1] + z[i]
e = e / e.std()
ax = axes[1, 1]; ax.plot(np.arange(1, n + 1), e, "-o", ms=2.5, lw=0.7, color=sp.BLUE); ax.axhline(0, ls=":", color=sp.INK2, lw=0.9)
ax.set_title("（d）序列图：连续几个同号，相邻残差相关", fontweight="normal", fontsize=8)
ax.set_xlabel("测量顺序"); ax.set_ylabel("标准化残差")
fig.tight_layout()
sp.save(fig, OUT / "ch2-resid-gallery")
print("done6")
