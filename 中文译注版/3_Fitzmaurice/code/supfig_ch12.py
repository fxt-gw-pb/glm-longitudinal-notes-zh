"""第 1–2 章补充图。数据由 R 包 ala2e 导出到 code/ch12_data/（见 ch1_check.R 末尾的导出语句），
在 3_Fitzmaurice 目录下运行：python3 code/supfig_ch12.py"""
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
DAT = HERE / "code" / "ch12_data"
tlc = pd.read_csv(DAT / "tlc.csv")
WEEKS = [0, 1, 4, 6]
Y = ["y0", "y1", "y4", "y6"]

# ---- 1. TLC：100 名儿童各自的血铅轨迹（1.3.1 节，图 1.1 只画了两组均值） ----
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6), sharey=True)
for ax, (g, lab, col) in zip(axes, [("Placebo", "安慰剂组", sp.BLUE), ("Succimer", "succimer 组", sp.VERMILLION)]):
    d = tlc[tlc.trt == g][Y].to_numpy()
    for row in d:
        ax.plot(WEEKS, row, color=col, alpha=0.22, lw=0.7)
    ax.plot(WEEKS, d.mean(0), color=sp.INK, lw=2.0, marker="o", ms=3.5, label="组均值")
    ax.set_title(f"{lab}（{len(d)} 名儿童）")
    ax.set_xticks(WEEKS); ax.set_xlabel("时间（周）")
    ax.set_ylim(0, 66)
axes[0].set_ylabel("血铅水平（μg/dL）")
axes[0].legend(loc="upper right")
fig.tight_layout(); sp.save(fig, OUT / "ch1-tlc-spaghetti")

# ---- 2. 抗癫痫药试验：每周发作率在患者之间的分布（1.3.3 节，表 1.4 的标准差为什么这么大） ----
ep = pd.read_csv(DAT / "epilepsy.csv")
rate = pd.DataFrame({"基线": ep.y0 / 8, "第 2 周": ep.y1 / 2, "第 4 周": ep.y2 / 2,
                     "第 6 周": ep.y3 / 2, "第 8 周": ep.y4 / 2})
rng = np.random.default_rng(1)
fig, ax = plt.subplots(figsize=(5.6, 2.8))
for gi, (g, lab, col) in enumerate([(0, "安慰剂", sp.BLUE), (1, "progabide", sp.VERMILLION)]):
    sub = rate[ep.trt == g]
    for k, c in enumerate(rate.columns):
        x = k + (gi - 0.5) * 0.36
        v = sub[c].to_numpy()
        ax.scatter(x + rng.uniform(-0.1, 0.1, len(v)), np.sqrt(v), s=6, color=col, alpha=0.55,
                   lw=0, label=f"{lab}：每名患者" if k == 0 else None)
        ax.plot([x - 0.14, x + 0.14], [np.sqrt(v.mean())] * 2, color=sp.INK, lw=1.6,
                label="组均值" if (k == 0 and gi == 0) else None)
        ax.plot([x - 0.14, x + 0.14], [np.sqrt(np.median(v))] * 2, color=sp.INK, lw=0.9, ls=(0, (2, 1.5)),
                label="组中位数" if (k == 0 and gi == 0) else None)
ticks = [0, 1, 2, 5, 10, 20, 40]
ax.set_yticks(np.sqrt(ticks), [str(t) for t in ticks])
ax.set_xticks(range(5), rate.columns)
ax.set_ylabel("每周发作次数（平方根刻度）")
ax.legend(ncol=4, fontsize=7.2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.0)
fig.tight_layout(); sp.save(fig, OUT / "ch1-seizure-spread")
top = rate.assign(trt=ep.trt).sort_values("第 2 周", ascending=False).head(3)
print("发作率最高的患者：\n", top.round(2))
p = rate[ep.trt == 1]["第 2 周"]
print("progabide 第 2 周：均值 %.2f，SD %.2f；去掉最大者后均值 %.2f，SD %.2f" %
      (p.mean(), p.std(), p.drop(p.idxmax()).mean(), p.drop(p.idxmax()).std()))

# ---- 3. 相关随时间间隔变化（2.4 节，表 2.3 的安慰剂组相关） ----
R = np.array([[1.00, 0.83, 0.84, 0.76], [0.83, 1.00, 0.86, 0.76],
              [0.84, 0.86, 1.00, 0.87], [0.76, 0.76, 0.87, 1.00]])   # 原书表 2.3
fig, ax = plt.subplots(figsize=(4.4, 2.6))
lab_w = ["基线", "第 1 周", "第 4 周", "第 6 周"]
for i in range(4):
    for j in range(i + 1, 4):
        lag = WEEKS[j] - WEEKS[i]
        ax.scatter(lag, R[i, j], color=sp.BLUE, s=22, zorder=3)
        up = lag % 2 == 0                      # 相邻间隔的标签上下交错，避免重叠
        ax.annotate(f"{lab_w[i]}\n–{lab_w[j]}", (lag, R[i, j]), textcoords="offset points",
                    xytext=(0, 7 if up else -8), ha="center", va="bottom" if up else "top",
                    fontsize=7, color=sp.INK2, linespacing=1.0)
ax.axhline(0, color=sp.VERMILLION, lw=1.0, ls="--")
ax.text(0.45, 0.04, "若各次测量相互独立，相关应在 0 附近", color=sp.VERMILLION, fontsize=7.5)
ax.set_xlim(0.3, 6.7); ax.set_ylim(-0.05, 1.08)
ax.set_xlabel("两次测量相隔的时间（周）"); ax.set_ylabel("相关系数（安慰剂组）")
fig.tight_layout(); sp.save(fig, OUT / "ch2-corr-lag")

# ---- 4. 忽略相关的两个方向（2.5 节末，原书的 25.2、58.9、15.5、N=50；不印相关系数，避免替习题 2.1.5 作答） ----
from matplotlib.patches import Ellipse
s11, s22, s12b, N = 25.2, 58.9, 15.5, 50
mu = np.array([26.5, 13.5])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
for S, col, ls, lab in [(np.array([[s11, s12b], [s12b, s22]]), sp.BLUE, "-", r"考虑相关（$\sigma_{12}=15.5$）"),
                        (np.diag([s11, s22]), sp.VERMILLION, "--", r"假定独立（$\sigma_{12}=0$）")]:
    val, vec = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    k = np.sqrt(5.991)                                   # 二元正态 95% 等高线
    a1.add_patch(Ellipse(mu, 2 * k * np.sqrt(val[1]), 2 * k * np.sqrt(val[0]), angle=ang,
                         fill=False, ec=col, ls=ls, lw=1.5, label=lab))
for d, txt, col in [(np.array([-1, 1]) / np.sqrt(2), "差值方向", sp.GREEN), (np.array([1, 1]) / np.sqrt(2), "平均值方向", sp.PURPLE)]:
    a1.annotate("", mu + 21 * d, mu - 21 * d, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0))
    a1.text(*(mu + 22 * d + np.array([0.5, 0.5])), txt, color=col, fontsize=7.5, ha="left" if d[0] > 0 else "right")
a1.set_xlim(2, 66); a1.set_ylim(-14, 42); a1.set_aspect("equal")
a1.set_xlabel("基线血铅 $Y_{i1}$"); a1.set_ylabel("第 1 周血铅 $Y_{i2}$")
a1.legend(fontsize=6.6, loc="lower right", handlelength=1.6); a1.set_title("(a) 95% 等高椭圆", loc="left")
s = np.linspace(0, np.sqrt(s11 * s22), 200)
a2.plot(s, (s11 + s22 - 2 * s) / N, color=sp.GREEN, lw=1.6, label=r"变化 $\hat\delta=\hat\mu_2-\hat\mu_1$")
a2.plot(s, (s11 + s22 + 2 * s) / (4 * N), color=sp.PURPLE, lw=1.6, label=r"平均水平 $(\hat\mu_1+\hat\mu_2)/2$")
for f, col in [(lambda x: (s11 + s22 - 2 * x) / N, sp.GREEN), (lambda x: (s11 + s22 + 2 * x) / (4 * N), sp.PURPLE)]:
    for x, mk in [(0, "o"), (s12b, "s")]:
        a2.scatter(x, f(x), color=col, marker=mk, s=22, zorder=3, facecolor="white" if x == 0 else col)
        a2.annotate(f"{f(x):.2f}", (x, f(x)), textcoords="offset points", xytext=(5, 4), fontsize=7.5, color=col)
a2.axvline(s12b, color=sp.LIGHT, lw=0.8, ls=":")
a2.text(s12b + 0.6, 1.9, "原书数据", fontsize=7, color=sp.INK2)
a2.text(0.6, 1.9, "假定独立", fontsize=7, color=sp.INK2)
a2.set_xlabel(r"协方差 $\sigma_{12}$"); a2.set_ylabel("估计量的方差")
a2.set_xlim(-1, 40); a2.set_ylim(0, 2.02); a2.legend(fontsize=7, loc="center right")
a2.set_title("(b) 方差随协方差的变化", loc="left")
fig.tight_layout(); sp.save(fig, OUT / "ch2-var-delta")

# ---- 5. 三种变异来源各自给相关带来什么（2.5 节，示意参数） ----
lag = np.linspace(0, 6, 200)
vb, vw, ve, phi = 0.62, 0.26, 0.12, 0.45        # 个体间、个体内生物变异、测量误差（总方差 = 1）
corr = vb + vw * np.exp(-phi * lag)
fig, ax = plt.subplots(figsize=(4.8, 2.8))
ax.fill_between(lag, 0, vb, color=sp.BLUE, alpha=0.25, lw=0)
ax.fill_between(lag, vb, corr, color=sp.GREEN, alpha=0.30, lw=0)
ax.fill_between(lag, corr, 1, color=sp.LIGHT, alpha=0.5, lw=0)
ax.plot(lag, corr, color=sp.INK, lw=1.6)
ax.text(3.0, vb / 2, "个体间异质性：\n不随间隔变小的相关", ha="center", va="center", fontsize=7.8)
ax.text(0.5, vb + 0.06, "个体内生物学变异：\n间隔越长越弱", ha="left", va="bottom", fontsize=7.8)
ax.text(4.2, 0.93, "测量误差：每次各自独立，使相关始终小于 1", ha="center", va="center", fontsize=7.8)
ax.set_xlim(0, 6); ax.set_ylim(0, 1.02)
ax.set_xlabel("两次测量相隔的时间"); ax.set_ylabel("两次测量的相关系数")
fig.tight_layout(); sp.save(fig, OUT / "ch2-sources-corr")

# ---- 6. 横断面与纵向设计（1.2 节，示意数据：初潮前后体脂率） ----
rng = np.random.default_rng(7)
n, change, cohort = 25, 3.0, -2.0
base_a = rng.normal(20, 4, n)                         # 纵向队列 10 岁时的体脂率
long15 = base_a + change + rng.normal(0, 1.2, n)
cs10 = rng.normal(20, 4, n)                           # 横断面：10 岁组
cs15 = rng.normal(20 + cohort, 4, n) + change         # 横断面：另一批 15 岁女孩（队列差异 -2）
fig, (b1, b2) = plt.subplots(1, 2, figsize=(5.8, 2.7), sharey=True)
for x, v in [(0, cs10), (1, cs15)]:
    b1.scatter(x + rng.uniform(-0.08, 0.08, n), v, s=10, color=sp.BLUE if x == 0 else sp.ORANGE, alpha=0.8, lw=0)
    b1.plot([x - 0.2, x + 0.2], [v.mean()] * 2, color=sp.INK, lw=1.8)
b1.set_title(f"(a) 横断面：两批不同的女孩\n均值之差 {cs15.mean() - cs10.mean():+.1f}", loc="left")
for i in range(n):
    b2.plot([0, 1], [base_a[i], long15[i]], color=sp.CONTEXT, lw=0.6, alpha=0.8)
b2.scatter(np.zeros(n), base_a, s=10, color=sp.BLUE, lw=0, zorder=3)
b2.scatter(np.ones(n), long15, s=10, color=sp.ORANGE, lw=0, zorder=3)
d = long15 - base_a
b2.set_title(f"(b) 纵向：同一批女孩测两次\n差值之均值 {d.mean():+.1f}（SD {d.std(ddof=1):.1f}）", loc="left")
for b in (b1, b2):
    b.set_xticks([0, 1], ["10 岁", "15 岁"]); b.set_xlim(-0.5, 1.5)
b1.set_ylabel("体脂率（%）")
fig.tight_layout(); sp.save(fig, OUT / "ch1-cross-long")
print(f"横断面差 {cs15.mean() - cs10.mean():.2f}，纵向差 {d.mean():.2f}，差值 SD {d.std(ddof=1):.2f}，10 岁时个体间 SD {base_a.std(ddof=1):.2f}")

# ---- 7. “关于参数线性”与曲线形状无关（1.4 节，五个模型，参数值任取） ----
x = np.linspace(0.2, 6, 200)
models = [("$\\beta_1+\\beta_2X$", 1 + 0.6 * x, True), ("$\\beta_1+\\beta_2\\log(X)$", 1 + 1.2 * np.log(x), True),
          ("$\\beta_1+\\beta_2X+\\beta_3X^2$", 1 + 1.6 * x - 0.3 * x ** 2, True),
          ("$\\beta_1+e^{\\beta_2X}$", 1 + np.exp(0.35 * x), False),
          ("$\\beta_1/(1+\\beta_2e^{-\\beta_3X})$", 4 / (1 + 12 * np.exp(-1.5 * x)), False)]
fig, axs = plt.subplots(1, 5, figsize=(6.2, 1.8), sharey=False)
for ax, (lab, y, lin) in zip(axs, models):
    ax.plot(x, y, color=sp.BLUE if lin else sp.VERMILLION, lw=1.6)
    ax.set_title(lab, fontsize=8.5)
    ax.text(0.5, -0.2, "关于 $\\beta$ 线性" if lin else "关于 $\\beta$ 非线性", transform=ax.transAxes, ha="center",
            va="top", fontsize=8.5, color=sp.BLUE if lin else sp.VERMILLION)
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); sp.save(fig, OUT / "ch1-linear-gallery")

# ---- 8. 纵向设计的几种时间安排（2.3.1 节，示意） ----
fig, axs = plt.subplots(2, 3, figsize=(6.0, 3.9))
ids = np.arange(1, 6)
def draw(ax, times, title, miss=None, xl="时间"):
    for i, ts in zip(ids, times):
        ax.plot([min(ts), max(ts)], [i, i], color=sp.GRID, lw=0.8, zorder=1)
        for k, tt in enumerate(ts):
            m = miss is not None and (i, k) in miss
            ax.scatter(tt, i, s=16, marker="x" if m else "o", color=sp.VERMILLION if m else sp.BLUE, zorder=2, lw=1)
    ax.set_title(title, fontsize=8.5, loc="left"); ax.set_yticks(ids, [f"个体 {i}" for i in ids], fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlabel(xl, fontsize=8); ax.tick_params(labelsize=7.5); ax.grid(False)
draw(axs[0, 0], [list(range(0, 91, 15))] * 5, "(a) 平衡、等间隔\n（镇痛药：每 15 分钟）", xl="分钟")
draw(axs[0, 1], [[0, 1, 4, 6]] * 5, "(b) 平衡、不等间隔\n（TLC：第 0、1、4、6 周）", xl="周")
rng = np.random.default_rng(3)
draw(axs[0, 2], [[0] + [j + rng.uniform(-0.35, 0.35) for j in (1, 2, 3, 4)] for _ in ids], "(c) 不平衡：测量时间\n偏离预定（漏访后补测）", xl="年")
men = [11.2, 12.6, 11.8, 13.1, 12.2]
draw(axs[1, 0], [[a - m for a in range(10, 17)] for m in men], "(d) 同一套年度测量，\n改以初潮为时间原点", xl="距初潮的年数")
axs[1, 0].set_xticks([-2, 0, 2, 4])
draw(axs[1, 1], [[0, 1, 2], [0, 1, 2], [1, 2, 3], [1, 2, 3], [2, 3, 4]], "(e) 轮换面板：按设计\n轮流进入、退出样本", xl="时点")
draw(axs[1, 2], [[0, 1, 2, 3, 4]] * 5, "(f) 不完整：漏访与脱落\n（× 为计划却缺失的测量）", miss={(2, 2), (4, 3), (4, 4), (5, 2), (5, 3), (5, 4)}, xl="时点")
fig.tight_layout(); sp.save(fig, OUT / "ch2-designs")
print("done")
