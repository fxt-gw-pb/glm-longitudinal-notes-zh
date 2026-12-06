"""第 6 章补充图。运行：python3 code/supfig_ch6.py [图名 ...]（在任意目录均可；不给图名则全画）
数据：表 6.9、6.12、6.15 照抄原书；碳水化合物与 PLOS Medicine 数据由 R 程序包 dobson 导出到 code/data/。"""
import sys
from pathlib import Path
import numpy as np
from scipy import stats
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, Rectangle

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
WANT = set(sys.argv[1:])


def want(name):
    return not WANT or name in WANT


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, float(((y - X @ b) ** 2).sum())


# ---------------------------------------------------------------------------
# 1. 离群点、高杠杆点与强影响点（6.2.7 节）：模拟数据，一元线性回归
# ---------------------------------------------------------------------------
if want("influence"):
    rng = np.random.default_rng(11)
    x0 = np.array([1, 1.8, 2.5, 3.2, 4, 4.6, 5.3, 6, 6.8, 7.5])
    y0 = 2 + 0.6 * x0 + rng.normal(0, 0.45, x0.size)
    X0 = np.column_stack([np.ones_like(x0), x0])
    b0, _ = ols(X0, y0)
    extra = [(4.3, 7.6, "（a）离群点：残差大，杠杆小"),
             (15.0, b0[0] + b0[1] * 15.0, "（b）高杠杆点：远离其他 x，但落在直线上"),
             (15.0, 6.2, "（c）强影响点：杠杆大，残差也大")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), sharey=True)
    xx = np.array([0, 16.5])
    for ax, (xe, ye, title) in zip(axes, extra):
        x = np.append(x0, xe); y = np.append(y0, ye)
        X = np.column_stack([np.ones_like(x), x])
        b, rss = ols(X, y)
        N, p = X.shape
        H = X @ np.linalg.inv(X.T @ X) @ X.T
        h = H[-1, -1]
        s = np.sqrt(rss / (N - p))
        r = (y[-1] - X[-1] @ b) / (s * np.sqrt(1 - h))
        D = r ** 2 * h / (p * (1 - h))
        ax.plot(xx, b0[0] + b0[1] * xx, color=sp.CONTEXT, lw=1.1, ls="--", label="不含该点的拟合线")
        ax.plot(xx, b[0] + b[1] * xx, color=sp.BLUE, lw=1.4, label="含该点的拟合线")
        ax.plot(x0, y0, "o", color=sp.INK2, ms=3.2)
        ax.plot(xe, ye, "o", color=sp.VERMILLION, ms=5.5, zorder=5)
        r = round(r, 2) + 0.0
        ax.text(0.03, 0.97, f"$h_{{ii}}={h:.2f}$（$2p/N={2 * p / N:.2f}$）\n$r_i={r:.2f}$\nCook 距离 $D_i={D:.2f}$",
                transform=ax.transAxes, va="top", fontsize=7.6, linespacing=1.35)
        ax.set_title(title, fontsize=8, loc="left", fontweight="normal")
        ax.set_xlabel("$x$")
        ax.set_xlim(0, 16.5); ax.set_ylim(0, 13.5)
    axes[0].set_ylabel("$y$")
    axes[2].legend(loc="lower right", fontsize=7.2, handlelength=1.8)
    fig.tight_layout(w_pad=0.6)
    sp.save(fig, OUT / "ch6-influence")
    print("influence done")

# ---------------------------------------------------------------------------
# 2. k 折交叉验证示意（6.3.3 节）：N = 20（碳水化合物数据），k = 5
# ---------------------------------------------------------------------------
if want("cv"):
    rng = np.random.default_rng(3)
    order = rng.permutation(20)
    folds = np.array_split(order, 5)
    fig, ax = plt.subplots(figsize=(6.6, 2.25))
    ax.set_axis_off()
    w = 0.26
    for k, f in enumerate(folds):
        yk = 4 - k
        for i in range(20):
            test = i in f
            ax.add_patch(Rectangle((i * w, yk * 0.36), w * 0.9, 0.29, color=sp.VERMILLION if test else sp.SKY,
                                   alpha=0.9 if test else 0.55, lw=0))
            ax.text(i * w + w * 0.45, yk * 0.36 + 0.145, str(i + 1), ha="center", va="center", fontsize=5.6,
                    color="white" if test else sp.INK)
        ax.text(-0.12, yk * 0.36 + 0.145, f"第 {k + 1} 折", ha="right", va="center", fontsize=7.6)
        ax.text(20 * w + 0.12, yk * 0.36 + 0.145, "→ 用浅色 16 个拟合，预测深色 4 个",
                ha="left", va="center", fontsize=7.2, color=sp.INK2)
    ax.add_patch(Rectangle((0, -0.42), w * 0.9, 0.22, color=sp.SKY, alpha=0.55, lw=0))
    ax.text(w * 1.1, -0.31, "训练样本", va="center", fontsize=7.4)
    ax.add_patch(Rectangle((w * 5, -0.42), w * 0.9, 0.22, color=sp.VERMILLION, alpha=0.9, lw=0))
    ax.text(w * 6.1, -0.31, "测试样本", va="center", fontsize=7.4)
    ax.text(w * 11, -0.31, "5 折合起来，每个观测恰好被预测一次：20 个预测误差 $\\hat e^*_i$ 合成 1 个 RMSE。\n"
            "随机重新分折 10 次（$R=10$），得 10 个 RMSE，就是图 6.2 中的一个箱子。",
            va="center", fontsize=7.4, linespacing=1.4)
    ax.set_xlim(-1.3, 20 * w + 3.2); ax.set_ylim(-0.6, 1.75)
    sp.save(fig, OUT / "ch6-cv")
    print("cv done")

# ---------------------------------------------------------------------------
# 3. lasso 的几何（6.3.3 节）：示意图，数值为虚构（两个解释变量已标准化、彼此相关 0.5）
# ---------------------------------------------------------------------------
if want("lasso"):
    A = np.array([[1.0, 0.5], [0.5, 1.0]])      # X^T X / N
    bols = np.array([0.8, 2.4])

    def crit(b1, b2):                             # 残差平方和比最小值多出的部分（相差一个常数倍）
        d = np.stack([b1 - bols[0], b2 - bols[1]], -1)
        return np.einsum("...i,ij,...j->...", d, A, d)

    def touch(t):                                 # 菱形 |b1|+|b2| = t 上 crit 最小的点
        th = np.linspace(0, 2 * np.pi, 40001)
        u = np.column_stack([np.cos(th), np.sin(th)])
        u = u / np.abs(u).sum(1, keepdims=True) * t
        v = crit(u[:, 0], u[:, 1])
        return u[np.argmin(v)], float(v.min())

    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    g1 = np.linspace(-3.0, 4.3, 500); g2 = np.linspace(-0.6, 3.2, 400)
    G1, G2 = np.meshgrid(g1, g2)
    R = crit(G1, G2)
    pts = {}
    for t, col in [(2.7, sp.GREEN), (1.4, sp.VERMILLION)]:
        bt, vt = touch(t)
        pts[t] = (bt, vt, col)
        ax.add_patch(Polygon([[t, 0], [0, t], [-t, 0], [0, -t]], closed=True, fc=col, alpha=0.13, ec=col, lw=1.1))
        print(f"lasso: t={t} touch at {bt.round(3)}")
    for t, (bt, vt, col) in pts.items():
        ax.contour(G1, G2, R, levels=[vt], colors=col, linewidths=0.9)
        ax.plot(*bt, "o", color=col, ms=5, zorder=6)
    ax.plot(*bols, "o", color=sp.BLUE, ms=5, zorder=6)
    ax.annotate("最小二乘估计\n（$\\lambda=0$）", bols, xytext=(2.85, 2.75), fontsize=7.4, va="center",
                color=sp.BLUE, arrowprops=dict(arrowstyle="->", color=sp.BLUE, lw=0.7))
    ax.text(2.85, 0.25, "同一椭圆上的点\n残差平方和相等\n菱形：$|\\beta_1|+|\\beta_2|\\leq t$", fontsize=7.4,
            va="center", linespacing=1.4)
    b_l, _, _ = pts[2.7]; b_s, _, _ = pts[1.4]
    ax.annotate("$t$ 较大：切点在边上，\n两个系数都不为 0", b_l, xytext=(2.85, 1.55), fontsize=7.3, va="center",
                color=sp.GREEN, arrowprops=dict(arrowstyle="->", color=sp.GREEN, lw=0.7))
    ax.annotate("$t$ 较小：切点在尖角上，\n$\\beta_1$ 正好是 0", b_s, xytext=(-2.9, 1.15), fontsize=7.3, va="center",
                color=sp.VERMILLION, arrowprops=dict(arrowstyle="->", color=sp.VERMILLION, lw=0.7))
    ax.axhline(0, color=sp.INK2, lw=0.6); ax.axvline(0, color=sp.INK2, lw=0.6)
    ax.set_xlim(g1[0], g1[-1]); ax.set_ylim(g2[0], g2[-1]); ax.set_aspect("equal")
    ax.set_xlabel("$\\beta_1$"); ax.set_ylabel("$\\beta_2$")
    sp.save(fig, OUT / "ch6-lasso")
    print("lasso done")

# ---------------------------------------------------------------------------
# 4. 共线性（6.3.4 节）：两个解释变量相关系数 r 增大时，系数估计的联合置信域与 VIF
# ---------------------------------------------------------------------------
if want("vif"):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw=dict(width_ratios=[1, 1.15]))
    c2 = stats.chi2.ppf(0.95, 2)
    scale = 0.06  # sigma^2 / N 的示意取值
    for r, col in [(0.0, sp.GREEN), (0.7, sp.BLUE), (0.95, sp.VERMILLION)]:
        S = scale * np.linalg.inv(np.array([[1, r], [r, 1]]))
        w, V = np.linalg.eigh(S)
        ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
        a1.add_patch(Ellipse((1, 1), 2 * np.sqrt(c2 * w[1]), 2 * np.sqrt(c2 * w[0]), angle=ang, fc=col, alpha=0.12,
                             ec=col, lw=1.2))
        half = 1.96 * np.sqrt(S[0, 0])
        a1.plot([1 - half, 1 + half], [-1.25 + 0.13 * [0, .7, .95].index(r)] * 2, color=col, lw=2.2,
                solid_capstyle="butt")
        a2.plot(r, 1 / (1 - r ** 2), "o", color=col, ms=5, zorder=5)
        a2.annotate(f"$r={r:g}$，VIF$={1 / (1 - r ** 2):.2f}$", (r, 1 / (1 - r ** 2)),
                    xytext={0.0: (0.03, 1.5), 0.7: (0.28, 2.9), 0.95: (0.4, 10.0)}[r],
                    fontsize=7.4, color=col)
    a1.plot(1, 1, "+", color=sp.INK, ms=7)
    a1.text(0.03, 0.97, "椭圆：$(\\beta_1,\\beta_2)$ 的联合 95% 置信域\n底部线段：$\\beta_1$ 单独的 95% 置信区间",
            transform=a1.transAxes, va="top", fontsize=7.3, linespacing=1.4)
    a1.set_xlim(-1.4, 3.4); a1.set_ylim(-1.4, 3.4); a1.set_aspect("equal")
    a1.set_xlabel("$b_1$"); a1.set_ylabel("$b_2$")
    a1.set_title("（a）相关越强，椭圆越扁，区间越宽", fontsize=8, loc="left", fontweight="normal")
    rr = np.linspace(0, 0.97, 300)
    a2.plot(rr, 1 / (1 - rr ** 2), color=sp.INK, lw=1.3)
    a2.axhline(5, color=sp.ORANGE, lw=1, ls="--")
    a2.text(0.02, 5.3, "VIF = 5（Montgomery 等建议开始警惕的界线，$r\\approx0.89$）", fontsize=7.2, color=sp.ORANGE)
    a2.set_xlim(0, 1); a2.set_ylim(0, 16)
    a2.set_xlabel("两个解释变量之间的相关系数 $r$")
    a2.set_ylabel("VIF $=1/(1-r^2)$")
    a2.set_title("（b）方差膨胀因子：$\\mathrm{var}(b_1)$ 放大的倍数", fontsize=8, loc="left", fontweight="normal")
    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "ch6-vif")
    print("vif done")

# ---------------------------------------------------------------------------
# 5. 单因素方差分析的平方和分解（6.4.1 节，表 6.9、表 6.11）
# ---------------------------------------------------------------------------
if want("plant"):
    plant = {"对照": [4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14],
             "处理 A": [4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03, 4.89, 4.32, 4.69],
             "处理 B": [6.31, 5.12, 5.54, 5.50, 5.37, 5.29, 4.92, 6.15, 5.80, 5.26]}
    allv = np.concatenate(list(plant.values()))
    gm = allv.mean()
    ssb = sum(len(v) * (np.mean(v) - gm) ** 2 for v in plant.values())
    ssw = sum(((np.array(v) - np.mean(v)) ** 2).sum() for v in plant.values())
    print(f"plant: grand mean {gm:.4f}  SSB {ssb:.4f}  SSW {ssw:.4f}  total {ssb + ssw:.4f}")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw=dict(width_ratios=[2.4, 1]))
    for j, (g, v) in enumerate(plant.items()):
        v = np.array(v); m = v.mean()
        xs = j + np.linspace(-0.3, 0.3, v.size)
        for xi, yi in zip(xs, v):
            a1.plot([xi, xi], [m, yi], color=sp.BLUE, lw=0.8, alpha=0.8)
        a1.plot(xs, v, "o", color=sp.INK2, ms=3)
        a1.plot([j - 0.36, j + 0.36], [m, m], color=sp.INK, lw=1.6)
        a1.plot([j + 0.42, j + 0.42], [gm, m], color=sp.ORANGE, lw=3.2, solid_capstyle="butt")
    a1.axhline(gm, color=sp.ORANGE, lw=0.9, ls="--")
    a1.text(2.5, gm + 0.03, f"总均值\n{gm:.3f}", color=sp.ORANGE, fontsize=7.4, va="bottom", ha="left")
    a1.set_xticks(range(3))
    a1.set_xticklabels([f"{g}\n$\\bar y_{j + 1}={np.mean(v):.3f}$" for j, (g, v) in enumerate(plant.items())])
    a1.set_xlim(-0.55, 2.95)
    a1.set_ylabel("干重 $y$")
    a1.set_title("（a）黑色横线：组均值　蓝色细线：组内离差　橙色粗线：组间离差", fontsize=8, loc="left", fontweight="normal")
    a2.bar([0], [ssw], color=sp.BLUE, alpha=0.75, width=0.55)
    a2.bar([0], [ssb], bottom=[ssw], color=sp.ORANGE, alpha=0.85, width=0.55)
    a2.text(0, ssw / 2, f"组内（残差）\n{ssw:.4f}\n自由度 27", ha="center", va="center", fontsize=7.4, color="white")
    a2.text(0, ssw + ssb / 2, f"组间 {ssb:.4f}\n自由度 2", ha="center", va="center", fontsize=7.4)
    a2.text(0.33, ssw + ssb, f"$\\sum(y-\\bar y)^2$\n$={ssb + ssw:.4f}$", fontsize=7.4, va="top")
    a2.set_xlim(-0.45, 0.95); a2.set_xticks([])
    a2.set_ylabel("平方和")
    a2.set_title("（b）两部分相加", fontsize=8, loc="left", fontweight="normal")
    fig.tight_layout(w_pad=1.0)
    sp.save(fig, OUT / "ch6-plant-ss")
    print("plant done")

# ---------------------------------------------------------------------------
# 6. 交互作用图（6.4.2 节，表 6.12）：饱和模型的格子均值 与 可加模型的拟合值
# ---------------------------------------------------------------------------
if want("interaction"):
    obs = {("A1", "B1"): [6.8, 6.6], ("A1", "B2"): [5.3, 6.1], ("A2", "B1"): [7.5, 7.4],
           ("A2", "B2"): [7.2, 6.5], ("A3", "B1"): [7.8, 9.1], ("A3", "B2"): [8.8, 9.1]}
    add = {"B1": [6.383, 7.333, 8.883], "B2": [6.017, 6.967, 8.516]}   # mu + alpha_j + beta_k（式 (6.10) 的估计）
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for k, (B, col, dx) in enumerate([("B1", sp.BLUE, -0.06), ("B2", sp.VERMILLION, 0.06)]):
        means = [np.mean(obs[(A, B)]) for A in ["A1", "A2", "A3"]]
        for j, A in enumerate(["A1", "A2", "A3"]):
            ax.plot([j + dx] * 2, obs[(A, B)], "o", color=col, ms=3, alpha=0.55, mfc="none")
        ax.plot(np.arange(3) + dx, means, "-o", color=col, ms=4.5, lw=1.4, label=f"{B}：饱和模型 (6.9)（格子均值）")
        ax.plot(np.arange(3) + dx, add[B], "--", color=col, lw=1.1, alpha=0.9, label=f"{B}：加性模型 (6.10)")
    ax.text(2.16, 8.95, "8.95（饱和模型）", fontsize=7.4, color=sp.VERMILLION, va="center")
    ax.text(2.16, 8.50, "8.516（加性模型）", fontsize=7.4, color=sp.VERMILLION, va="center")
    ax.set_xticks(range(3)); ax.set_xticklabels(["A1", "A2", "A3"]); ax.set_xlim(-0.3, 3.0)
    ax.set_xlabel("因素 A 的水平"); ax.set_ylabel("响应 $y$")
    ax.legend(fontsize=7, loc="lower right", handlelength=2.2)
    ax.set_ylim(4.0, 9.6)
    sp.save(fig, OUT / "ch6-interaction")
    print("interaction done")

# ---------------------------------------------------------------------------
# 7. 协方差分析（6.5 节，表 6.15）：三条平行线 vs 一条共同直线
# ---------------------------------------------------------------------------
if want("ancova"):
    ach = {"A": ([6, 4, 5, 3, 4, 3, 6], [3, 1, 3, 1, 2, 1, 4]),
           "B": ([8, 9, 7, 9, 8, 5, 7], [4, 5, 5, 4, 3, 1, 2]),
           "C": ([6, 7, 7, 7, 8, 5, 7], [3, 2, 2, 3, 4, 1, 4])}
    y = np.concatenate([v[0] for v in ach.values()]).astype(float)
    x = np.concatenate([v[1] for v in ach.values()]).astype(float)
    G = np.repeat(np.eye(3), 7, axis=0)
    b1, rss1 = ols(np.column_stack([G, x]), y)
    b0, rss0 = ols(np.column_stack([np.ones_like(x), x]), y)
    xbar = x.mean()
    print("ancova:", b1.round(3), round(rss1, 3), b0.round(3), round(rss0, 3), "xbar", round(xbar, 3))
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    xx = np.array([0.6, 5.4])
    ax.plot(xx, b0[0] + b0[1] * xx, color=sp.CONTEXT, lw=1.1, ls="--",
            label=f"式 (6.14)：一条共同直线，斜率 {b0[1]:.3f}")
    marks = {"A": ("o", sp.BLUE), "B": ("+", sp.VERMILLION), "C": ("D", sp.GREEN)}
    for j, (g, (yy, xg)) in enumerate(ach.items()):
        m, col = marks[g]
        jit = (np.arange(7) % 3 - 1) * 0.05
        ax.plot(np.array(xg) + jit, yy, m, color=col, ms=4 if m != "+" else 6, mfc="none" if m == "o" else col,
                mew=1.0, alpha=0.55)
        ax.plot(xx, b1[j] + b1[3] * xx, color=col, lw=1.3,
                label=f"方法 {g}：$\\hat\\mu_{j + 1}+\\hat\\gamma x$" + ("（三条线斜率都是 0.743）" if j == 2 else ""))
        mx, my = np.mean(xg), np.mean(yy)
        adj = b1[j] + b1[3] * xbar
        ax.plot(mx, my, "o", ms=7, mfc="white", mec=col, mew=1.4, zorder=6)
        ax.annotate("", (xbar, adj), (mx, my), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2,
                    shrinkA=3.5, shrinkB=2.5), zorder=7)
        ax.plot(xbar, adj, "o", color=col, ms=6, zorder=8)
        ax.text(5.45, {"A": 6.85, "B": 9.55, "C": 8.45}[g], f"{g}：原始均值 {my:.2f}\n　调整均值 {adj:.2f}",
                fontsize=7.1, color=col, va="center")
    ax.axvline(xbar, color=sp.INK2, lw=0.7, ls=":")
    ax.text(xbar + 0.05, 10.05, f"$\\bar x={xbar:.2f}$（全部 21 人的平均）", fontsize=7.3, color=sp.INK2, va="top")
    ax.set_xlim(0.5, 7.5); ax.set_ylim(2.2, 10.3)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("初始能力倾向得分 $x$"); ax.set_ylabel("成绩得分 $y$")
    ax.legend(fontsize=6.8, loc="lower right", handlelength=1.8)
    sp.save(fig, OUT / "ch6-ancova")
    print("ancova done")

# ---------------------------------------------------------------------------
# 8. PLOS Medicine：直线、二次曲线与分数多项式（p = -0.5）放在一起比；右图为表 6.21（6.7.1、6.8 节）
# ---------------------------------------------------------------------------
if want("plos"):
    import csv
    rows = list(csv.DictReader(open(DATA / "PLOS.csv")))
    y = np.array([float(r["nchar"]) for r in rows]); a = np.array([float(r["authors"]) for r in rows])
    one = np.ones_like(a)
    bl, rl = ols(np.column_stack([one, a]), y)
    bq, rq = ols(np.column_stack([one, a, a ** 2]), y)
    bf, rf = ols(np.column_stack([one, (a / 30) ** -0.5]), y)
    print("plos:", bl.round(3), round(rl), bq.round(4), round(rq), bf.round(3), round(rf))
    xs = np.arange(1, 31)
    mean = np.array([y[a == k].mean() for k in xs]); cnt = np.array([(a == k).sum() for k in xs])
    fig, (ax, a2) = plt.subplots(1, 2, figsize=(6.8, 3.0), gridspec_kw=dict(width_ratios=[1.55, 1]))
    ax.scatter(xs, mean, s=4 + cnt * 0.9, color=sp.CONTEXT, alpha=0.7, lw=0, label="各作者数的平均标题长度（点越大文章越多）")
    g = np.linspace(1, 30, 300)
    ax.plot(g, bl[0] + bl[1] * g, color=sp.INK2, lw=1.2, ls=":", label="直线 (6.15)，2 个参数")
    ax.plot(g, bq[0] + bq[1] * g + bq[2] * g ** 2, color=sp.BLUE, lw=1.4, label="二次曲线 (6.16)，3 个参数")
    ax.plot(g, bf[0] + bf[1] * (g / 30) ** -0.5, color=sp.VERMILLION, lw=1.4, label="分数多项式 $p=-0.5$，2 个参数")
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("作者数"); ax.set_ylabel("标题长度（字符数）")
    ax.set_ylim(60, 185)
    ax.legend(fontsize=6.8, loc="upper left", handlelength=1.8)
    ax.set_title("（a）三条拟合曲线", fontsize=8, loc="left", fontweight="normal")
    ps = [-2, -1, -0.5, 0, 0.5, 1, 2, 3]
    book = [924091, 868424, 846761, 852395, 890891, 943484, 1024999, 1065298]   # 表 6.21
    a2.plot(range(8), np.array(book) / 1000, "-o", color=sp.VERMILLION, ms=4, lw=1.1)
    a2.plot(2, book[2] / 1000, "o", ms=9, mfc="none", mec=sp.VERMILLION, mew=1.2)
    a2.axhline(rq / 1000, color=sp.BLUE, lw=1, ls="--")
    a2.text(7.2, rq / 1000 - 6, "二次曲线：880.95", color=sp.BLUE, fontsize=7.2, ha="right", va="top")
    a2.text(2.0, book[2] / 1000 - 9, "最小：$p=-0.5$", color=sp.VERMILLION, fontsize=7.3, va="top", ha="center")
    a2.set_ylim(815, 1085)
    a2.set_xticks(range(8)); a2.set_xticklabels([f"{p:g}" for p in ps])
    a2.set_xlabel("幂次 $p$"); a2.set_ylabel("残差平方和（千）")
    a2.set_title("（b）表 6.21：各个幂次的残差平方和", fontsize=8, loc="left", fontweight="normal")
    fig.tight_layout(w_pad=1.2)
    sp.save(fig, OUT / "ch6-plos-fits")
    print("plos done")

# ---------------------------------------------------------------------------
# 9. 6.4.1 节第二种写法：X^T X 奇异，解里有任意常数 lambda；参数随 lambda 变，组均值的拟合值不变
# ---------------------------------------------------------------------------
if want("lambda"):
    ybar = np.array([5.032, 4.661, 5.526]); gm = ybar.mean()
    cols = [sp.BLUE, sp.VERMILLION, sp.GREEN]
    names = ["对照", "处理 A", "处理 B"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1]))
    lam = np.linspace(-0.3, 6.0, 2)
    for ax, lo, hi in [(a1, -0.3, 6.0), (a2, 4.93, 5.17)]:
        L = np.linspace(lo, hi, 2)
        ax.plot(L, L, color=sp.INK, lw=1.4, label="$\\hat\\mu=\\lambda$")
        for j in range(3):
            ax.plot(L, ybar[j] - L, color=cols[j], lw=1.3, label=f"$\\hat\\alpha_{j + 1}=\\bar y_{j + 1}-\\lambda$（{names[j]}）")
        ax.set_xlim(lo, hi)
        ax.axhline(0, color=sp.INK2, lw=0.6)
        ax.set_xlabel("任意常数 $\\lambda$")
    a1.axvline(0, color=sp.INK2, lw=0.8, ls=":")
    a1.text(0.08, 5.9, "$\\lambda=0$", fontsize=7.2, va="top")
    a1.add_patch(Rectangle((4.93, -0.75), 0.24, 6.2, fc="none", ec=sp.INK2, lw=0.8, ls="--"))
    a1.text(4.85, 5.75, "右图放大", fontsize=7.2, ha="right", color=sp.INK2)
    a1.set_ylim(-1.2, 6.1); a1.set_ylabel("参数的估计值")
    a1.set_title("（a）每个 $\\lambda$ 都是正规方程的一个解", fontsize=8, loc="left", fontweight="normal")
    a2.set_ylim(-0.6, 0.65)
    for v in [ybar[0], gm]:
        a2.axvline(v, color=sp.INK2, lw=0.8, ls=":")
    a2.text(ybar[0] - 0.003, 0.22, f"角点约束\n$\\lambda=\\bar y_1={ybar[0]:.3f}$\n（$\\hat\\alpha_1=0$）", fontsize=6.9,
            ha="right", va="center", bbox=dict(fc="white", ec="none", pad=0.6), linespacing=1.3)
    a2.text(gm + 0.005, 0.22, f"和为零约束\n$\\lambda=Y_{{\\cdot\\cdot}}/N={gm:.3f}$\n（$\\sum\\hat\\alpha_j=0$）",
            fontsize=6.9, ha="left", va="center", bbox=dict(fc="white", ec="none", pad=0.6), linespacing=1.3)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, handlelength=1.6, bbox_to_anchor=(0.5, -0.01))
    for j in range(3):
        a2.plot([ybar[0], gm], [ybar[j] - ybar[0], ybar[j] - gm], "o", color=cols[j], ms=3.5)
    a2.set_title("（b）两种约束只是取了不同的 $\\lambda$", fontsize=8, loc="left", fontweight="normal")
    a2.set_ylabel("$\\hat\\alpha_j$")
    fig.tight_layout(w_pad=1.0, rect=(0, 0.07, 1, 1))
    sp.save(fig, OUT / "ch6-lambda")
    print("lambda done")

# ---------------------------------------------------------------------------
# 10. 表 6.4 与表 6.18：原单位与中心化、标准化后的系数（95% 置信区间用 t(16) 的 0.975 分位数）
# ---------------------------------------------------------------------------
if want("stdcoef"):
    raw = {"年龄": (-0.114, 0.109), "体重": (-0.228, 0.083), "蛋白质": (1.958, 0.635)}       # 表 6.4
    std = {"年龄": (-1.452, 1.397), "体重": (-3.793, 1.385), "蛋白质": (4.350, 1.411)}       # 表 6.18
    q = stats.t.ppf(0.975, 16)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.0), sharey=True)
    names = list(raw)
    for ax, tab, title in [(axes[0], raw, "（a）表 6.4：原来的单位（每增加 1 岁、1 个百分点）"),
                           (axes[1], std, "（b）表 6.18：中心化、标准化后（每增加 1 个标准差）")]:
        for k, nm in enumerate(names):
            b, se = tab[nm]
            yk = 2 - k
            ax.plot([b - q * se, b + q * se], [yk, yk], color=sp.BLUE, lw=1.6)
            ax.plot(b, yk, "o", color=sp.BLUE, ms=5)
            ax.text(b, yk + 0.22, f"${b:.3f}$", ha="center", fontsize=7.2, zorder=5,
                    bbox=dict(fc="white", ec="none", pad=0.6))
        ax.axvline(0, color=sp.INK2, lw=0.8, ls="--")
        ax.set_title(title, fontsize=7.8, loc="left", fontweight="normal")
        ax.set_xlabel("系数估计值与 95% 置信区间")
    axes[0].set_yticks([2, 1, 0]); axes[0].set_yticklabels(names)
    axes[0].set_ylim(-0.5, 2.6)
    for k, nm in enumerate(names):
        t = std[nm][0] / std[nm][1]
        axes[1].text(1.02, 2 - k, f"$t={t:.2f}$", transform=axes[1].get_yaxis_transform(), fontsize=7.2,
                     va="center", color=sp.INK2)
    fig.tight_layout(w_pad=1.0)
    sp.save(fig, OUT / "ch6-stdcoef")
    print("stdcoef done")
