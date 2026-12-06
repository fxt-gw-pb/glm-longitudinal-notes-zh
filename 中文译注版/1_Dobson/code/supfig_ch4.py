"""第 4 章补充图。运行：python3 code/supfig_ch4.py（在任意目录均可）"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"

# 表 4.1 压力容器寿命（N = 49），Weibull，lambda = 2
y = np.array([1051, 1337, 1389, 1921, 1942, 2322, 3629, 4006, 4012, 4063, 4921, 5445, 5620, 5817,
              5905, 5956, 6068, 6121, 6473, 7501, 7886, 8108, 8546, 8666, 8831, 9106, 9711, 9806,
              10205, 10396, 10861, 11026, 11214, 11362, 11604, 11608, 11745, 11762, 11895, 12044,
              13520, 13670, 14110, 14496, 15395, 16179, 17092, 17568, 17568], float)
N, lam = len(y), 2.0
S2 = (y ** 2).sum()
U = lambda t: -2 * N / t + 2 * S2 / t ** 3            # 式 (4.8)
Up = lambda t: 2 * N / t ** 2 - 6 * S2 / t ** 4       # 式 (4.9)
I = lambda t: lam ** 2 * N / t ** 2                   # 式 (4.10)

# 1. Newton–Raphson 与得分法：在真实的 U(theta) 上走几步（4.2 节）
t = np.linspace(8500, 10400, 400)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9))
for ax, title, slope, col, lab in [
        (a1, "（a）Newton–Raphson：沿切线走到横轴", Up, sp.BLUE, r"切线，斜率 $U'$"),
        (a2, "（b）得分法：斜率换成 $\\mathrm{E}(U')=-\\mathfrak{I}$", lambda s: -I(s), sp.VERMILLION, r"斜率 $-\mathfrak{I}$ 的直线")]:
    ax.plot(t, U(t) * 1e6, color=sp.INK, lw=1.3)
    ax.axhline(0, color=sp.INK2, lw=0.7)
    th = y.mean(); pts = [th]
    for m in range(3):
        u, s = U(th), slope(th); nxt = th - u / s
        xs = np.array([th, nxt]); ax.plot(xs, (u + s * (xs - th)) * 1e6, color=col, lw=1.0, ls="--", label=lab if m == 0 else None)
        ax.plot([nxt, nxt], [0, U(nxt) * 1e6], color=col, lw=0.6, ls=":")
        ax.plot(th, u * 1e6, "o", color=col, ms=4)
        th = nxt; pts.append(th)
    ax.plot(th, U(th) * 1e6, "o", color=col, ms=4)
    for m, p in enumerate(pts[:2]):
        ax.annotate(rf"$\theta^{{({m + 1})}}$", (p, 0), xytext=(8 if (m == 1 and col == sp.VERMILLION) else 0, -13), textcoords="offset points",
                    ha="center", va="top", fontsize=7.5, color=col)
    ax.axvline(9892.2, color=sp.CONTEXT, lw=0.6, ls=":")
    ax.text(9892.2 + 30, 3330, r"$\hat\theta=9892.2$", fontsize=7, color=sp.INK2, va="top")
    ax.set_xlabel(r"$\theta$"); ax.set_ylabel(r"$U(\theta)\times 10^6$")
    ax.set_title(title, fontweight="normal", fontsize=8)
    ax.set_ylim(-700, 3400); ax.set_xlim(8500, 10400); ax.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.82))
    print(title[:3], [round(p, 1) for p in pts])
fig.tight_layout()
sp.save(fig, OUT / "ch4-newton")

# 2. Poisson 回归：方差随均值增大，权重 w = 1/mu 随之变小（4.4 节）
x = np.array([-1, -1, 0, 0, 0, 0, 1, 1, 1], float)
yy = np.array([2, 3, 6, 7, 8, 9, 10, 12, 15], float)
b1, b2 = 7.45163, 4.93530
xg = np.linspace(-1.3, 1.3, 100); mu = b1 + b2 * xg
fig, ax = plt.subplots(figsize=(4.4, 2.9))
ax.fill_between(xg, mu - 2 * np.sqrt(mu), mu + 2 * np.sqrt(mu), color=sp.SKY, alpha=0.25, lw=0, label=r"$\hat\mu\pm 2\sqrt{\hat\mu}$")
ax.plot(xg, mu, color=sp.BLUE, lw=1.3, label=r"$\hat\mu = 7.452 + 4.935x$")
ax.plot(x, yy, "o", color=sp.INK, ms=4, label="表 4.3 的数据")
for xv in (-1, 0, 1):
    m = b1 + b2 * xv
    ax.annotate(rf"$\hat\mu={m:.2f}$" + "\n" + rf"$w=1/\hat\mu={1 / m:.3f}$", (xv, m), xytext=(10, -28 if xv < 1 else -36),
                textcoords="offset points", fontsize=7, color=sp.BLUE)
ax.set_xticks([-1, 0, 1]); ax.set_xlim(-1.45, 1.75); ax.set_ylim(-2, 22)
ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout()
sp.save(fig, OUT / "ch4-weights")
print("done")

# 3. 峰顶的弯曲程度与标准误（4.2 节，图 4.4 之后）
ll = lambda th: ((lam - 1) * np.log(y) + np.log(lam) - lam * np.log(th)).sum() - ((y[:, None] / th) ** lam).sum(0) if np.ndim(th) else \
    ((lam - 1) * np.log(y) + np.log(lam) - lam * np.log(th)).sum() - ((y / th) ** lam).sum()
thh = np.sqrt((y ** 2).mean()); Ih = I(thh); se = 1 / np.sqrt(Ih)
tt = np.linspace(7000, 13000, 400)
lv = np.array([ll(v) for v in tt]) - ll(thh)
fig, ax = plt.subplots(figsize=(5.2, 3.0))
ax.plot(tt, lv, color=sp.BLUE, lw=1.4, label=r"$l(\theta)-l(\hat\theta)$（表 4.1 的数据）")
ax.plot(tt, -0.5 * Ih * (tt - thh) ** 2, color=sp.ORANGE, lw=1.1, ls="--", label=r"$-\frac{1}{2}\mathfrak{I}(\theta-\hat\theta)^2$（同样弯曲的抛物线）")
for drop, col, txt in [(0.5, sp.INK2, r"$\hat\theta\pm$ s.e.：$9892\pm707$"), (1.96 ** 2 / 2, sp.GREEN, r"$\hat\theta\pm1.96\,$s.e.：$(8506,\ 11278)$")]:
    a, b = thh - np.sqrt(2 * drop / Ih), thh + np.sqrt(2 * drop / Ih)
    ax.annotate("", xy=(a, -drop), xytext=(b, -drop), arrowprops=dict(arrowstyle="<->", color=col, lw=1.0))
    ax.text(thh, -drop - 0.12, txt, color=col, fontsize=7.5, ha="center", va="top")
    ax.text(13000, -drop, f"下降 {drop:.2f}", color=col, fontsize=7, ha="right", va="bottom")
ax.axvline(thh, color=sp.CONTEXT, lw=0.6, ls=":")
ax.set_xlim(7000, 13000); ax.set_ylim(-4.2, 0.6)
ax.set_xlabel(r"$\theta$"); ax.set_ylabel("相对于最高点的对数似然")
ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 0.0))
fig.tight_layout()
sp.save(fig, OUT / "ch4-curvature")
print("done3", round(thh, 1), round(Ih * 1e6, 3), round(se, 1), round(thh - 1.96 * se), round(thh + 1.96 * se))
