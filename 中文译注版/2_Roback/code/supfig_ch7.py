"""第 7 章补充图。运行：python3 code/supfig_ch7.py（在 2_Roback 目录下）"""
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
DATA = HERE.parent / "src" / "2_Roback" / "_repo" / "data"

# 1. 情景 1 的置信区间覆盖率：窝效应存在时，二项模型的区间太窄
rng = np.random.default_rng(2026)
n_dam, m = 24, 10
tq = stats.t.ppf(0.975, n_dam - 1)


def fit(y):
    """截距模型：返回二项与准二项的 Wald 型 95% 区间（logit 尺度）。"""
    ph = y.sum() / (n_dam * m)
    b = np.log(ph / (1 - ph))
    se = 1 / np.sqrt(n_dam * m * ph * (1 - ph))
    phi = np.sum((y - m * ph) ** 2 / (m * ph * (1 - ph))) / (n_dam - 1)
    return (b - 1.96 * se, b + 1.96 * se), (b - tq * se * np.sqrt(phi), b + tq * se * np.sqrt(phi))


def sim(scen, R):
    p = np.full((R, n_dam), 0.5) if scen == "1a" else rng.beta(0.5, 0.5, (R, n_dam))
    return rng.binomial(m, p)


expit = lambda x: 1 / (1 + np.exp(-x))
R = 4000
cover = {}
for scen in ["1a", "1b"]:
    ys = sim(scen, R)
    res = [fit(y) for y in ys]
    cover[scen] = [np.mean([r[k][0] < 0 < r[k][1] for r in res]) for k in (0, 1)]
print("覆盖率", cover)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.9), gridspec_kw={"width_ratios": [1.5, 1]})
ys = sim("1b", 25)
for i, y in enumerate(ys):
    for k, (col, dy) in enumerate([(sp.BLUE, 0.17), (sp.VERMILLION, -0.17)]):
        lo, hi = expit(np.array(fit(y)[k]))
        miss = not (lo < 0.5 < hi)
        a1.plot([lo, hi], [i + dy] * 2, color=col, lw=1.4 if miss else 0.9, alpha=1 if miss else 0.55)
        if miss:
            a1.plot([lo, hi], [i + dy] * 2, "|", color=col, ms=4)
a1.axvline(0.5, color=sp.INK, lw=0.8, ls="--")
a1.set_yticks([]); a1.set_ylabel("25 个模拟数据集（情景 1b）")
a1.set_xlabel("缺陷概率 $p$ 的 95% 置信区间")
a1.plot([], [], color=sp.BLUE, label="二项（假定独立）"); a1.plot([], [], color=sp.VERMILLION, label="准二项")
a1.legend(loc="lower left", frameon=False, fontsize=7.5)
a1.set_title("（a）区间宽度：粗线为未覆盖真值 0.5 者", fontweight="normal")
x = np.arange(2)
for k, (col, lab) in enumerate([(sp.BLUE, "二项"), (sp.VERMILLION, "准二项")]):
    v = [cover["1a"][k], cover["1b"][k]]
    a2.plot(x + (k - 0.5) * 0.18, v, "o", color=col, ms=5, label=lab)
    for xi, vi in zip(x, v):
        a2.text(xi + (k - 0.5) * 0.18 + (0.07 if k else -0.07), vi, f"{vi:.0%}", color=col, fontsize=7.5,
                ha="left" if k else "right", va="center")
a2.axhline(0.95, color=sp.INK2, lw=0.8, ls="--"); a2.text(0.5, 0.94, "名义 95%", fontsize=7, color=sp.INK2, ha="center", va="top")
a2.set_xticks(x, ["情景 1a\n（无窝效应）", "情景 1b\n（有窝效应）"]); a2.set_xlim(-0.5, 1.5)
a2.set_ylim(0.45, 1.0); a2.set_ylabel(f"覆盖率（{R} 次模拟）")
a2.legend(loc="lower left", frameon=False, fontsize=7.5)
a2.set_title("（b）区间覆盖真值的比例", fontweight="normal")
fig.tight_layout(); sp.save(fig, OUT / "ch7-coverage")

# 2. 树木生长：护树管只出现在一个样带里
d = pd.read_csv(DATA / "treetube.csv")
w = d[d.YEAR.isin([1990, 1991])].pivot_table(index=["ID", "TRANSECT", "TUBEX"], columns="YEAR", values="HEIGHT").reset_index()
w["g"] = w[1991] - w[1990]
w = w.dropna(subset=["g"])
tr = sorted(w.TRANSECT.unique())
fig, ax = plt.subplots(figsize=(6.0, 2.7))
for j, t in enumerate(tr):
    s = w[w.TRANSECT == t]
    col = sp.VERMILLION if s.TUBEX.iloc[0] == 1 else sp.BLUE
    jit = rng.uniform(-0.22, 0.22, len(s))
    ax.scatter(j + jit, s.g, s=8 if col == sp.BLUE else 12, color=col, alpha=0.45 if col == sp.BLUE else 0.9, lw=0)
    ax.hlines(s.g.mean(), j - 0.32, j + 0.32, color=sp.INK, lw=1.6)
    ax.text(j, -0.13, f"$n$={len(s)}", ha="center", fontsize=7, color=sp.INK2)
ax.set_xticks(range(len(tr)), [f"样带 {t}" for t in tr])
ax.set_ylim(-0.17, 1.0); ax.set_ylabel("第一年生长量（1991 年 − 1990 年树高）".replace("−", "-"))
ax.scatter([], [], s=12, color=sp.BLUE, label="无护树管"); ax.scatter([], [], s=12, color=sp.VERMILLION, label="有护树管")
ax.plot([], [], color=sp.INK, lw=1.6, label="样带均值")
ax.legend(loc="upper left", frameon=False, fontsize=7.5, ncol=3)
fig.tight_layout(); sp.save(fig, OUT / "ch7-transect")
