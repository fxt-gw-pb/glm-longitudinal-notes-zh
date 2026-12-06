"""第 11 章与后记的补充图。运行：python3 code/supfig_ch11.py [图名 ...]（不给图名则全画）
数据：卒中数据（stroke.wide）与 hepatitis 数据由 R 程序包 dobson 导出到 code/data/（见 code/ch11_check.R）；
表 11.7 的估计值照抄原书（数据缩减行按勘误改正），“随机截距+随机斜率”一行与方差分量来自 ch11_check.R 的 lme4 拟合。"""
import sys
import csv
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DATA = HERE / "code" / "data"
WANT = set(sys.argv[1:])
GCOL = {"A": sp.BLUE, "B": sp.VERMILLION, "C": sp.GREEN}
GNAME = {"A": "A 组（新的作业治疗）", "B": "B 组（同院现行康复）", "C": "C 组（另院常规护理）"}


def want(name):
    return not WANT or name in WANT


def read_csv(name):
    with open(DATA / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# 卒中数据：24 人 × 8 周
long = read_csv("stroke_long.csv")
Y = np.zeros((24, 8))
GROUP = [""] * 24
for r in long:
    i, t = int(float(r["Subject"])) - 1, int(r["time"]) - 1
    Y[i, t] = float(r["ability"])
    GROUP[i] = r["Group"]
GROUP = np.array(GROUP)
WEEK = np.arange(1, 9)
LINES = read_csv("stroke_subject_lines.csv")
col = lambda k: np.array([float(r[k]) for r in LINES])

# ---------------------------------------------------------------------------
# 1. 按组拆开的个体轨迹（11.2 节，图 11.3 后）
# ---------------------------------------------------------------------------
if want("groups"):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), sharey=True)
    for ax, g in zip(axes, "ABC"):
        idx = np.where(GROUP == g)[0]
        for i in idx:
            ax.plot(WEEK, Y[i], color=sp.CONTEXT, lw=0.8, alpha=0.9)
        ax.plot(WEEK, Y[idx].mean(0), color=GCOL[g], lw=2.2, marker="o", ms=3)
        ax.set_title(GNAME[g], fontsize=8.5)
        ax.set_xticks([1, 2, 4, 6, 8]); ax.set_xlabel("周")
        ax.set_ylim(0, 110)
    axes[0].set_ylabel("功能能力评分")
    axes[0].text(1.1, 102, "第 5 号：8 周都是 100 分", fontsize=7.3, color=sp.INK2, va="bottom")
    fig.tight_layout(w_pad=0.8)
    sp.save(fig, OUT / "ch11-groups")

# ---------------------------------------------------------------------------
# 2. 数据缩减：24 人各自的截距与斜率（表 11.4，11.2 节表 11.6 后）
# ---------------------------------------------------------------------------
if want("subjectfits"):
    a, b, sa, sb = col("ols_a"), col("ols_b"), col("ols_se_a"), col("ols_se_b")
    pos = np.arange(24)[::-1] + np.repeat([2, 1, 0], 8) * 1.2  # 组间留空
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.9), sharey=True)
    for ax, est, se, lab in [(axes[0], a, sa, "截距（第 0 周的拟合值）"), (axes[1], b, sb, "斜率（每周的改善）")]:
        for g in "ABC":
            k = GROUP == g
            ax.errorbar(est[k], pos[k], xerr=1.96 * se[k], fmt="o", ms=3.2, color=GCOL[g],
                        ecolor=GCOL[g], elinewidth=0.9, capsize=0)
            m = est[k].mean()
            ax.plot([m, m], [pos[k].min() - 0.5, pos[k].max() + 0.5], color=GCOL[g], lw=1.2, ls="--")
        ax.set_xlabel(lab)
    axes[0].set_yticks(pos); axes[0].set_yticklabels([str(i + 1) for i in range(24)], fontsize=6.5)
    axes[0].set_ylabel("研究对象编号")
    for g, y in zip("ABC", [pos[GROUP == g].max() + 0.9 for g in "ABC"]):
        axes[1].text(11.8, y - 0.2, GNAME[g][:3], color=GCOL[g], fontsize=7.5, ha="right", va="top", fontweight="bold")
    axes[0].annotate("第 5 号：标准误为 0", xy=(100, pos[4]), xytext=(62, pos[4] - 3.2), fontsize=7,
                     color=sp.INK2, arrowprops=dict(arrowstyle="-|>", color=sp.INK2, lw=0.6))
    fig.tight_layout(w_pad=0.6)
    sp.save(fig, OUT / "ch11-subjectfits")

# ---------------------------------------------------------------------------
# 3. 四种相关结构（11.3 节式 (11.10) 后），用卒中例子的估计值
# ---------------------------------------------------------------------------
R_obs = np.corrcoef(Y.T)
if want("corrstruct"):
    lag = np.abs(np.subtract.outer(np.arange(8), np.arange(8)))
    mats = [(np.eye(8), "独立\n0 个相关参数"),
            (np.where(lag == 0, 1, 0.831), "可交换，$\\rho=0.831$\n1 个相关参数"),
            (0.960 ** lag, "一阶自回归，$\\rho=0.960$\n1 个相关参数"),
            (R_obs, "非结构化（以表 11.2 示意）\n28 个相关参数")]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.25))
    for ax, (M, t) in zip(axes, mats):
        im = ax.imshow(M, vmin=0, vmax=1, cmap=sp.SEQUENTIAL)
        ax.set_title(t, fontsize=7.8, fontweight="normal")
        ax.set_xticks([0, 7]); ax.set_xticklabels(["1", "8"]); ax.set_yticks([0, 7]); ax.set_yticklabels(["1", "8"])
        ax.tick_params(length=0, labelsize=7); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("周", fontsize=7.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("相关系数", fontsize=7.5); cb.ax.tick_params(labelsize=7)
    sp.save(fig, OUT / "ch11-corrstruct")

# ---------------------------------------------------------------------------
# 4. 组内相关系数（11.5 节）：总方差相同，rho 不同。模拟数据
# ---------------------------------------------------------------------------
if want("icc"):
    rng = np.random.default_rng(2024)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), sharey=True)
    for ax, rho in zip(axes, [0.2, 0.8]):
        a = rng.normal(0, np.sqrt(rho), 8)
        for j in range(8):
            y = a[j] + rng.normal(0, np.sqrt(1 - rho), 6)
            ax.plot(np.full(6, j + 1) + rng.uniform(-0.12, 0.12, 6), y, "o", ms=3, color=sp.BLUE, alpha=0.8)
            ax.plot([j + 0.7, j + 1.3], [y.mean()] * 2, color=sp.VERMILLION, lw=1.6)
        ax.axhline(0, color=sp.INK2, lw=0.6, ls=":")
        ax.set_title(f"$\\rho = {rho}$：$\\sigma_a^2 = {rho}$，$\\sigma_e^2 = {1 - rho:.1f}$", fontsize=8.5)
        ax.set_xticks(range(1, 9)); ax.set_xlabel("群（地区）$j$")
    axes[0].set_ylabel("$Y_{jk} - \\mu$")
    fig.tight_layout(w_pad=0.8)
    sp.save(fig, OUT / "ch11-icc")

# ---------------------------------------------------------------------------
# 5. 随机截距 vs 随机截距+随机斜率（11.6 节）：个人直线与方差随时间的变化
#    方差分量（lme4，ML）：随机截距模型 sigma_a=18.802, sigma_e=8.488；
#    式 (11.14) 型模型 sigma_a=19.247, sigma_b=2.689, sigma_e=5.198
# ---------------------------------------------------------------------------
if want("fan"):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    tt = np.array([1, 8])
    for ax, ka, kb, title in [(axes[0], "ri_a", "ri_b", "（a）只有随机截距"),
                              (axes[1], "rs_a", "rs_b", "（b）随机截距 + 随机斜率")]:
        for a_, b_, g in zip(col(ka), col(kb), GROUP):
            ax.plot(tt, a_ + b_ * tt, color=GCOL[g], lw=0.9, alpha=0.85)
        ax.set_title(title, fontsize=8.5); ax.set_xlabel("周"); ax.set_xticks([1, 4, 8]); ax.set_ylim(-5, 115)
    axes[0].set_ylabel("模型给出的个人直线")
    for g, y in zip("ABC", [108, 99, 90]):
        axes[0].text(1.2, y, g + " 组", color=GCOL[g], fontsize=7.5, fontweight="bold")
    # (c) 每周得分的方差：数据（组内合并方差）与两种模型的含义
    resid = Y - np.vstack([Y[GROUP == GROUP[i]].mean(0) for i in range(24)])
    v_obs = (resid ** 2).sum(0) / (24 - 3)
    t = np.linspace(1, 8, 50)
    ax = axes[2]
    ax.plot(WEEK, v_obs, "o", ms=3.5, color=sp.INK, label="数据（组内方差）")
    ax.plot(t, np.full_like(t, 18.802 ** 2 + 8.488 ** 2), color=sp.ORANGE, lw=1.6, label="只有随机截距")
    ax.plot(t, 19.247 ** 2 + t ** 2 * 2.689 ** 2 + 5.198 ** 2, color=sp.BLUE, lw=1.6, label="加随机斜率")
    ax.set_title("（c）各周得分的方差", fontsize=8.5); ax.set_xlabel("周"); ax.set_xticks([1, 4, 8])
    ax.set_ylim(0, 1000); ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(w_pad=0.7)
    sp.save(fig, OUT / "ch11-fan")

# ---------------------------------------------------------------------------
# 6. 表 11.7 的森林图（11.6 节）：组间差异的估计值与 95% 置信区间
# ---------------------------------------------------------------------------
if want("forest"):
    rows = ["朴素合并", "数据缩减", "GEE，独立", "GEE，可交换", "GEE，AR(1)", "GEE，非结构化",
            "随机效应（表 11.7）", "加随机斜率（R 补算）"]
    est = {  # (估计值, 标准误)：alpha2-alpha1, alpha3-alpha1, beta2-beta1, beta3-beta1
        "a2": [(3.348, 8.166), (3.348, 10.709), (3.348, 11.884), (3.348, 11.884), (-0.270, 11.139), (2.058, 11.564), (3.348, 9.966), (3.348, 9.834)],
        "a3": [(-0.022, 8.166), (-0.022, 10.709), (-0.022, 11.130), (-0.022, 11.130), (-6.396, 10.551), (-1.403, 10.906), (-0.022, 9.966), (-0.022, 9.834)],
        "b2": [(-1.994, 1.617), (-1.994, 1.528), (-1.994, 1.509), (-1.994, 1.509), (-2.142, 1.360), (-3.559, 1.563), (-1.994, 0.655), (-1.994, 1.403)],
        "b3": [(-2.686, 1.617), (-2.686, 1.528), (-2.686, 1.502), (-2.686, 1.502), (-2.236, 1.504), (-4.012, 1.598), (-2.686, 0.655), (-2.686, 1.403)],
    }
    titles = {"a2": "截距差 $\\alpha_2-\\alpha_1$（B 减 A）", "a3": "截距差 $\\alpha_3-\\alpha_1$（C 减 A）",
              "b2": "斜率差 $\\beta_2-\\beta_1$（B 减 A）", "b3": "斜率差 $\\beta_3-\\beta_1$（C 减 A）"}
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.3), sharey=True)
    ypos = np.arange(len(rows))[::-1]
    for ax, k in zip(axes.ravel(), ["a2", "a3", "b2", "b3"]):
        for y, (e, s), name in zip(ypos, est[k], rows):
            lo, hi = e - 1.96 * s, e + 1.96 * s
            c = sp.VERMILLION if "R 补算" in name else (sp.BLUE if hi < 0 or lo > 0 else sp.INK2)
            ax.plot([lo, hi], [y, y], color=c, lw=1.3)
            ax.plot(e, y, "s" if "R 补算" in name else "o", color=c, ms=3.8)
        ax.axvline(0, color=sp.INK, lw=0.7)
        ax.set_title(titles[k], fontsize=8.5)
    axes[0, 0].set_yticks(ypos); axes[0, 0].set_yticklabels(rows, fontsize=7.5)
    axes[1, 0].set_xlabel("估计值与 95% 置信区间"); axes[1, 1].set_xlabel("估计值与 95% 置信区间")
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    sp.save(fig, OUT / "ch11-forest")

# ---------------------------------------------------------------------------
# 7. 相关系数随间隔周数下降（11.6 节表 11.8 后）
# ---------------------------------------------------------------------------
if want("corrlag"):
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    rng = np.random.default_rng(3)
    for d in range(1, 8):
        r = np.array([R_obs[j, j + d] for j in range(8 - d)])
        ax.plot(d + rng.uniform(-0.08, 0.08, r.size), r, "o", ms=3.4, color=sp.INK2, alpha=0.85,
                label="表 11.2 的相关系数" if d == 1 else None)
    d = np.linspace(0, 7, 100)
    ax.plot(d, 0.960 ** d, color=sp.BLUE, lw=1.6, label="一阶自回归 $0.960^{d}$")
    ax.plot([0.6, 7.2], [0.831, 0.831], color=sp.ORANGE, lw=1.6, ls="--", label="可交换 $\\rho=0.831$")
    ax.set_xlim(0.5, 7.4); ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("两次测量相隔的周数 $d$"); ax.set_ylabel("相关系数")
    ax.legend(fontsize=7.5, loc="lower left")
    sp.save(fig, OUT / "ch11-corrlag")

# ---------------------------------------------------------------------------
# 8. 收缩：各人单独拟合的斜率 vs 混合模型给出的斜率（11.7 节）
# ---------------------------------------------------------------------------
if want("shrink"):
    b_ols, b_rs, se_b = col("ols_b"), col("rs_b"), col("ols_se_b")
    gm = {g: b_ols[GROUP == g].mean() for g in "ABC"}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, g in zip(axes, "ABC"):
        k = np.where(GROUP == g)[0]
        for i in k:
            ax.annotate("", xy=(1, b_rs[i]), xytext=(0, b_ols[i]),
                        arrowprops=dict(arrowstyle="-|>", color=GCOL[g], lw=0.9, shrinkA=2, shrinkB=2))
            ax.plot(0, b_ols[i], "o", ms=3, color=sp.INK2)
        ax.axhline(gm[g], color=GCOL[g], lw=0.9, ls="--")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["各人单独\n拟合", "混合模型"])
        ax.set_xlim(-0.35, 1.25); ax.set_title(GNAME[g][:3] + "（虚线：组均值）", fontsize=8.3)
    axes[0].set_ylabel("斜率（每周的改善）")
    axes[0].annotate("第 5 号", xy=(0, 0), xytext=(0.25, 1.6), fontsize=7, color=sp.INK2,
                     arrowprops=dict(arrowstyle="-|>", color=sp.INK2, lw=0.6))
    fig.tight_layout(w_pad=0.6)
    sp.save(fig, OUT / "ch11-shrink")

# ---------------------------------------------------------------------------
# 9. 后记：置乱与盲法报告的“辨认测试”（hepatitis 数据）
# ---------------------------------------------------------------------------
def km(time, event):
    order = np.argsort(time, kind="stable"); time, event = time[order], event[order]
    ts, ss, s, n = [0.0], [1.0], 1.0, len(time)
    cens = []
    for u in np.unique(time):
        at = time == u; d = event[at].sum()
        if d:
            s *= 1 - d / n; ts.append(u); ss.append(s)
        if (~event[at]).any():
            cens.append((u, s))
        n -= at.sum()
    ts.append(time.max()); ss.append(s)
    return np.array(ts), np.array(ss), cens


if want("lineup"):
    hep = read_csv("hepatitis.csv")
    ht = np.array([float(r["time"]) for r in hep])
    he = np.array([r["censor"] == "died" for r in hep])
    hg = np.array([r["group"] for r in hep])
    rng = np.random.default_rng(350)
    real_at = 7  # 第 8 格是真实分组（标签隐去），其余 11 格是随机置乱
    fig, axes = plt.subplots(3, 4, figsize=(7.0, 4.2), sharex=True, sharey=True)
    for p, ax in enumerate(axes.ravel()):
        g = hg if p == real_at else rng.permutation(hg)
        for lab, c in zip(["no treatment", "prednisolone"], [sp.BLUE, sp.VERMILLION]):
            k = g == lab
            t, s, cens = km(ht[k], he[k])
            ax.step(t, s, where="post", color=c, lw=1.1)
            if cens:
                cx, cy = zip(*cens)
                ax.plot(cx, cy, "|", color=c, ms=4, mew=0.8)
        ax.text(0.96, 0.95, f"{p + 1}", transform=ax.transAxes, ha="right", va="top", fontsize=8, fontweight="bold")
        ax.set_ylim(0, 1.03); ax.set_xticks([0, 50, 100, 150])
    for ax in axes[-1]:
        ax.set_xlabel("时间（月）")
    for ax in axes[:, 0]:
        ax.set_ylabel("生存概率")
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    sp.save(fig, OUT / "chP-lineup")
