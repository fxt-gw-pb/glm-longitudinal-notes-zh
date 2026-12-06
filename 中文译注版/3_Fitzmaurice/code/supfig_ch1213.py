"""第 12–13 章补充图。数据由 code/ch1213_check.R 导出到 code/ch1213_data/，
在 3_Fitzmaurice 目录下运行：python3 code/supfig_ch1213.py [图名 ...]（不给图名则全部重画）"""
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
DAT = HERE / "code" / "ch1213_data"
WANT = set(sys.argv[1:])


def want(name):
    return not WANT or name in WANT


def plackett(m1, m2, psi):
    """给定两个边际概率与比值比，返回 Pr(Y1 = 1, Y2 = 1)。"""
    m1, m2 = np.broadcast_arrays(np.asarray(m1, float), np.asarray(m2, float))
    if abs(psi - 1) < 1e-12:
        return m1 * m2
    a = 1 + (m1 + m2) * (psi - 1)
    return (a - np.sqrt(a ** 2 - 4 * psi * (psi - 1) * m1 * m2)) / (2 * (psi - 1))


# ---- 1. 二分类响应的相关受边际概率限制，比值比不受（12.2 节） ----
if want("ch12-binary-corr"):
    m1 = 0.2
    m2 = np.linspace(0.005, 0.995, 400)
    sd = np.sqrt(m1 * (1 - m1) * m2 * (1 - m2))
    up = (np.minimum(m1, m2) - m1 * m2) / sd
    lo = (np.maximum(0, m1 + m2 - 1) - m1 * m2) / sd
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.5))
    ax = axes[0]
    ax.fill_between(m2, lo, up, color=sp.SKY, alpha=0.45, lw=0)
    ax.plot(m2, up, color=sp.BLUE, lw=1.4, label="相关的上界")
    ax.plot(m2, lo, color=sp.BLUE, lw=1.4, ls="--", label="相关的下界")
    ax.plot([0.8], [0.25], "o", color=sp.VERMILLION, ms=4)
    ax.annotate("$\\mu_2=0.8$ 时\n最大只能到 0.25", (0.8, 0.25), (0.47, 0.62), fontsize=7, color=sp.VERMILLION,
                arrowprops=dict(arrowstyle="-", color=sp.VERMILLION, lw=0.6))
    ax.axhline(0, color=sp.INK2, lw=0.5)
    ax.set_xlabel("$\\mu_2=\\Pr(Y_2=1)$"); ax.set_ylabel("$\\mathrm{Corr}(Y_1,Y_2)$ 可取的范围")
    ax.set_title("$\\mu_1=0.2$", fontsize=8.5); ax.set_ylim(-1.05, 1.05); ax.legend(fontsize=6.8, loc="lower left")
    ax = axes[1]
    mu = np.linspace(0.01, 0.99, 400)
    for psi, col in [(3, sp.GREEN), (20, sp.VERMILLION)]:
        nu = plackett(mu, mu, psi)
        ax.plot(mu, (nu - mu ** 2) / (mu * (1 - mu)), color=col, lw=1.4, label=f"比值比固定为 {psi}")
    ax.set_xlabel("$\\mu_1=\\mu_2=\\Pr(Y_j=1)$"); ax.set_ylabel("对应的相关")
    ax.set_title("同一个比值比，相关随均值变", fontsize=8.5); ax.set_ylim(0, 1); ax.legend(fontsize=6.8, loc="lower center")
    fig.tight_layout(); sp.save(fig, OUT / "ch12-binary-corr")
    nu = plackett(0.2, 0.2, np.exp(3)); print("ch12-binary-corr: OR=e^3, mu=0.2 -> corr", round(float((nu - 0.04) / 0.16), 3))


# ---- 2. 边际（总体平均）曲线与个体曲线（12.2 节） ----
if want("ch12-marg-cond"):
    rng = np.random.default_rng(12)
    t = np.linspace(0, 10, 200)
    b0, b1, sb = -2.5, 0.5, 2.0
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    for b in rng.normal(0, sb, 25):
        ax.plot(t, stats.logistic.cdf(b0 + b + b1 * t), color=sp.INK2, lw=0.5, alpha=0.45)
    z, w = np.polynomial.hermite_e.hermegauss(60); w = w / w.sum()
    marg = (stats.logistic.cdf(b0 + b1 * t[:, None] + sb * z[None, :]) * w).sum(1)
    ax.plot(t, stats.logistic.cdf(b0 + b1 * t), color=sp.BLUE, lw=1.8, label="典型个体（$b_i=0$）的曲线")
    ax.plot(t, marg, color=sp.VERMILLION, lw=1.8, label="全体个体概率的平均：边际曲线")
    ax.set_xlabel("时间"); ax.set_ylabel("$\\Pr(Y_{ij}=1)$"); ax.set_ylim(0, 1)
    ax.legend(fontsize=6.8, loc="upper left")
    fig.tight_layout(); sp.save(fig, OUT / "ch12-marg-cond")
    lo = np.log(marg / (1 - marg)); sl = np.polyfit(t, lo, 1)[0]
    print("ch12-marg-cond: marginal logit slope ~", round(sl, 3), " vs conditional", b1,
          " approx", round(b1 / np.sqrt(1 + 0.346 * sb ** 2), 3))


# ---- 3. 麻风例子：三种标准误（13.4 节，表 13.6、表 13.9–13.11；数值见 code/ch1213_check.out） ----
if want("ch13-lep-se"):
    b = -0.5141
    meth = [("基于模型，$\\phi=1$（表 13.10）", sp.INK2, "s"), ("基于模型，$\\widehat{\\phi}=3.41$（表 13.11）", sp.BLUE, "^"),
            ("三明治（表 13.9）", sp.VERMILLION, "o")]
    se = {"截距": (0.0557, 0.1028, 0.0801), "Time": (0.0619, 0.1142, 0.1572), "Time × Trt": (0.0832, 0.1536, 0.1966)}
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.3), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    for r, (par, v) in enumerate(se.items()):
        for m, (lab, col, mk) in enumerate(meth):
            ax.plot(v[m], 2 - r + (1 - m) * 0.18, mk, color=col, ms=4.5, label=lab if r == 0 else None)
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels(list(se)); ax.set_xlabel("标准误"); ax.set_xlim(0, 0.22); ax.set_ylim(-0.5, 2.5)
    ax.grid(axis="y", visible=False); ax.set_title("(a) 三个参数的标准误", fontsize=8.5)
    ax = axes[1]
    for k, (lab, col, mk) in enumerate(meth):
        s_ = se["Time × Trt"][k]; y = 2 - k
        lo, hi = np.exp(b - 1.96 * s_), np.exp(b + 1.96 * s_)
        ax.plot([lo, hi], [y, y], color=col, lw=1.6); ax.plot([np.exp(b)], [y], mk, color=col, ms=4.5)
        ax.text(hi + 0.02, y, f"{lo:.2f}–{hi:.2f}", va="center", fontsize=7, color=col)
    ax.axvline(1, color=sp.INK2, lw=0.6, ls=":")
    ax.set_yticks([]); ax.set_xlabel("率比 $e^{\\beta_3}$ 及 95% 置信区间"); ax.set_xlim(0.35, 1.2); ax.set_ylim(-0.5, 2.5)
    ax.set_title("(b) 抗生素对安慰剂", fontsize=8.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.6, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1)); sp.save(fig, OUT / "ch13-lep-se")
    vm = {"A": (22.7 / 9.3, 21.6 / 5.3), "B": (27.6 / 10.0, 37.9 / 6.1), "安慰剂": (15.7 / 12.9, 51.1 / 12.3)}
    print("ch13-lep-se: RR", round(np.exp(b), 3), " var/mean (baseline, follow-up):", {k: tuple(round(x, 2) for x in v) for k, v in vm.items()},
          " sandwich/phi-model ratio:", {k: round(v[2] / v[1], 2) for k, v in se.items()})


# ---- 4. 模拟：研究对象少时三明治标准误偏小（13.2 节） ----
# 连续响应、每人 4 次、可交换相关 0.5；处理组是个体间协变量；用工作独立（普通最小二乘）估计，
# 比较三种标准误的 95% 置信区间覆盖率：基于模型（假定独立）、三明治、Mancl–DeRouen 校正的三明治。
if want("ch13-sandwich-cov"):
    rng = np.random.default_rng(2013)
    n, rho, reps = 4, 0.5, 4000
    Ns = [10, 16, 24, 40, 70, 120, 200]
    L = np.linalg.cholesky((1 - rho) * np.eye(n) + rho * np.ones((n, n)))
    t = np.arange(n, dtype=float)
    res = {k: [] for k in ("model", "sand", "md")}
    for N in Ns:
        trt = np.repeat([0.0, 1.0], N // 2)
        X = np.concatenate([np.column_stack([np.ones(n), np.full(n, g), t, g * t]) for g in trt])   # (N*n, 4)
        XtXi = np.linalg.inv(X.T @ X); p = X.shape[1]
        Xi = X.reshape(N, n, p)
        H = np.einsum("inp,pq,imq->inm", Xi, XtXi, Xi)                    # 每人的帽子矩阵块 H_ii
        A = np.linalg.inv(np.eye(n)[None] - H)                             # (I - H_ii)^{-1}
        hit = {k: 0 for k in res}
        for _ in range(reps):
            e = (rng.standard_normal((N, n)) @ L.T).reshape(-1)           # 真值 beta = 0
            b = XtXi @ (X.T @ e); r = (e - X @ b).reshape(N, n)
            s2 = (r ** 2).sum() / (N * n - p)
            u = np.einsum("inp,in->ip", Xi, r); um = np.einsum("inp,inm,im->ip", Xi, A, r)
            V = {"model": s2 * XtXi, "sand": XtXi @ (u.T @ u) @ XtXi, "md": XtXi @ (um.T @ um) @ XtXi}
            for k in hit:
                hit[k] += abs(b[1]) <= 1.96 * np.sqrt(V[k][1, 1])
        for k in res:
            res[k].append(hit[k] / reps)
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    ax.axhline(0.95, color=sp.INK2, lw=0.7, ls=":")
    for k, lab, col, mk in [("model", "基于模型（假定独立）", sp.INK2, "s"), ("sand", "三明治", sp.VERMILLION, "o"),
                            ("md", "Mancl–DeRouen 校正的三明治", sp.BLUE, "^")]:
        ax.plot(Ns, res[k], marker=mk, ms=3.5, color=col, lw=1.3, label=lab)
    ax.set_xscale("log"); ax.set_xticks(Ns); ax.set_xticklabels([str(x) for x in Ns])
    ax.set_xlabel("研究对象数 $N$（每人 4 次测量）"); ax.set_ylabel("95% 置信区间的实际覆盖率")
    ax.set_ylim(0.6, 1.0); ax.legend(fontsize=6.8, loc="lower right")
    fig.tight_layout(); sp.save(fig, OUT / "ch13-sandwich-cov")
    print("ch13-sandwich-cov:", {k: [round(v, 3) for v in res[k]] for k in res})


# ---- 5. Muscatine：各队列的观测肥胖比例与边际模型拟合（13.4 节，表 13.1、表 13.3、表 13.5） ----
if want("ch13-mus-fit"):
    m = pd.read_csv(DAT / "muscatine.csv").dropna(subset=["y"])
    pr = pd.read_csv(DAT / "muscatine_prob.csv")
    g = m.groupby(["gender", "baseage", "age"]).y.agg(["mean", "size"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.6), sharey=True)
    cols = [sp.BLUE, sp.VERMILLION, sp.GREEN, sp.ORANGE, sp.PURPLE]
    for ax, gen, name, q, c in [(axes[0], 0, "男孩", "boys_q", "boys_c"), (axes[1], 1, "女孩", "girls_q", "girls_c")]:
        for k, (ba, sub) in enumerate(g[g.gender == gen].groupby("baseage")):
            ax.plot(sub.age, sub["mean"], "-o", color=cols[k], lw=0.9, ms=3, alpha=0.9,
                    label=f"{int(ba) - 1}–{int(ba) + 1} 岁队列")
        ax.plot(pr.age, pr[q], color=sp.INK, lw=1.4, ls="--", label="二次模型（表 13.3）")
        ax.plot(pr.age, pr[c], color=sp.INK, lw=1.4, label="三次模型（表 13.5）")
        ax.set_title(name, fontsize=8.5); ax.set_xlabel("年龄（岁）"); ax.set_xticks(range(6, 19, 2))
    axes[0].set_ylabel("肥胖比例"); axes[0].set_ylim(0.05, 0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.6, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.13, 1, 1)); sp.save(fig, OUT / "ch13-mus-fit")
    print("ch13-mus-fit: cells", len(g))


# ---- 6. 关节炎：两组各月 5 级评分的分布与比例优势模型的拟合（13.4 节，表 13.12） ----
if want("ch13-arth-stack"):
    d = pd.read_csv(DAT / "arthritis_long.csv")
    d["month"] = d.occ.map({1: 0, 2: 2, 3: 4, 4: 6})
    alpha = np.array([-3.1902, -1.2042, 0.5736, 2.4770]); b1, b2, b3 = 0.0714, 0.2481, 0.2354   # 表 13.12
    cats = ["非常好", "好", "一般", "差", "非常差"]
    cc = ["#0072B2", "#56B4E9", "#E8E8E8", "#E69F00", "#D55E00"]
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.7), sharey=True)
    tt = np.linspace(0, 6, 200)
    for ax, g, name in [(axes[0], 0, "安慰剂"), (axes[1], 1, "auranofin")]:
        sub = d[d.trt == g]
        for mth in (0, 2, 4, 6):
            pr = sub[sub.month == mth].y.value_counts(normalize=True).reindex(range(1, 6), fill_value=0).values
            bottom = 0
            for k in range(5):
                ax.bar(mth, pr[k], bottom=bottom, width=1.1, color=cc[k], edgecolor="white", lw=0.5,
                       label=cats[k] if (g == 0 and mth == 0) else None)
                bottom += pr[k]
        for k in range(4):
            Fk = 1 / (1 + np.exp(-(alpha[k] + b1 * g + (b2 + b3 * g) * np.sqrt(tt))))
            ax.plot(tt, Fk, color=sp.INK, lw=1.1, label="模型拟合的 $\\Pr(Y\\leq k)$" if (g == 0 and k == 0) else None)
        ax.set_title(name, fontsize=8.5); ax.set_xticks([0, 2, 4, 6]); ax.set_xlabel("月"); ax.set_xlim(-0.9, 6.9)
        n0, n6 = (sub.month == 0).sum(), (sub.month == 6).sum(); ax.text(6.85, 1.015, f"n = {n0} → {n6}", ha="right", fontsize=6.5, color=sp.INK2)
    axes[0].set_ylabel("累积比例"); axes[0].set_ylim(0, 1.05)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.6, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1)); sp.save(fig, OUT / "ch13-arth-stack")
    for g in (0, 1):
        s0 = d[(d.trt == g) & (d.month == 0)].y; s6 = d[(d.trt == g) & (d.month == 6)].y
        print("ch13-arth-stack: trt", g, "Pr(Y<=2) month0", round((s0 <= 2).mean(), 3), "month6", round((s6 <= 2).mean(), 3))
