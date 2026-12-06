"""第 11 章补充图。先运行 ch11_check.R 和 ch11_sim.R（导出 code/ch11_data/），再在 2_Roback 目录下运行：
python3 code/supfig_ch11.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.stats import chi2

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DAT = HERE / "code" / "ch11_data"

# 1. 交叉结构：哪些主队与哪些客队交过手（11.5 节）。只用于排序的聚类会把三个联盟分开
pr = pd.read_csv(DAT / "pairs.csv").pivot(index="home", columns="visitor", values="Freq")
teams = sorted(set(pr.index) | set(pr.columns))
M = pr.reindex(index=teams, columns=teams).fillna(0).to_numpy()
S = M + M.T                                     # 两队之间的比赛场数（不分主客）
order = leaves_list(linkage(1.0 / (1.0 + S), method="average"))
Mo = M[np.ix_(order, order)]
names = [teams[i] for i in order]
fig, a1 = plt.subplots(figsize=(4.9, 4.3))
cmap = ListedColormap(["white", sp.SKY, sp.BLUE])
a1.imshow(Mo, cmap=cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3), interpolation="nearest")
a1.set_xticks(range(len(names)), names, rotation=90, fontsize=5)
a1.set_yticks(range(len(names)), names, fontsize=5)
a1.set_xlabel("客队 $g$"); a1.set_ylabel("主队 $h$"); a1.grid(False); a1.tick_params(length=0)
for k, lab in [(1, "交手 1 场"), (2, "交手 2 场")]:
    a1.plot([], [], "s", color=cmap(k), label=lab)
a1.legend(loc="lower left", fontsize=7, handletextpad=0.3)
# 按聚类顺序找出三个对角块（同一联盟内才交手）
blk, start = [], 0
for i in range(1, len(names) + 1):
    if i == len(names) or S[np.ix_(order[start:i], order[i:i + 1])].sum() == 0 and \
            S[np.ix_(order[i:], order[start:i])].sum() == 0:
        blk.append((start, i)); start = i
conf = {"SYR": "Big East", "DUKE": "ACC", "PUR": "Big Ten"}
for s0, s1 in blk:
    a1.add_patch(plt.Rectangle((s0 - 0.5, s0 - 0.5), s1 - s0, s1 - s0, fill=False, ec=sp.INK2, lw=0.8))
    nm = next(conf[t] for t in names[s0:s1] if t in conf)
    a1.text(s1 + 0.3, s0 + (s1 - s0) / 2, f"{nm}\n{s1 - s0} 队", fontsize=7.2, va="center", color=sp.INK)
fig.tight_layout(); sp.save(fig, OUT / "ch11-crossdesign")
ng_home, ng_vis = M.sum(1), M.sum(0)
opp = (S > 0).sum(1)
print("块", [(names[a], b - a) for a, b in blk], "每队主场", ng_home.min(), ng_home.max(), "客场", ng_vis.min(),
      ng_vis.max(), "对手", opp.min(), opp.max(), "交手 2 场的组合", int((M == 2).sum()))

# 2. 截距方差的拆分：模型 A3 与模型 F；并放到潜变量尺度上（11.6–11.7 节）
vc = pd.read_csv(DAT / "varcomp.csv")
L1 = np.pi ** 2 / 3
grp = [("game", "比赛 $\\sigma_u^2$", sp.BLUE), ("hometeam", "主队 $\\sigma_v^2$", sp.ORANGE),
       ("visitor", "客队 $\\sigma_w^2$", sp.GREEN)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.7, 2.2), gridspec_kw={"width_ratios": [1, 1]})
for row, m in enumerate(["A3", "F"]):
    v = vc[vc.model == m].set_index("grp").vcov
    tot, left = v.sum(), 0.0
    for g, lab, c in grp:
        a1.barh(row, v[g] / tot, left=left, color=c, height=0.55, edgecolor="white",
                label=lab if row == 0 else None)
        big = v[g] / tot > 0.12
        a1.text(left + v[g] / tot / 2, row, f"{100 * v[g] / tot:.1f}%" + (f"\n({v[g]:.3f})" if big else ""),
                ha="center", va="center", fontsize=6.6, color="white")
        left += v[g] / tot
    left = 0.0
    for g, lab, c in grp:
        a2.barh(row, v[g] / (tot + L1), left=left, color=c, height=0.55, edgecolor="white")
        left += v[g] / (tot + L1)
    a2.barh(row, L1 / (tot + L1), left=left, color=sp.LIGHT, height=0.55, edgecolor="white",
            label="第 1 层 $\\pi^2/3$" if row == 0 else None)
    a2.text(left + 0.012, row, f"比赛＋两队合计 {100 * tot / (tot + L1):.1f}%", va="center", fontsize=7,
            color=sp.INK)
for a in (a1, a2):
    a.set_yticks([0, 1], ["模型 A3", "模型 F"]); a.invert_yaxis(); a.set_xlim(0, 1); a.grid(axis="y", visible=False)
    a.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{100 * x:.0f}%"))
a1.set_title("（a）截距方差中三个来源的占比", loc="left")
a2.set_title("（b）潜变量尺度上的总方差", loc="left")
h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07), fontsize=7.5)
fig.tight_layout(rect=(0, 0.08, 1, 1)); sp.save(fig, OUT / "ch11-varshare")

# 3. 自助法原假设分布与卡方分布的尾部概率（11.6 节）
bt = pd.read_csv(DAT / "bootnull.csv")
cmp = [("modelaVS0a11", 2, "（a）A3 对 A1（df = 2）"), ("modela3VSa11", 3, "（b）B3 对 A3（df = 3）"),
       ("modela6VSa11", 6, "（c）B6 对 A3（df = 6）")]
fig, axs = plt.subplots(1, 3, figsize=(6.7, 2.35), sharey=True)
for ax, (key, df, ttl) in zip(axs, cmp):
    d = bt[bt.cmp == key]
    x0, obs = np.sort(d.lrt.to_numpy()), d.obs.iloc[0]
    xmax = max(obs * 1.15, x0.max() * 1.05, chi2.ppf(0.995, df))
    xs = np.linspace(0, xmax, 400)
    surv = np.array([(x0 >= x).mean() for x in xs])
    ax.step(xs, surv, where="post", color=sp.BLUE)
    ax.plot(xs, chi2.sf(xs, df), color=sp.VERMILLION, ls="--")
    ax.axvline(obs, color=sp.INK, lw=0.9)
    pb, pc = (x0 >= obs).mean(), chi2.sf(obs, df)
    pbt = f"{int(round(pb * 100))}/100" if pb > 0 else "0/100"
    ax.text(0.97, 0.97, f"观测 LRT = {obs:.2f}\n自助法：{pbt}\n$\\chi^2$：$p$ = {pc:.3g}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7, color=sp.INK2,
            bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.0))
    ax.set_title(ttl, loc="left"); ax.set_xlabel("似然比检验统计量 $x$")
    ax.text(0.97, 0.45, f"恰为 0：{int((x0 < 1e-6).sum())} 个", transform=ax.transAxes, ha="right", fontsize=7,
            color=sp.BLUE)
axs[0].set_ylabel("$P(\\mathrm{LRT} \\geq x)$")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=sp.BLUE), Line2D([], [], color=sp.VERMILLION, ls="--"), Line2D([], [], color=sp.INK, lw=0.9)]
fig.legend(h, ["自助法原假设分布（100 次）", "卡方分布", "观测值"], ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.04),
           fontsize=7.5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); sp.save(fig, OUT / "ch11-boottail")

# 4. 同一支球队作主队与作客队时的随机效应（模型 F，11.8 节）
tm = pd.read_csv(DAT / "teamre.csv")
r = np.corrcoef(tm["est.home"], tm["est.vis"])[0, 1]
fig, ax = plt.subplots(figsize=(4.4, 3.4))
ax.axhline(0, color=sp.LIGHT, lw=0.8); ax.axvline(0, color=sp.LIGHT, lw=0.8)
ax.scatter(tm["est.home"], tm["est.vis"], s=16, color=sp.BLUE, zorder=3)
b = np.polyfit(tm["est.home"], tm["est.vis"], 1)
xx = np.linspace(tm["est.home"].min(), tm["est.home"].max(), 10)
ax.plot(xx, np.polyval(b, xx), color=sp.CONTEXT, lw=0.9, ls="--")
lab = set(tm.nlargest(3, "est.home").team) | set(tm.nsmallest(3, "est.home").team) | \
      set(tm.nlargest(2, "est.vis").team) | set(tm.nsmallest(2, "est.vis").team)
for _, q in tm[tm.team.isin(lab)].iterrows():
    ax.annotate(q.team, (q["est.home"], q["est.vis"]), xytext=(3, 2), textcoords="offset points", fontsize=6.5,
                color=sp.INK2)
ax.set_xlabel("作主队时的估计随机效应 $\\hat v_h$\n（越大：在其主场，犯规更常判给主队）")
ax.set_ylabel("作客队时的估计随机效应 $\\hat w_g$\n（越大：其客场比赛中，犯规更常判给主队）")
ax.text(0.03, 0.04, f"39 支球队，相关系数 r = {r:.2f}", transform=ax.transAxes, fontsize=7.5, color=sp.INK2)
fig.tight_layout(); sp.save(fig, OUT / "ch11-teamre")
print("r =", round(r, 3))

# 5. 犯规差是此前响应的累积：模拟中三种估计的分布（11.4.3 节补充）
simf = DAT / "sim.csv"
if simf.exists():
    sm = pd.read_csv(simf)
    wb = pd.read_csv(DAT / "withinbetween.csv")
    obs = {"glm": float(wb[(wb.model == "glm_0a") & (wb.term == "foul.diff")].Estimate.iloc[0]),
           "glmer": float(wb[(wb.model == "glmer_b1") & (wb.term == "foul.diff")].Estimate.iloc[0]),
           "within": float(wb[(wb.model == "glm") & (wb.term == "fd.within")].Estimate.iloc[0])}
    scen = [(0.0, 0.17, "（a）真斜率 0，比赛间方差 0.17"), (0.0, 0.0, "（b）真斜率 0，比赛间无差异"),
            (-0.285, 0.17, "（c）真斜率 -0.285，比赛间方差 0.17")]
    meth = [("glm", "单层 logistic", sp.ORANGE), ("glmer", "多层（比赛随机截距）", sp.BLUE),
            ("within", "场内偏离（减去场均值）", sp.GREEN)]
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.45), sharey=True)
    for ax, (bt_, s2, ttl) in zip(axs, scen):
        d = sm[(np.isclose(sm.beta, bt_)) & (np.isclose(sm.s2, s2))]
        for k, (m, lab, c) in enumerate(meth):
            y = d[m].to_numpy()
            ax.scatter(y, k + np.random.default_rng(k).uniform(-0.18, 0.18, len(y)), s=5, color=c, alpha=0.55,
                       lw=0)
            ax.plot([y.mean()] * 2, [k - 0.3, k + 0.3], color=c, lw=1.8)
        ax.axvline(bt_, color=sp.INK, lw=0.9, ls="--")
        if bt_ < 0:
            for k, (m, _, c) in enumerate(meth):
                ax.plot(obs[m], k, "D", mfc="white", mec=sp.INK, ms=5, mew=1.0, zorder=5,
                        label="实际数据的估计" if k == 0 else None)
            ax.legend(loc="lower right", fontsize=6.8, handletextpad=0.2, borderaxespad=0.2)
        ax.set_title(ttl, loc="left", fontsize=8); ax.set_xlabel("犯规差斜率的估计值")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(range(3), [lab for _, lab, _ in meth]); axs[0].invert_yaxis()
    fig.tight_layout(); sp.save(fig, OUT / "ch11-fdbias")
    for (bt_, s2, _) in scen:
        d = sm[(np.isclose(sm.beta, bt_)) & (np.isclose(sm.s2, s2))]
        print(bt_, s2, d[["glm", "glmer", "within", "between"]].mean().round(3).to_dict())
    print("实际数据：", obs)
