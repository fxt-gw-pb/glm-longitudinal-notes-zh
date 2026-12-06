"""第 9 章补充图。先运行 ch9_check.R 和 ch9_supfig_data.R，再运行：python3 code/supfig_ch9.py"""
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
DAT = HERE / "code" / "ch9_data"
vc = pd.read_csv(DAT / "varcomp.csv")


def comp(model, grp, v1, v2=None):
    r = vc[(vc.model == model) & (vc.grp == grp) & (vc.var1.fillna("") == (v1 or "")) &
           (vc.var2.fillna("") == (v2 or ""))]
    return float(r.vcov.iloc[0]) if len(r) else np.nan


# 1. 方差分量随模型变化（9.5–9.6 节）：伪 R² 比较的就是这些柱子
models = ["A", "B", "C", "D", "F0"]
labels = ["模型 A\n无条件均值", "模型 B\n无条件增长", "模型 C\n+特许学校", "模型 D\n+免费午餐", "模型 F0\n最终模型"]
sig2 = [comp(m, "Residual", None) for m in models]
su2 = [comp(m, "schoolid", "(Intercept)") for m in models]
sv2 = [comp(m, "schoolid", "year08") for m in models]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1.65, 1]})
x = np.arange(len(models)); w = 0.38
a1.bar(x - w / 2, sig2, w, color=sp.SKY, label=r"第 1 层：$\sigma^2$（同一学校内逐年的波动）")
a1.bar(x + w / 2, su2, w, color=sp.BLUE, label=r"第 2 层：$\sigma_u^2$（学校之间截距的差异）")
for i in range(len(models)):
    a1.text(x[i] - w / 2, sig2[i] + 0.8, f"{sig2[i]:.1f}", ha="center", fontsize=7)
    a1.text(x[i] + w / 2, su2[i] + 0.8, f"{su2[i]:.1f}", ha="center", fontsize=7)
a1.set_xticks(x, labels, fontsize=7.2); a1.set_ylabel("方差估计"); a1.set_ylim(0, 64)
a1.legend(fontsize=7, loc="upper right")
a1.annotate("", (1 - w / 2, sig2[1] + 3.2), (0 - w / 2, sig2[0] + 3.2),
            arrowprops=dict(arrowstyle="->", color=sp.VERMILLION, lw=0.8, connectionstyle="arc3,rad=-0.35"))
a1.text(0.5 - w / 2, sig2[0] + 10.5, f"降 {100 * (sig2[0] - sig2[1]) / sig2[0]:.0f}%", ha="center", fontsize=7, color=sp.VERMILLION)
a1.annotate("", (3 + w / 2, su2[3] + 3.2), (2 + w / 2, su2[2] + 3.2),
            arrowprops=dict(arrowstyle="->", color=sp.VERMILLION, lw=0.8, connectionstyle="arc3,rad=-0.3"))
a1.text(2.5 + w / 2, su2[2] + 5.2, f"降 {100 * (su2[2] - su2[3]) / su2[2]:.0f}%", ha="center", fontsize=7, color=sp.VERMILLION)
a1.set_title("（a）组内与组间方差", fontweight="normal")
xm = np.arange(1, 4)
a2.bar(xm, sv2[1:4], 0.55, color=sp.ORANGE)
for i, v in zip(xm, sv2[1:4]): a2.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=7)
a2.set_xticks(xm, labels[1:4], fontsize=7.2); a2.set_ylim(0, 0.2)
a2.set_ylabel(r"$\sigma_v^2$（学校之间年增长率的差异）")
a2.set_title("（b）斜率方差：加入协变量后反而变大", fontweight="normal")
fig.tight_layout(); sp.save(fig, OUT / "ch9-varcomp")

# 2. 向总体收缩（9.5.2 节，模型 B）：每校 OLS 直线 vs 多层模型的经验 Bayes 估计
sh = pd.read_csv(DAT / "shrink.csv")
fe_int, fe_rate = 651.4077, 1.2650          # 模型 B 的固定效应（ch9_check.out）
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
for ax, o, e, fe, lab, lim in [(axs[0], "ols_int", "eb_int", fe_int, "截距（2008 年成绩）", (624, 670)),
                               (axs[1], "ols_rate", "eb_rate", fe_rate, "斜率（每年变化）", (-9, 12))]:
    for n, c, m, nm in [(3, sp.BLUE, "o", "3 年数据齐全"), (2, sp.VERMILLION, "^", "只有 2 年数据")]:
        d = sh[sh.n == n]
        ax.scatter(d[o], d[e], s=7 if n == 3 else 11, color=c, marker=m, alpha=0.55 if n == 3 else 0.9,
                   lw=0, label=f"{nm}（{len(d)} 所）")
    ax.plot(lim, lim, color=sp.INK2, lw=0.8, ls="--")
    ax.axhline(fe, color=sp.GREEN, lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(f"各校单独做 OLS 的{lab}"); ax.set_ylabel(f"模型 B 给出的{lab}")
axs[0].text(626, 667, "虚线：两种估计相等", fontsize=7, color=sp.INK2)
axs[1].text(-8.5, fe_rate + 0.6, f"绿线：总体平均斜率 {fe_rate:.2f}", fontsize=7, color=sp.GREEN)
axs[0].set_title("（a）截距：基本贴着虚线", fontweight="normal")
axs[1].set_title("（b）斜率：被强烈拉向总平均", fontweight="normal")
axs[1].legend(fontsize=7, loc="lower right")
fig.tight_layout(); sp.save(fig, OUT / "ch9-shrink")
print("OLS 斜率 SD", sh.ols_rate.std(), "EB 斜率 SD", sh.eb_rate.std())

# 3. 模型 C 隐含的 Var(Y_ij) 拆成四项，及其抛物线（9.7.1 节）。不画样本方差：习题 18 要读者自己比较
s2, su, sv, suv = (comp("C", "Residual", None), comp("C", "schoolid", "(Intercept)"),
                   comp("C", "schoolid", "year08"), comp("C", "schoolid", "(Intercept)", "year08"))
T = np.arange(3)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1, 1.25]})
parts = [(np.full(3, su), sp.BLUE, r"$\sigma_u^2$（截距）"), (np.full(3, s2), sp.SKY, r"$\sigma^2$（第 1 层）"),
         (2 * T * suv, sp.VERMILLION, r"$2t\sigma_{uv}$（截距与斜率的协方差）"), (T ** 2 * sv, sp.ORANGE, r"$t^2\sigma_v^2$（斜率）")]
bottom = np.zeros(3)
for v, c, lab in parts:
    a1.bar(T, v, 0.55, bottom=bottom, color=c, label=lab); bottom += v
for k in T: a1.text(k, bottom[k] + 0.8, f"{bottom[k]:.2f}", ha="center", fontsize=7)
a1.set_xticks(T, ["2008\n($t=0$)", "2009\n($t=1$)", "2010\n($t=2$)"]); a1.set_ylim(0, 66); a1.set_ylabel(r"$\widehat{Var}(Y_{ij})$")
a1.legend(fontsize=6.6, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.2)
a1.set_title("（a）三年方差各由哪几项组成", fontweight="normal")
t = np.linspace(-17, 2.5, 300); vt = s2 + su + 2 * t * suv + t ** 2 * sv
tmin = -suv / sv
a2.plot(t, vt, color=sp.BLUE)
a2.axvspan(0, 2, color=sp.ORANGE, alpha=0.18, lw=0)
a2.plot(T, s2 + su + 2 * T * suv + T ** 2 * sv, "o", color=sp.BLUE, ms=4)
a2.plot(tmin, s2 + su + 2 * tmin * suv + tmin ** 2 * sv, "o", color=sp.VERMILLION, ms=5)
a2.annotate(f"最小值：$t={tmin:.1f}$，约 1994 年", (tmin, s2 + su - suv ** 2 / sv), xytext=(-16.5, 40),
            fontsize=7, color=sp.VERMILLION, arrowprops=dict(arrowstyle="->", color=sp.VERMILLION, lw=0.7))
a2.text(-0.2, 57, "观测期\n2008–2010", ha="right", fontsize=7, color=sp.INK2)
yrs = [1992, 1996, 2000, 2004, 2008]
a2.set_xticks([y - 2008 for y in yrs], [str(y) for y in yrs]); a2.set_ylim(15, 62)
a2.set_xlabel("年份"); a2.set_ylabel(r"$\widehat{Var}(Y_{ij})$")
a2.set_title("（b）模型隐含的方差是年份的二次函数", fontweight="normal")
fig.tight_layout(); sp.save(fig, OUT / "ch9-varfun")

# 4. 模型 F 的固定效应画成增长曲线（9.6.3 节）：一次只变一个协变量，其余取中位数，urban 取 1
fe = dict(int=661.01042, charter=-3.22286, urban=-1.11383, free=-0.15281, sped=-0.11770, yr=2.14430,
          ch_yr=1.03087, ur_yr=-0.52749, sp_yr=-0.04674)            # 原书模型 F 输出（R 复算一致）
wide = pd.read_csv(DAT / "long.csv").drop_duplicates("schoolid")
w0 = pd.read_csv(HERE.parent / "src/2_Roback/_repo/data/chart_wide_condense.csv")
free_q = np.percentile(w0.schPctfree * 100, [10, 50, 90]); sped_q = np.percentile(w0.schPctsped * 100, [10, 50, 90])


def yhat(t, charter=0, urban=1, free=free_q[1], sped=sped_q[1]):
    return (fe["int"] + fe["charter"] * charter + fe["urban"] * urban + fe["free"] * free + fe["sped"] * sped +
            (fe["yr"] + fe["ch_yr"] * charter + fe["ur_yr"] * urban + fe["sp_yr"] * sped) * t)


t = np.array([0, 2])
fig, axs = plt.subplots(1, 4, figsize=(6.8, 2.5), sharey=True)
panels = [("（a）学校类型：追赶", "charter", [(0, "非特许"), (1, "特许")]),
          ("（b）城乡：差距拉大", "urban", [(0, "乡村"), (1, "城市")]),
          ("（c）免费午餐比例：平行", "free", [(free_q[0], f"{free_q[0]:.0f}%"), (free_q[1], f"{free_q[1]:.0f}%"), (free_q[2], f"{free_q[2]:.0f}%")]),
          ("（d）特殊教育比例：拉大", "sped", [(sped_q[0], f"{sped_q[0]:.1f}%"), (sped_q[1], f"{sped_q[1]:.1f}%"), (sped_q[2], f"{sped_q[2]:.1f}%")])]
for ax, (ttl, var, levels) in zip(axs, panels):
    cols = [sp.BLUE, sp.VERMILLION] if len(levels) == 2 else sp.ordinal(3, light=0.75, dark=0.15)
    for (val, lab), c in zip(levels, cols):
        y = yhat(t, **{var: val}); ax.plot(t, y, "-o", color=c, ms=3)
        ax.text(2.15, y[1], lab, color=c, fontsize=6.6, va="center")
    ax.set_xticks([0, 2], ["2008", "2010"]); ax.set_xlim(-0.3, 3.3 if len(levels) == 2 else 2.9)
    ax.set_title(ttl, fontweight="normal", fontsize=7.6)
axs[0].set_ylabel("模型 F 预测的平均数学成绩")
fig.tight_layout(w_pad=0.6); sp.save(fig, OUT / "ch9-modelF")
print("FRL 分位数", free_q, "SPED 分位数", sped_q)

# 5. 参数自助法：三种零分布给出的 P 值（9.6.4 节）
from scipy import stats
nl = pd.read_csv(DAT / "nullLRT.csv").nullLRT.values
x = np.linspace(0, 8, 400); obs = 0.3376
emp = np.array([(nl >= v).mean() for v in x])
chi2 = stats.chi2.sf(x, 2); mix = 0.5 * stats.chi2.sf(x, 1) + 0.5 * stats.chi2.sf(x, 2)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
a1.step(x, emp, where="post", color=sp.INK, lw=1.3, label="参数自助法（1000 次）")
a1.plot(x, chi2, color=sp.BLUE, ls="--", label=r"$\chi^2_2$")
a1.plot(x, mix, color=sp.GREEN, ls=":", lw=1.6, label=r"$0.5\chi^2_1+0.5\chi^2_2$（边界理论）")
a1.axvline(obs, color=sp.VERMILLION, lw=0.9)
a1.set_xlabel("似然比检验统计量的取值 $x$"); a1.set_ylabel(r"$P(\mathrm{LRT}\geq x)$"); a1.set_ylim(0, 1.02)
a1.legend(fontsize=6.8); a1.set_title("（a）右尾概率曲线", fontweight="normal")
pv = [(nl >= obs).mean(), stats.chi2.sf(obs, 2), 0.5 * stats.chi2.sf(obs, 1) + 0.5 * stats.chi2.sf(obs, 2)]
names = ["自助法", r"$\chi^2_2$", "混合卡方"]
a2.barh(range(3), pv, color=[sp.INK2, sp.BLUE, sp.GREEN], height=0.55)
for k, v in enumerate(pv): a2.text(v + 0.02, k, f"{v:.3f}", va="center", fontsize=7.5)
a2.set_yticks(range(3), names); a2.invert_yaxis(); a2.set_xlim(0, 1.05)
a2.set_xlabel(f"观测值 {obs} 对应的 P 值"); a2.set_title("（b）同一个 LRT 的三种 P 值", fontweight="normal")
fig.tight_layout(); sp.save(fig, OUT / "ch9-boot-tail")
print("P 值", np.round(pv, 3), "零分布中 LRT<0.01 的比例", (nl < 0.01).mean())
print("done")
