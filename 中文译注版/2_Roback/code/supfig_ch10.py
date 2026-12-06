"""第 10 章补充图。先运行 ch10_check.R（导出 code/ch10_data/），再运行：python3 code/supfig_ch10.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import sci_palette as sp
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

sp.apply(font_size=8.5)
OUT = HERE / "figures" / "sup"
DAT = HERE / "code" / "ch10_data"
vc = pd.read_csv(DAT / "varcomp.csv")
lead = pd.read_csv(DAT / "leaddata.csv")


def comp(model, grp, v1, v2=None):
    r = vc[(vc.model == model) & (vc.grp == grp) & (vc.var1.fillna("") == (v1 or "")) &
           (vc.var2.fillna("") == (v2 or ""))]
    return float(r.vcov.iloc[0])


def fmt(x, d=3):
    return f"{x:.{d}f}".replace("-", "−") if False else f"{x:.{d}f}"


# 1. 模型 A：三层方差分解与两种相关（10.4.1 节）
s2, su2, st2 = comp("A", "Residual", None), comp("A", "plant", "(Intercept)"), comp("A", "pot", "(Intercept)")
tot = s2 + su2 + st2
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.35), gridspec_kw={"width_ratios": [1.5, 1]})
left = 0
segs = [(st2, sp.ORANGE, "第 3 层：盆间", r"$\hat\sigma^2_{\tilde u}$"),
        (su2, sp.BLUE, "第 2 层：同盆株间", r"$\hat\sigma^2_u$"),
        (s2, sp.SKY, "第 1 层：同株不同时间", r"$\hat\sigma^2$")]
for k, (v, c, nm, sym) in enumerate(segs):
    a1.barh(0, v, left=left, color=c, height=0.5, edgecolor="white")
    txt = f"{nm}\n{sym} = {v:.3f}\n（{100 * v / tot:.1f}%）"
    if k == 0:
        a1.annotate(txt, (left + v / 2, 0.25), xytext=(0.0, 0.95), fontsize=7, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=sp.INK2, lw=0.6))
    else:
        a1.text(left + v / 2, 0, txt, ha="center", va="center", fontsize=7, color="white" if k == 1 else sp.INK)
    left += v
a1.set_xlim(0, tot); a1.set_ylim(-0.4, 1.35); a1.set_yticks([])
a1.set_xlabel(f"身高的总方差 = {tot:.3f}")
a1.set_title("（a）总方差拆到三层", fontweight="normal")
for s in ["left", "right", "top"]: a1.spines[s].set_visible(False)
pairs = [("同一株、不同时间", (su2 + st2) / tot, sp.BLUE, r"$(\sigma^2_u+\sigma^2_{\tilde u})/$总方差"),
         ("同一盆、不同株", st2 / tot, sp.ORANGE, r"$\sigma^2_{\tilde u}/$总方差"),
         ("不同盆", 0.0, sp.CONTEXT, "模型假定独立")]
for i, (nm, r, c, f) in enumerate(pairs):
    a2.barh(-i, r, color=c, height=0.55)
    a2.text(max(r, 0) + 0.01, -i, f"{r:.3f}   {f}", va="center", fontsize=6.8)
a2.set_yticks([0, -1, -2], [p[0] for p in pairs], fontsize=7.4)
a2.set_xlim(0, 0.62); a2.set_xlabel("两个观测之间的相关系数")
a2.set_title("（b）两个身高观测的相关", fontweight="normal")
fig.tight_layout(); sp.save(fig, OUT / "ch10-varpart")

# 2. 模型 B：三层直线叠在一起（10.4.2 节）
feB = pd.read_csv(DAT / "feB.csv").set_index("term").est
rpot = pd.read_csv(DAT / "reB_pot.csv").rename(columns={"(Intercept)": "u", "time13": "v"})
rpl = pd.read_csv(DAT / "reB_plant.csv").rename(columns={"(Intercept)": "u", "time13": "v"})
pl2pot = lead.drop_duplicates("plant").set_index("plant").pot
rpl["pot"] = rpl.id.map(pl2pot)
t = np.linspace(0, 15, 50)
a0, b0 = feB["(Intercept)"], feB["time13"]
npl = lead.dropna(subset=["hgt"]).groupby("pot").plant.nunique()
cand = rpot[rpot.id.isin(npl[npl >= 5].index)].copy()
cand["end"] = cand.u + 15 * cand.v
hi = int(cand.sort_values("end").id.iloc[-1]); lo = int(cand.sort_values("end").id.iloc[0])
fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.5), sharey=True)
ax = axs[0]
for _, r in rpot.iterrows():
    ax.plot(t + 13, a0 + r.u + (b0 + r.v) * t, color=sp.LIGHT, lw=0.7)
for pid, c in [(hi, sp.BLUE), (lo, sp.VERMILLION)]:
    r = rpot[rpot.id == pid].iloc[0]
    ax.plot(t + 13, a0 + r.u + (b0 + r.v) * t, color=c, lw=1.4, label=f"盆 {pid}")
ax.plot(t + 13, a0 + b0 * t, color=sp.INK, lw=2, label="总体平均")
ax.set_title("（a）32 个盆的直线", fontweight="normal"); ax.legend(fontsize=6.8, loc="upper left")
ax.set_ylabel("株高（mm）")
for ax, pid, c in [(axs[1], hi, sp.BLUE), (axs[2], lo, sp.VERMILLION)]:
    rp = rpot[rpot.id == pid].iloc[0]
    ax.plot(t + 13, a0 + b0 * t, color=sp.INK, lw=1, ls="--")
    for _, r in rpl[rpl.pot == pid].iterrows():
        d = lead[(lead.plant == r.id)].dropna(subset=["hgt"])
        ln, = ax.plot(t + 13, a0 + rp.u + r.u + (b0 + rp.v + r.v) * t, lw=0.8, color=c, alpha=0.55)
        ax.plot(d.time, d.hgt, "o", ms=2.3, color=c, alpha=0.75)
    ax.plot(t + 13, a0 + rp.u + (b0 + rp.v) * t, color=c, lw=2.2)
    ax.set_title(f"（{'b' if pid == hi else 'c'}）盆 {pid} 里的各株", fontweight="normal")
for ax in axs:
    ax.set_xticks([13, 18, 23, 28]); ax.set_xlabel("播种后天数")
fig.tight_layout(); sp.save(fig, OUT / "ch10-threelines")
print("模型 B 示例盆", hi, lo, "株数", npl[hi], npl[lo])

# 3. 边界约束：模型 C 第 3 层相关估计为 -1（10.5 节）
def ell(ax, G, color, k=np.sqrt(5.991)):
    """N(0, G) 的 95% 等高线：x = k L (cos t, sin t)，L 为 G 的 Cholesky 因子（G 奇异时用特征分解）。"""
    w, V = np.linalg.eigh(G)
    L = V @ np.diag(np.sqrt(np.clip(w, 0, None)))
    th = np.linspace(0, 2 * np.pi, 200)
    xy = k * L @ np.vstack([np.cos(th), np.sin(th)])
    ax.plot(xy[0], xy[1], color=color, lw=1, ls="--")

fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.6), sharex=True, sharey=True)
for ax, m, f, ttl in [(axs[0], "B", "reB_pot.csv", "（a）模型 B：$\\hat\\rho_{\\tilde u\\tilde v}=-0.61$"),
                      (axs[1], "C", "reC_pot.csv", "（b）模型 C：$\\hat\\rho_{\\tilde u\\tilde v}=-1$"),
                      (axs[2], "C1", "reC0_pot.csv", "（c）模型 C.1：去掉 $\\tilde v_i$")]:
    r = pd.read_csv(DAT / f)
    if "time13" not in r: r["time13"] = 0.0
    su = comp(m, "pot", "(Intercept)")
    sv = comp(m, "pot", "time13") if m != "C1" else 0.0
    suv = comp(m, "pot", "(Intercept)", "time13") if m != "C1" else 0.0   # as.data.frame(VarCorr) 的 vcov 列已是协方差
    G = np.array([[su, suv], [suv, sv]])
    ax.axhline(0, color=sp.GRID, lw=0.6); ax.axvline(0, color=sp.GRID, lw=0.6)
    ell(ax, G, sp.INK2)
    col = {"B": sp.BLUE, "C": sp.VERMILLION, "C1": sp.GREEN}[m]
    ax.plot(r["(Intercept)"], r["time13"], "o", ms=3, color=col, alpha=0.8)
    ax.set_title(ttl, fontweight="normal", fontsize=8)
    ax.set_xlabel(r"盆的截距偏差 $\tilde u_i$（mm）", fontsize=7.5)
    ax.text(0.97, 0.95, rf"$\hat\sigma_{{\tilde u}}={np.sqrt(su):.3f}$" + "\n" + rf"$\hat\sigma_{{\tilde v}}={np.sqrt(sv):.4f}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.8)
axs[0].set_ylabel(r"盆的斜率偏差 $\tilde v_i$（mm/天）")
axs[1].text(0.03, 0.05, "32 个点落在一条直线上：\n椭圆压扁成线段", transform=axs[1].transAxes, fontsize=6.8, color=sp.INK2)
axs[2].text(0.03, 0.05, "斜率偏差全部定为 0：\n只剩截距方向的变异", transform=axs[2].transAxes, fontsize=6.8, color=sp.INK2)
fig.tight_layout(); sp.save(fig, OUT / "ch10-boundary")
rc = pd.read_csv(DAT / "reC_pot.csv")
print("模型 C 盆 BLUP 相关", np.corrcoef(rc["(Intercept)"], rc["time13"])[0, 1])

# 4. 10.9 节：同一盆两株植物的 8×8 相关矩阵（模型 B 与去掉 v~ 后）
cv = pd.read_csv(DAT / "covB.csv")
def block(V, Vb):
    V, Vb = V.reshape(4, 4, order="F"), Vb.reshape(4, 4, order="F")
    M = np.block([[V, Vb], [Vb.T, V]])
    s = np.sqrt(np.diag(M)); return M / np.outer(s, s)
fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.25))
lab = [f"{d}" for d in (13, 18, 23, 28)] * 2
for ax, (a, b), ttl in [(axs[0], ("V", "Vb"), "（a）模型 B"),
                        (axs[1], ("V0", "Vb0"), r"（b）令 $\sigma^2_{\tilde v}=\sigma_{\tilde u\tilde v}=0$")]:
    R = block(cv[a].values, cv[b].values)
    im = ax.imshow(R, cmap=sp.DIVERGING, vmin=-1, vmax=1); ax.grid(False)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{R[i, j] + 0.0:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=5.6,
                    color="white" if abs(R[i, j]) > 0.6 else sp.INK)
    ax.axhline(3.5, color=sp.INK, lw=0.8); ax.axvline(3.5, color=sp.INK, lw=0.8)
    ax.set_xticks(range(8), lab, fontsize=6.5); ax.set_yticks(range(8), lab, fontsize=6.5)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(ttl, fontweight="normal", fontsize=8.5, pad=16)
    ax.text(1.5, -0.75, "株 $j$", ha="center", fontsize=7); ax.text(5.5, -0.75, "株 $j'$", ha="center", fontsize=7)
    ax.text(-1.45, 1.5, "株 $j$", va="center", rotation=90, fontsize=7)
    ax.text(-1.45, 5.5, "株 $j'$", va="center", rotation=90, fontsize=7)
    ax.set_xlabel("测量日（播种后天数）", fontsize=7)
fig.tight_layout(); sp.save(fig, OUT / "ch10-corrblock")

# 5. 模型 F：四种处理组合的生长率（10.8 节）
feF = pd.read_csv(DAT / "feF.csv").set_index("term").est
b0, b1, b2, b3 = feF["time13"], feF["time13:strl"], feF["time13:rem"], feF["time13:strl:rem"]
rate = {("其他", 0): b0, ("其他", 1): b0 + b1, ("残存", 0): b0 + b2, ("残存", 1): b0 + b1 + b2 + b3}
fig, ax = plt.subplots(figsize=(4.2, 2.8))
xs = [0, 1]
for s, c, nm in [(0, sp.BLUE, "未灭菌"), (1, sp.VERMILLION, "灭菌")]:
    ys = [rate[("其他", s)], rate[("残存", s)]]
    ax.plot(xs, ys, "o-", color=c, lw=1.4, ms=5, label=nm)
    for x, y in zip(xs, ys):
        ax.text(x + (-0.07 if x == 0 else 0.07), y, f"{y:.3f}", ha="right" if x == 0 else "left", va="center", fontsize=7.2, color=c)
for x, key, xa in [(0, "其他", 0.2), (1, "残存", 1.3)]:
    lo_, hi_ = rate[(key, 0)], rate[(key, 1)]
    ax.annotate("", (xa, hi_), (xa, lo_), arrowprops=dict(arrowstyle="<->", color=sp.INK2, lw=0.7))
    ax.text(xa + 0.04, (lo_ + hi_) / 2, f"灭菌\n+{hi_ - lo_:.3f}", ha="left", va="center", fontsize=6.8, color=sp.INK2)
ax.set_xticks(xs, ["重建草原或耕地土壤\n（rem = 0）", "残存草原土壤\n（rem = 1）"])
ax.set_xlim(-0.55, 1.65); ax.set_ylim(0.06, 0.165)
ax.set_ylabel("平均生长速率（mm/天）"); ax.legend(fontsize=7, loc="upper center", ncol=2, frameon=False)
fig.tight_layout(); sp.save(fig, OUT / "ch10-rates")
print("生长率", {k: round(v, 4) for k, v in rate.items()})

# 6. 10.6 节：模型 C 的 500 次参数自助拟合中，花盆层的两个参数撞到边界
bt = pd.read_csv(DAT / "bootC.csv")
sv_b = bt["pot|time13|NA"].values; rho_b = bt["pot|(Intercept)|time13"].values
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1.35, 1]})
wall = (np.abs(rho_b) > 0.999) | (sv_b < 1e-4)
undef = np.isnan(rho_b)
inner = ~wall & ~undef
onwall = (np.abs(rho_b) > 0.999) & ~undef
a1.scatter(sv_b[inner], rho_b[inner], s=6, color=sp.BLUE, alpha=0.5, lw=0, label="不在边界上")
a1.scatter(sv_b[onwall], rho_b[onwall], s=7, color=sp.ORANGE, alpha=0.8, lw=0, label=rf"$|\hat\rho|=1$（{onwall.sum()} 次）")
a1.scatter(sv_b[undef], np.zeros(undef.sum()), s=14, marker="x", color=sp.PURPLE, lw=0.8,
           label=rf"$\hat\sigma_{{\tilde u}}=0$，相关无定义（{undef.sum()} 次）")
a1.plot([0.0115], [-1.0], marker="*", ms=10, color=sp.VERMILLION, mec="white", mew=0.5, ls="none", label="原数据的估计")
for y in (-1, 1): a1.axhline(y, color=sp.CONTEXT, lw=0.7, ls="--")
a1.axvline(0, color=sp.CONTEXT, lw=0.7, ls="--")
a1.set_xlabel(r"自助样本中的 $\hat\sigma_{\tilde v}$"); a1.set_ylabel(r"自助样本中的 $\hat\rho_{\tilde u\tilde v}$")
a1.set_ylim(-1.12, 1.12); a1.legend(fontsize=6.3, loc="upper right", bbox_to_anchor=(1.0, 0.93), frameon=True, framealpha=0.95, edgecolor=sp.GRID)
a1.set_title("（a）500 次重新拟合模型 C", fontweight="normal")
a2.hist(rho_b[~np.isnan(rho_b)], bins=np.linspace(-1, 1, 21), color=sp.BLUE, edgecolor="white")
a2.set_xlabel(r"$\hat\rho_{\tilde u\tilde v}$"); a2.set_ylabel("次数")
lo, hi = np.nanquantile(rho_b, [0.025, 0.975])
a2.set_title(f"（b）2.5% 与 97.5% 分位数：{lo:.2f}，{hi:.2f}", fontweight="normal", fontsize=8)
fig.tight_layout(); sp.save(fig, OUT / "ch10-bootwall")
print("自助：边界比例", round(wall.mean(), 3), "；|rho|>0.999", round(np.mean(np.abs(rho_b) > 0.999), 3),
      "；rho 缺失", int(np.isnan(rho_b).sum()), "；sv<1e-4", int((sv_b < 1e-4).sum()), "；rho 分位数", round(lo, 3), round(hi, 3))
