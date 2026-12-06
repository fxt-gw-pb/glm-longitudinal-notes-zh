"""第 8–9 章补充图。运行：python3 code/supfig_ch89.py（在任意目录均可）
估计值来自 code/ch89_check.R 的复算结果（与书一致）。"""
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
C = sp.CATEGORICAL
CAT = ["不重要/不太重要", "重要", "非常重要"]
expit = lambda t: 1 / (1 + np.exp(-t))

# ---- 表 8.1：行 = 女 18–23, 24–40, >40, 男 18–23, 24–40, >40；列 = 类别 1,2,3 ----
Y = np.array([[26, 12, 7], [9, 21, 15], [5, 14, 41], [40, 17, 8], [17, 15, 12], [8, 15, 18]], float)
n = Y.sum(1)
GROUPS = ["女\n18–23", "女\n24–40", "女\n>40", "男\n18–23", "男\n24–40", "男\n>40"]
men = np.array([0, 0, 0, 1, 1, 1]); a24 = np.array([0, 1, 0, 0, 1, 0]); a40 = np.array([0, 0, 1, 0, 0, 1])

# ================= 图 A：名义 logistic 模型 (8.12) =================
B812 = {2: (-0.5019, -0.3890, 0.8304), 3: (-1.0923, -0.8130, 1.5214)}  # 常数, 男, 年龄组得分


def probs812(sex, a):
    l2 = B812[2][0] + B812[2][1] * sex + B812[2][2] * a
    l3 = B812[3][0] + B812[3][1] * sex + B812[3][2] * a
    den = 1 + np.exp(l2) + np.exp(l3)
    return 1 / den, np.exp(l2) / den, np.exp(l3) / den, l2, l3


fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
aa = np.linspace(0, 2, 101); ag = np.arange(3)
for sex, ls, mk, lab in [(0, "-", "o", "女"), (1, "--", "s", "男")]:
    _, _, _, l2, l3 = probs812(sex, aa)
    rows = slice(0, 3) if sex == 0 else slice(3, 6)
    ax[0].plot(aa, l2, ls, color=C[0], lw=1.3)
    ax[0].plot(aa, l3, ls, color=C[1], lw=1.3)
    ax[0].plot(ag, np.log(Y[rows, 1] / Y[rows, 0]), mk, color=C[0], ms=4, mfc="white" if sex else C[0])
    ax[0].plot(ag, np.log(Y[rows, 2] / Y[rows, 0]), mk, color=C[1], ms=4, mfc="white" if sex else C[1])
ax[0].text(2.12, 0.95, r"$\log(\pi_2/\pi_1)$", color=C[0], va="center")
ax[0].text(2.12, 1.75, r"$\log(\pi_3/\pi_1)$", color=C[1], va="center")
ax[0].plot([], [], "k-", label="女（实线、实心点）"); ax[0].plot([], [], "k--", label="男（虚线、空心点）")
ax[0].legend(loc="upper left", frameon=False)
ax[0].set_xlim(-0.15, 2.95); ax[0].set_xticks(ag, ["18–23", "24–40", ">40"])
ax[0].set_xlabel("年龄组（得分 $x_2$ = 0, 1, 2）"); ax[0].set_ylabel("对数比值")
ax[0].set_title("(a) logit 尺度：都是直线")
P = probs812(0, aa)
for j in range(3):
    ax[1].plot(aa, P[j], color=C[[2, 0, 1][j]], lw=1.4, label=CAT[j])
    ax[1].plot(ag, Y[:3, j] / n[:3], "o", color=C[[2, 0, 1][j]], ms=4)
ax[1].set_xticks(ag, ["18–23", "24–40", ">40"]); ax[1].set_ylim(0, 0.75)
ax[1].set_xlabel("年龄组"); ax[1].set_ylabel("概率（女性）")
ax[1].set_title("(b) 概率尺度：曲线，“重要”先升后降")
ax[1].legend(loc="upper center", frameon=False, ncol=1)
fig.tight_layout(); sp.save(fig, OUT / "ch8-nominal-curves")

# ================= 图 B：比例优势模型的潜变量与累积 logit =================
zeta = np.array([0.044, 1.655]); bet = dict(men=-0.576, a24=1.147, a40=2.232)
fig = plt.figure(figsize=(6.8, 3.5))
gs = fig.add_gridspec(3, 2, width_ratios=[1.55, 1], hspace=0.12, wspace=0.28)
axs = [fig.add_subplot(gs[k, 0]) for k in range(3)]
for k in (1, 2): axs[k].sharex(axs[0])
z = np.linspace(-5, 8, 600)
ETA = [0, bet["a24"], bet["a40"]]
for k, (eta, lab) in enumerate(zip(ETA, ["女 18–23：$\\eta=0$", "女 24–40：$\\eta=1.147$", "女 >40：$\\eta=2.232$"])):
    ax = axs[k]; dens = stats.logistic.pdf(z, loc=eta)
    cuts = [-np.inf, zeta[0], zeta[1], np.inf]
    for j in range(3):
        m = (z > cuts[j]) & (z <= cuts[j + 1])
        ax.fill_between(z[m], 0, dens[m], color=C[[2, 0, 1][j]], alpha=0.55, lw=0)
        pj = stats.logistic.cdf(cuts[j + 1] - eta) - stats.logistic.cdf(cuts[j] - eta)
        xm = {0: zeta[0] - 1.4, 1: (zeta[0] + zeta[1]) / 2, 2: zeta[1] + 1.6}[j]
        ax.text(xm, 0.02, f"{pj:.2f}", ha="center", fontsize=8, color="k")
    ax.plot(z, dens, color="0.2", lw=0.9)
    ax.axvline(eta, color="0.4", lw=0.7, ls=":")
    for c in zeta: ax.axvline(c, color="k", lw=0.9)
    ax.set_ylim(0, 0.34); ax.set_yticks([]); ax.text(-4.9, 0.27, lab, fontsize=8)
    obs = Y[k] / n[k]
    ax.text(7.9, 0.27, "观测：" + "  ".join(f"{v:.2f}" for v in obs), ha="right", fontsize=7.5, color="0.35")
    if k < 2: plt.setp(ax.get_xticklabels(), visible=False)
axs[0].text(zeta[0] - 0.08, 0.345, "$\\zeta_1=0.044$", ha="right", va="bottom", fontsize=7.5)
axs[0].text(zeta[1] + 0.08, 0.345, "$\\zeta_2=1.655$", ha="left", va="bottom", fontsize=7.5)
axs[0].set_title("(a) 潜变量 $z$ 整体平移，切点不动", fontsize=8.5, pad=14)
axs[2].set_xlabel("潜变量 $z$（logistic 分布，中心在 $\\eta$）")
h = [plt.Rectangle((0, 0), 1, 1, color=C[[2, 0, 1][j]], alpha=0.55) for j in range(3)]
axs[2].legend(h, CAT, loc="upper center", bbox_to_anchor=(0.5, -0.55), ncol=3, frameon=False)
# 右：女性三个年龄组的两个累积 logit
axr = fig.add_subplot(gs[:, 1]); ag = np.arange(3); eta_w = np.array(ETA)
cum = np.cumsum(Y[:3], 1)[:, :2] / n[:3, None]
for j, (mk, col) in enumerate([("o", C[2]), ("s", C[0])]):
    axr.plot(ag, zeta[j] - eta_w, "-", color=col, lw=1.3, label=f"$j={j + 1}$：模型 $\\zeta_{j + 1}-\\eta$")
    axr.plot(ag, np.log(cum[:, j] / (1 - cum[:, j])), mk, color=col, ms=4.5, mfc="white", mew=1.2)
axr.plot([], [], "o", color="0.4", mfc="white", label="观测的累积 logit")
axr.set_xticks(ag, ["18–23", "24–40", ">40"]); axr.set_xlabel("年龄组（女性）")
axr.set_ylabel(r"$\log\dfrac{\pi_1+\cdots+\pi_j}{\pi_{j+1}+\cdots+\pi_J}$")
axr.set_title("(b) 两条累积 logit 平行，$j=2$ 在上", fontsize=8.5)
axr.legend(frameon=False, fontsize=7.2, loc="upper right")
fig.subplots_adjust(left=0.03, right=0.98, top=0.88, bottom=0.2); sp.save(fig, OUT / "ch8-latent-shift")

# ================= 图 C：名义模型与比例优势模型的拟合概率 =================
P811 = np.array([[0.524, 0.290, 0.185], [0.235, 0.402, 0.364], [0.098, 0.264, 0.638],
                 [0.652, 0.245, 0.102], [0.351, 0.408, 0.241], [0.174, 0.320, 0.505]])
eta = bet["men"] * men + bet["a24"] * a24 + bet["a40"] * a40
c1 = expit(zeta[0] - eta); c2 = expit(zeta[1] - eta)
PPO = np.column_stack([c1, c2 - c1, 1 - c2])
fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.3), sharey=True)
x = np.arange(6)
for j in range(3):
    ax = axs[j]
    ax.plot(x, Y[:, j] / n, "o", color="k", ms=4.5, label="观测比例", zorder=3)
    ax.plot(x - 0.12, P811[:, j], "^", color=C[0], ms=4.5, label="名义模型 (8.11)，8 个参数")
    ax.plot(x + 0.12, PPO[:, j], "s", color=C[1], ms=4, label="比例优势模型 (8.17)，5 个参数")
    ax.axvline(2.5, color="0.8", lw=0.6)
    ax.set_xticks(x, GROUPS, fontsize=7); ax.set_title(f"类别 {j + 1}：{CAT[j]}")
axs[0].set_ylabel("概率"); axs[0].set_ylim(0, 0.75)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.1, 1, 1)); sp.save(fig, OUT / "ch8-nominal-vs-po")

# ================= 图 D：英国医生数据，模型 (9.9) =================
deaths_s = np.array([32, 104, 206, 186, 102.]); py_s = np.array([52407, 43248, 28612, 12663, 5317.])
deaths_n = np.array([2, 12, 28, 28, 31.]); py_n = np.array([18790, 10673, 5710, 2585, 1462.])
b = dict(c=-10.7918, age=2.3765, agesq=-0.1977, smoke=1.4410, smkage=-0.3075)
ag = np.arange(1, 6); aa = np.linspace(1, 5, 101)
lr = lambda a, s: b["c"] + b["age"] * a + b["agesq"] * a ** 2 + s * (b["smoke"] + b["smkage"] * a) + np.log(1e5)
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
ax[0].plot(ag, np.log(deaths_s / py_s * 1e5), "D", color=C[1], ms=4.5, label="吸烟（观测）")
ax[0].plot(ag, np.log(deaths_n / py_n * 1e5), "o", color=C[0], ms=4.5, label="不吸烟（观测）")
ax[0].plot(aa, lr(aa, 1), color=C[1], lw=1.3, label="吸烟（模型 9.9）")
ax[0].plot(aa, lr(aa, 0), color=C[0], lw=1.3, ls="--", label="不吸烟（模型 9.9）")
AGE = ["35–44", "45–54", "55–64", "65–74", "75–84"]
ax[0].set_xticks(ag, AGE, fontsize=7.5); ax[0].set_xlabel("年龄组（agecat = 1,…,5）")
ax[0].set_ylabel("log(每 10 万人年死亡数)"); ax[0].legend(frameon=False, fontsize=7.5)
ax[0].set_title("(a) 对数率：弯曲上升、两组逐渐靠拢")
rr_obs = (deaths_s / py_s) / (deaths_n / py_n)
rr_fit = np.exp(b["smoke"] + b["smkage"] * aa)
ax[1].plot(aa, rr_fit, color=C[2], lw=1.4, label=r"模型：$\exp(1.441-0.308\,\mathrm{agecat})$")
ax[1].plot(ag, rr_obs, "o", color="k", ms=4.5, label="观测率比")
ax[1].axhline(1, color="0.6", lw=0.7, ls=":")
ax[1].axhline(np.exp(b["smoke"]), color=C[3], lw=0.8, ls="--")
ax[1].text(5.0, np.exp(b["smoke"]) - 0.45, r"$e^{\hat\beta_2}=4.22$（agecat = 0 处）", ha="right", fontsize=7.5, color=C[3])
for a_, r_ in zip(ag, np.exp(b["smoke"] + b["smkage"] * ag)):
    ax[1].text(a_ + 0.08, r_ + 0.12, f"{r_:.2f}", fontsize=7, color=C[2])
ax[1].set_xticks(ag, AGE, fontsize=7.5); ax[1].set_xlabel("年龄组"); ax[1].set_ylabel("吸烟 / 不吸烟 死亡率比")
ax[1].set_ylim(0, 6.3); ax[1].legend(frameon=False, fontsize=7.5, loc="upper right")
ax[1].set_title("(b) 率比随年龄下降")
fig.tight_layout(); sp.save(fig, OUT / "ch9-doctors")

# ================= 图 E：黑色素瘤，独立（可加）模型 =================
T = np.array([[22, 2, 10], [16, 54, 115], [19, 33, 73], [11, 17, 28]], float)
E = T.sum(1)[:, None] * T.sum(0)[None, :] / T.sum()
R = (T - E) / np.sqrt(E)
TYPES = ["Hutchinson 黑色素雀斑", "浅表扩散型", "结节型", "未定型"]; SITES = ["头颈部", "躯干", "四肢"]
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1]))
xs = np.arange(3)
for i in range(4):
    ax[0].plot(xs, np.log(T[i]), "o-", color=C[i], lw=1.1, ms=4, label=TYPES[i])
    ax[0].plot(xs, np.log(E[i]), "--", color=C[i], lw=1.0)
ax[0].set_xticks(xs, SITES); ax[0].set_ylabel("log(频数)"); ax[0].set_xlim(-0.2, 2.2)
ax[0].plot([], [], "k--", label="加性模型（互相平行）")
ax[0].legend(frameon=False, fontsize=6.8, loc="upper left"); ax[0].set_ylim(0.5, 6.1)
ax[0].set_title("(a) 实线 = 观测，虚线 = 加性（独立）模型")
vmax = 7
im = ax[1].imshow(R, cmap=sp.DIVERGING, vmin=-vmax, vmax=vmax)
for i in range(4):
    for j in range(3):
        ax[1].text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w" if abs(R[i, j]) > 4 else "k")
ax[1].set_xticks(xs, SITES); ax[1].set_yticks(range(4), TYPES, fontsize=7.5)
ax[1].set_title("(b) 加性模型的 Pearson 残差")
fig.colorbar(im, ax=ax[1], shrink=0.8)
fig.tight_layout(); sp.save(fig, OUT / "ch9-melanoma")

print("done")
