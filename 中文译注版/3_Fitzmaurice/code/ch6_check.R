# 第 6 章复算：参数曲线（表 6.1–6.6、图 6.4–6.5 的均值）
# 数据：R 包 ala2e 的 smoking（Vlagtwedde-Vlaardingen FEV1）与 tlc。
# 模型：非结构化协方差（corSymm + varIdent），对应原书 SAS PROC MIXED TYPE=UN。
library(ala2e); library(nlme)
data(smoking); data(tlc)

un <- function(f, d, method = "REML")
  gls(f, data = d, correlation = corSymm(form = ~ occ | id),
      weights = varIdent(form = ~ 1 | focc), method = method,
      control = glsControl(maxIter = 200, msMaxIter = 200))
tab <- function(fit) {
  t <- summary(fit)$tTable
  data.frame(Est = round(t[, 1], 4), SE = round(t[, 2], 4), Z = round(t[, 3], 2))
}

## ---------------- Vlagtwedde-Vlaardingen ----------------
s <- smoking
s$occ <- match(s$time, c(0, 3, 6, 9, 12, 15, 19)); s$focc <- factor(s$occ)
s$smoke <- s$smoker            # 1 = 当前吸烟
cat("== FEV1 数据：观测", nrow(s), "，人数", length(unique(s$id)),
    "，每人测量次数范围", range(table(s$id)), "\n")
cat("各组人数（smoker=1 当前吸烟）：\n"); print(table(tapply(s$smoker, s$id, `[`, 1)))
cat("图 6.4 各时点均值：\n")
print(round(with(s, tapply(fev1, list(smoker, time), mean)), 3))

lin <- un(fev1 ~ smoke * time, s)
cat("\n== 表 6.1（REML，线性趋势）\n"); print(tab(lin))
s$time2 <- s$time^2; s$time3 <- s$time^3
linML  <- un(fev1 ~ smoke * time, s, "ML")
quadML <- un(fev1 ~ smoke * (time + time2), s, "ML")
cubML  <- un(fev1 ~ smoke * (time + time2 + time3), s, "ML")
m2 <- function(f) round(-2 * as.numeric(logLik(f)), 1)
cat("\n== 表 6.2：-2 ML 对数似然  二次", m2(quadML), " 线性", m2(linML),
    "  G2 =", m2(linML) - m2(quadML), "\n")
cat("三次趋势 -2 ML", m2(cubML), "  与线性比 G2 =", m2(linML) - m2(cubML),
    " p =", signif(pchisq(m2(linML) - m2(cubML), 4, lower.tail = FALSE), 3), "\n")

## ---------------- TLC ----------------
long <- reshape(tlc, direction = "long", varying = c("y0", "y1", "y4", "y6"),
                v.names = "y", timevar = "week", times = c(0, 1, 4, 6), idvar = "id")
long <- long[order(long$id, long$week), ]
long$occ <- match(long$week, c(0, 1, 4, 6)); long$focc <- factor(long$occ)
long$grp <- as.integer(long$trt == "Succimer")
long$wk1 <- pmax(long$week - 1, 0)
long$week2 <- long$week^2

spl <- un(y ~ week + wk1 + grp:week + grp:wk1, long)
cat("\n== 表 6.3（REML，结点在第 1 周的分段线性模型）\n"); print(tab(spl))
b <- coef(spl)
cat("安慰剂组第 1 周后斜率 b2+b3 =", round(b[2] + b[3], 2), "\n")
nd <- expand.grid(week = c(0, 1, 4, 6), grp = c(1, 0)); nd$wk1 <- pmax(nd$week - 1, 0)
X <- cbind(1, nd$week, nd$wk1, nd$grp * nd$week, nd$grp * nd$wk1)
nd$fit <- round(drop(X %*% b), 1)
obs <- round(with(long, tapply(y, list(grp, week), mean)), 1)
cat("\n== 表 6.4：拟合均值（上）与观测均值（下）；行 1 = succimer，行 0 = placebo\n")
print(xtabs(fit ~ grp + week, nd)[2:1, ]); print(obs[2:1, ])

linT  <- un(y ~ week + grp:week, long, "ML")
quadT <- un(y ~ week + week2 + grp:week + grp:week2, long, "ML")
splT  <- un(y ~ week + wk1 + grp:week + grp:wk1, long, "ML")
cat("\n== 表 6.5：-2 ML 对数似然  分段线性", m2(splT), " 二次", m2(quadT), " 线性", m2(linT),
    "\n  G2（分段 vs 线性）=", m2(linT) - m2(splT), "\n")

linTR <- un(y ~ week + grp:week, long)
cat("\n== 表 6.6：线性趋势模型（REML）的非结构化协方差矩阵\n")
print(round(getVarCov(linTR), 1))
cat("对照：第 5 章响应剖面分析（均值不加结构）的协方差矩阵\n")
long$wf <- factor(long$week)
print(round(getVarCov(un(y ~ factor(grp) * wf, long)), 1))
