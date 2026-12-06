# 第 4 章 4.4 节补充图：TLC 数据中 S×第 1 周 交互作用系数的剖面对数似然（ML），
# 与 Wald 区间对比。做法：固定该系数为 b，把 b×x 从响应中减去，对其余参数和协方差参数极大化。
library(ala2e); library(nlme)
data(tlc)
long <- reshape(tlc, direction = "long", varying = c("y0", "y1", "y4", "y6"), v.names = "y",
                timevar = "week", times = c(0, 1, 4, 6), idvar = "id")
long <- long[order(long$id, long$week), ]
long$week <- factor(long$week); long$group <- factor(ifelse(long$trt == "Succimer", "S", "P"), levels = c("P", "S"))
long$occ <- as.integer(long$week)
Xm <- model.matrix(~ group * week, long); k <- which(colnames(Xm) == "groupS:week1")
fitml <- function(yy, XX) { d2 <- long; d2$yy <- yy; d2$XX <- I(as.matrix(XX))
  gls(yy ~ XX - 1, data = d2, correlation = corSymm(form = ~ occ | id),
      weights = varIdent(form = ~ 1 | week), method = "ML") }
full <- fitml(long$y, Xm)
bhat <- coef(full)[k]; se <- sqrt(vcov(full)[k, k]); lmax <- as.numeric(logLik(full))
grid <- seq(bhat - 3.2 * se, bhat + 3.2 * se, length.out = 33)
lp <- sapply(grid, function(b) as.numeric(logLik(fitml(long$y - b * Xm[, k], Xm[, -k]))))
f <- splinefun(grid, lp - lmax + 1.92)
lo <- uniroot(f, c(min(grid), bhat))$root; hi <- uniroot(f, c(bhat, max(grid)))$root
cat(sprintf("ML 估计 %.3f，标准误 %.3f；Wald 区间 (%.2f, %.2f)；似然区间 (%.2f, %.2f)\n", bhat, se, bhat - 1.96 * se, bhat + 1.96 * se, lo, hi))
write.csv(data.frame(b = grid, lp = lp - lmax), "ch45_data/profile_int1.csv", row.names = FALSE)
write.csv(data.frame(bhat = bhat, se = se, lo = lo, hi = hi), "ch45_data/profile_int1_summary.csv", row.names = FALSE)
