# 第 10 章复算：MIT 生长与发育研究的体脂百分比（表 10.1、10.2，10.6 节正文的数字）
# 数据：R 包 ala2e 的 fat（162 名女孩，1049 个观测；time = 距初潮的年数）
# 在 code/ 目录下运行：Rscript ch10_check.R > ch10_check.out
library(ala2e); library(nlme)
data(fat)
fat$tp <- pmax(fat$time, 0); fat$tp2 <- fat$tp^2
cat("观测", nrow(fat), "，女孩", length(unique(fat$id)), "\n")
ctl <- lmeControl(opt = "optim", maxIter = 200, msMaxIter = 200)

# ---- 表 10.1：分段线性（节点在初潮），随机截距与两段斜率，REML ----
m1 <- lme(pbf ~ time + tp, random = ~ time + tp | id, data = fat, method = "REML", control = ctl)
cat("\n== 表 10.1（原书 21.3614 0.5646；0.4171 0.1572；2.0471 0.2280）\n")
print(round(summary(m1)$tTable[, c(1, 2, 4)], 4))
cat("初潮后斜率 β2 + β3 =", round(sum(fixef(m1)[2:3]), 2), "（原书 2.46）\n")

# ---- 表 10.2：初潮后加二次项，4 个随机效应 ----
m2 <- lme(pbf ~ time + tp + tp2, random = ~ time + tp + tp2 | id, data = fat, method = "REML", control = ctl)
cat("\n== 表 10.2（原书 20.4201 0.5817 35.10；-0.0155 0.1612 -0.10；4.8439 0.4055 11.94；-0.6469 0.0772 -8.38）\n")
print(round(summary(m2)$tTable[, c(1, 2, 4)], 4))

# ---- Cholesky 变换残差与马氏距离 ----
trans <- function(fit, zform) {
  G <- getVarCov(fit); s2 <- fit$sigma^2; b <- fixef(fit)
  X <- model.matrix(formula(fit), fat); Z <- model.matrix(zform, fat)
  out <- lapply(split(seq_len(nrow(fat)), fat$id), function(ix) {
    S <- Z[ix, , drop = FALSE] %*% G %*% t(Z[ix, , drop = FALSE]) + s2 * diag(length(ix))
    L <- t(chol(S)); r <- fat$pbf[ix] - drop(X[ix, , drop = FALSE] %*% b)
    data.frame(id = fat$id[ix], time = fat$time[ix], r = r, pred = drop(X[ix, , drop = FALSE] %*% b),
               rs = drop(forwardsolve(L, r)), preds = drop(forwardsolve(L, X[ix, , drop = FALSE] %*% b)),
               times = drop(forwardsolve(L, fat$time[ix])))
  })
  do.call(rbind, out)
}
r1 <- trans(m1, ~ time + tp)
di <- aggregate(rs ~ id, r1, function(v) sum(v^2)); ni <- aggregate(rs ~ id, r1, length)
p <- pchisq(di$rs, ni$rs, lower.tail = FALSE)
cat("\n马氏距离：P < 0.05 的女孩", sum(p < 0.05), "人（原书 7），P < 0.01 的", sum(p < 0.01), "人（原书 2），后者 id：",
    di$id[p < 0.01], "（原书 128、79）\n")
cat("变换残差：均值", round(mean(r1$rs), 3), "，标准差", round(sd(r1$rs), 3), "；最大的 3 个 |r*| 来自 id",
    r1$id[order(-abs(r1$rs))[1:3]], "\n")
r2 <- trans(m2, ~ time + tp + tp2)
cat("修订模型：|r*| 的均值", round(mean(abs(r2$rs)), 3), "（标准正态时为", round(sqrt(2 / pi), 3), "，原书约 0.8）\n")

# ---- 累积残差和的最大绝对值（原书 18.28；修订模型 8.46）----
cs <- function(rr) { o <- order(rr$time); W <- cumsum(rr$r[o]); c(raw = max(abs(W)), scaled = max(abs(W)) / sqrt(length(unique(rr$id)))) }
cat("\n累积残差和（按 time 排序）最大绝对值：模型 1", round(cs(r1), 2), "；修订模型", round(cs(r2), 2), "（原书 18.28、8.46）\n")

# ---- 补充图数据 ----
dir.create("ch910_data", showWarnings = FALSE)
write.csv(r1, "ch910_data/fat_resid_m1.csv", row.names = FALSE)
write.csv(r2, "ch910_data/fat_resid_m2.csv", row.names = FALSE)
write.csv(data.frame(id = di$id, n = ni$rs, d = di$rs, p = p), "ch910_data/fat_mahal.csv", row.names = FALSE)
