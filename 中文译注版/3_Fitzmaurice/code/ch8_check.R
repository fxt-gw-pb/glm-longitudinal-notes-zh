# 第 8 章复算：8.8 节三个案例（Topeka 女孩肺功能、月经初潮与体脂、ACTG 193A 的 CD4）
# 运行：cd 3_Fitzmaurice && Rscript code/ch8_check.R > code/ch8_check.out 2>&1
suppressPackageStartupMessages({ library(ala2e); library(nlme) })
data(fev1, fat, cd4, package = "ala2e")
dir.create("code/ch8_data", showWarnings = FALSE)
r4 <- function(x) round(x, 4)
ctl <- lmeControl(maxIter = 200, msMaxIter = 200, opt = "optim")

fixtab <- function(m) {
  s <- summary(m)$tTable
  data.frame(Estimate = r4(s[, 1]), SE = r4(s[, 2]), z = round(s[, 1] / s[, 2], 2))
}
Gtab <- function(m, scale = 1) {
  G <- getVarCov(m); s2 <- m$sigma^2
  v <- c(G[lower.tri(G, diag = TRUE)], s2) * scale
  nm <- outer(seq_len(nrow(G)), seq_len(nrow(G)), function(i, j) paste0("g", j, i))
  names(v) <- c(nm[lower.tri(nm, diag = TRUE)], "sigma2"); round(v, 4)
}
margcor <- function(G, s2, Z) {
  V <- Z %*% G %*% t(Z) + diag(s2, nrow(Z)); D <- diag(1 / sqrt(diag(V)))
  list(V = V, R = D %*% V %*% D)
}

cat("==== 1. Topeka 女孩 log(FEV1)（表 8.1–8.5）====\n")
f <- fev1
f$loght <- log(f$ht); f$logbht <- log(f$baseht)
ni <- table(f$id)
cat("表 8.1 的四名女孩（id 1, 2, 3, 7）前两次：\n")
print(subset(f, id %in% c(1, 2, 3, 7), c(id, age, ht, logfev1))[c(1, 2, 8, 9, 16, 17, 25, 26), ])
cat("FEV1 = exp(logfev1)，前 3 行：", round(exp(f$logfev1[1:3]), 2), "\n")
# 只测过 1 次、明显离群的那名女孩：拟合一个不含她的模型后看残差
single <- f[f$id %in% names(ni)[ni == 1], ]
cat("只测过 1 次的女孩：", nrow(single), "人；其中 logfev1 最小的 3 次：\n")
print(head(single[order(single$logfev1), c("id", "age", "ht", "logfev1")], 3))
out_id <- single$id[which.min(single$logfev1)]
f2 <- f[f$id != out_id, ]
cat("去掉 id", out_id, "后：", length(unique(f2$id)), "名女孩，", nrow(f2), "次观测（原书 299 人、1993 次）\n")
write.csv(f2, "code/ch8_data/fev1_clean.csv", row.names = FALSE)

t0 <- Sys.time()
mA <- lme(logfev1 ~ age + loght + baseage + logbht, random = ~ age | id, data = f2, method = "REML", control = ctl)
cat("\n表 8.2（随机截距 + 年龄随机斜率）：\n"); print(fixtab(mA))
cat("表 8.3（×100）：\n"); print(Gtab(mA, 100))
cat("REML 对数似然：", round(logLik(mA), 1), "（原书 2283.9）\n")
# 表 8.4：7–18 岁每年一次的边际相关
Z <- cbind(1, 7:18); cm <- margcor(getVarCov(mA), mA$sigma^2, Z)
cat("表 8.4 第一行（7 岁与 7–18 岁）：", round(cm$R[1, ], 2), "\n")
cat("表 8.4 最后一列：", round(cm$R[, 12], 2), "\n")
cat("对角线方差（×100）：", round(diag(cm$V) * 100, 2), "\n")
mB <- lme(logfev1 ~ age + loght + baseage + logbht, random = ~ loght | id, data = f2, method = "REML", control = ctl)
cat("\n表 8.5（随机截距 + log(身高) 随机斜率）：\n"); print(fixtab(mB))
cat("REML 对数似然：", round(logLik(mB), 1), "（原书 2294.7）\n")
# nlme 在这个模型上报协方差矩阵奇异，改用 lme4（REML 对数似然与 nlme 同尺度）
mC <- lme4::lmer(logfev1 ~ age + loght + baseage + logbht + (age + loght | id), data = f2, REML = TRUE)
cat("年龄与 log(身高) 都随机：REML 对数似然", round(as.numeric(logLik(mC)), 1), "（原书 2294.9）；G2 =",
    round(2 * (as.numeric(logLik(mC)) - as.numeric(logLik(mB))), 2), "（原书 0.4）；奇异拟合：", lme4::isSingular(mC), "\n")
print(lme4::VarCorr(mC))
cat("用时", round(difftime(Sys.time(), t0, units = "secs")), "秒\n")
saveRDS(list(mA = mA, mB = mB), "code/ch8_data/fev1_fits.rds")

cat("\n==== 2. 月经初潮与体脂（表 8.6–8.10，图 8.5–8.8）====\n")
d <- fat
d$tplus <- pmax(d$time, 0)
cat("观测", nrow(d), "次，女孩", length(unique(d$id)), "人，人均", round(nrow(d) / length(unique(d$id)), 1), "次\n")
cat("初潮前（time < 0）", sum(d$time < 0), "次，初潮后（含 0）", sum(d$time >= 0), "次；初潮后（time > 0）", sum(d$time > 0), "次\n")
cat("平均初潮年龄：", round(mean(tapply(d$agemen, d$id, mean)), 2), "\n")
write.csv(d, "code/ch8_data/fat.csv", row.names = FALSE)
m6 <- lme(pbf ~ time + tplus, random = ~ time + tplus | id, data = d, method = "REML", control = ctl)
cat("表 8.6：\n"); print(fixtab(m6))
cat("表 8.7：\n"); print(Gtab(m6))
G <- getVarCov(m6); b <- fixef(m6)
cat("初潮后斜率 b2+b3 =", r4(b[2] + b[3]), " SE =", r4(sqrt(sum(vcov(m6)[2:3, 2:3]))), "（原书 2.46，0.12）\n")
cat("初潮前个体斜率 95% 范围：", round(b[2] + c(-1, 1) * 1.96 * sqrt(G[2, 2]), 2), "（原书 -2.09, 2.92）\n")
v23 <- G[2, 2] + G[3, 3] + 2 * G[2, 3]
cat("初潮后个体斜率方差", round(v23, 2), "，95% 范围：", round(b[2] + b[3] + c(-1, 1) * 1.96 * sqrt(v23), 2), "（原书 0.88；0.62, 4.30）\n")
cat("初潮前斜率 > 0 的比例：", round(pnorm(b[2] / sqrt(G[2, 2])), 2), "（原书约 63%）；初潮后：", round(pnorm((b[2] + b[3]) / sqrt(v23)), 3), "\n")
tt <- -4:4; Z <- cbind(1, tt, pmax(tt, 0)); cm <- margcor(G, m6$sigma^2, Z)
cat("表 8.8 对角线方差：", round(diag(cm$V), 1), "\n")
cat("表 8.8 第一行相关：", round(cm$R[1, ], 2), "\n")
cat("REML -2 logL =", round(-2 * logLik(m6), 1), " AIC（只算协方差参数）=", round(-2 * logLik(m6) + 2 * 7, 1), "（原书 6062.4、6076.4）\n")
t0 <- Sys.time()
# 序列相关模型要给初值（range 1 年、nugget 0.1）并用默认的 nlminb；用 optim 和默认初值会停在 range ≈ 0.02 的局部解（-2 logL ≈ 6155）
ctl2 <- lmeControl(maxIter = 500, msMaxIter = 500)
hE <- lme(pbf ~ time + tplus, random = ~ 1 | id, correlation = corExp(c(1, 0.1), form = ~ time | id, nugget = TRUE),
          data = d, method = "REML", control = ctl2)
hG <- lme(pbf ~ time + tplus, random = ~ 1 | id, correlation = corGaus(c(1, 0.1), form = ~ time | id, nugget = TRUE),
          data = d, method = "REML", control = ctl2)
for (nm in c("hE", "hG")) {
  m <- get(nm)
  cat(nm, ": -2 REML logL =", round(-2 * logLik(m), 1), " AIC（4 个协方差参数）=", round(-2 * logLik(m) + 8, 1), "\n")
}
cat("（原书：指数 5999.9、6007.9；Gauss 5991.2、5999.2）\n")
cat("表 8.10（Gauss 序列相关的混合模型）：\n"); print(fixtab(hG))
for (nm in c("hE", "hG")) {
  m <- get(nm); cp <- coef(m$modelStruct$corStruct, unconstrained = FALSE)
  s2 <- m$sigma^2; vb <- getVarCov(m)[1, 1]
  cat(nm, ": range =", round(cp[1], 3), " nugget =", round(cp[2], 3), " 随机截距方差 =", round(vb, 2),
      " 序列过程方差 =", round(s2 * (1 - cp[2]), 2), " 测量误差方差 =", round(s2 * cp[2], 2), "\n")
}
cat("用时", round(difftime(Sys.time(), t0, units = "secs")), "秒\n")
# 图 8.7、8.8 要用的 BLUP
re <- ranef(m6); nobs <- table(d$id)
blup <- data.frame(id = as.integer(rownames(re)), b1 = re[, 1], b2 = re[, 2], b3 = re[, 3], n = as.integer(nobs[rownames(re)]))
write.csv(blup, "code/ch8_data/fat_blup.csv", row.names = FALSE)
write.csv(data.frame(term = names(b), est = b), "code/ch8_data/fat_fixef.csv", row.names = FALSE)
cat("每名女孩的观测次数：", paste(names(table(blup$n)), table(blup$n), sep = ":", collapse = " "), "\n")

cat("\n==== 3. ACTG 193A 的 log(CD4+1)（表 8.11–8.14）====\n")
c4 <- cd4
c4$triple <- as.integer(c4$group == 4)
c4$t16 <- pmax(c4$week - 16, 0)
cat("观测", nrow(c4), "次，患者", length(unique(c4$id)), "人（原书 1309 人）；各组人数：\n"); print(table(tapply(c4$group, c4$id, `[`, 1)))
cat("表 8.11 的四名患者（前几行）：\n"); print(head(c4[c4$id %in% unique(c4$id)[1:4], ], 8))
write.csv(c4, "code/ch8_data/cd4.csv", row.names = FALSE)
t0 <- Sys.time()
m12 <- lme(logcd4 ~ week + t16 + triple:week + triple:t16, random = ~ week + t16 | id, data = c4, method = "REML", control = ctl)
cat("表 8.12：\n"); print(fixtab(m12))
cat("表 8.13（×1000）：\n"); print(Gtab(m12, 1000))
b <- fixef(m12); V <- vcov(m12)
idx <- c("week:triple", "t16:triple"); idx <- idx[idx %in% names(b)]
if (length(idx) < 2) idx <- grep("triple", names(b), value = TRUE)
W <- t(b[idx]) %*% solve(V[idx, idx]) %*% b[idx]
cat("H0: b4 = b5 = 0 的 Wald 统计量 W2 =", round(W, 2), "（原书 59.21）\n")
m12ml <- update(m12, method = "ML"); m0ml <- update(m12ml, fixed = logcd4 ~ week + t16)
cat("似然比 G2 =", round(2 * (logLik(m12ml) - logLik(m0ml)), 2), "（原书 57.99）\n")
s3 <- b["week"] + b[idx[1]]; se3 <- sqrt(V["week", "week"] + V[idx[1], idx[1]] + 2 * V["week", idx[1]])
cat("三药组前 16 周斜率", r4(s3), "SE", r4(se3), "（原书 0.0196、0.0033）\n")
cat("两组 16 周后斜率之差（b5 + b3 对 b3 的差即 b4 + b5）：", r4(sum(b[idx])), "\n")
c4$diffpart <- c4$triple * (c4$week - c4$t16)
m13ml <- lme(logcd4 ~ week + t16 + diffpart, random = ~ week + t16 | id, data = c4, method = "ML", control = ctl)
cat("H0: b4 + b5 = 0（16 周后两组斜率相同）的似然比 G2 =", round(2 * (logLik(m12ml) - logLik(m13ml)), 2), "（原书 0.07）\n")
m14 <- lme(logcd4 ~ week + t16 + diffpart + age + sex, random = ~ week + t16 | id, data = c4, method = "REML", control = ctl)
cat("表 8.14：\n"); print(fixtab(m14))
cat("用时", round(difftime(Sys.time(), t0, units = "secs")), "秒\n")
re <- ranef(m14)
write.csv(data.frame(id = rownames(re), re, n = as.integer(table(c4$id)[rownames(re)])), "code/ch8_data/cd4_blup.csv", row.names = FALSE)
write.csv(data.frame(term = names(fixef(m14)), est = fixef(m14)), "code/ch8_data/cd4_fixef.csv", row.names = FALSE)
