# 第 7 章复算：运动疗法试验的协方差模式模型（表 7.1–7.5）
# 数据：R 包 ala2e 的 exercise（37 人，第 0、2、4、6、8、10、12 天；原书只用第 0、4、6、8、12 天）。
# 均值：饱和模型（组别 × 天，10 个参数）；REML。对应原书 SAS PROC MIXED 的 TYPE=UN / AR(1) / SP(EXP)。
library(ala2e); library(nlme)
data(exercise)
days <- c(0, 4, 6, 8, 12)
long <- reshape(exercise[, c("id", "group", paste0("y", days))], direction = "long",
                varying = paste0("y", days), v.names = "y", timevar = "day", times = days, idvar = "id")
long <- long[order(long$id, long$day), ]
cat("== 数据：", length(unique(long$id)), "人；各组人数", table(exercise$group),
    "；所选 5 天中缺失", sum(is.na(long$y)), "次\n")
cat("每人在所选 5 天的观测数分布：\n"); print(table(tapply(!is.na(long$y), long$id, sum)))
long <- long[!is.na(long$y), ]
long$occ <- match(long$day, days); long$fday <- factor(long$day); long$grp <- factor(long$group)
ctl <- glsControl(maxIter = 200, msMaxIter = 200)
f <- y ~ grp * fday

un <- gls(f, long, correlation = corSymm(form = ~ occ | id),
          weights = varIdent(form = ~ 1 | fday), method = "REML", control = ctl)
ar <- gls(f, long, correlation = corAR1(form = ~ occ | id), method = "REML", control = ctl)
ex <- gls(f, long, correlation = corExp(form = ~ day | id), method = "REML", control = ctl)

V <- getVarCov(un)
cat("\n== 表 7.1：非结构化协方差矩阵\n"); print(round(V, 3))
cat("\n== 表 7.2：非结构化相关矩阵\n"); print(round(cov2cor(V), 4))

rho_ar <- coef(ar$modelStruct$corStruct, unconstrained = FALSE)
cat("\n== 表 7.3：AR(1)  sigma^2 =", round(ar$sigma^2, 2), " rho =", round(rho_ar, 4), "\n")
print(round(cov2cor(getVarCov(ar)), 4))

range_ex <- coef(ex$modelStruct$corStruct, unconstrained = FALSE)
rho_ex <- exp(-1 / range_ex)     # nlme: Corr = exp(-|t_j - t_k| / range) = rho^|t_j - t_k|
cat("\n== 表 7.4：指数  sigma^2 =", round(ex$sigma^2, 2), " rho =", round(rho_ex, 4), "\n")
print(round(cov2cor(getVarCov(ex)), 4))

m2 <- function(f) -2 * as.numeric(logLik(f))
npar <- c(15, 2, 2)
tab <- data.frame(model = c("Unstructured", "Autoregressive", "Exponential"),
                  m2REML = round(sapply(list(un, ar, ex), m2), 1))
tab$AIC <- tab$m2REML + 2 * npar      # 原书的 AIC 只罚协方差参数：-2 REML logL + 2 × 协方差参数个数
cat("\n== 表 7.5\n"); print(tab)
cat("G2 AR vs UN =", round(tab$m2REML[2] - tab$m2REML[1], 1),
    " p =", signif(pchisq(tab$m2REML[2] - tab$m2REML[1], 13, lower.tail = FALSE), 3), "\n")
cat("G2 EXP vs UN =", round(tab$m2REML[3] - tab$m2REML[1], 1),
    " p =", signif(pchisq(tab$m2REML[3] - tab$m2REML[1], 13, lower.tail = FALSE), 3), "\n")
cat("R 的 AIC()（另计入 10 个均值参数）：", round(sapply(list(un, ar, ex), AIC), 1), "\n")
