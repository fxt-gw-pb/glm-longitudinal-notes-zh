# 第 11 章 R 复算（在 3_Fitzmaurice/code 下运行：Rscript ch11_check.R > ch11_check.out）
library(ala2e); library(MASS); library(lme4)
f4 <- function(m) round(cbind(Est = coef(summary(m))[, 1], SE = coef(summary(m))[, 2],
                              z = coef(summary(m))[, 1] / coef(summary(m))[, 2]), 4)

## ---- 表 11.2、11.3：BPD 的 logistic 回归（出生体重以 100 克为单位）----
data(bpd)
bpd$bw <- bpd$weight / 100
m1 <- glm(bpd ~ bw, family = binomial, data = bpd)
cat("== BPD 数据：", nrow(bpd), "名婴儿，BPD 例数", sum(bpd$bpd), "\n")
cat("== 表 11.2\n"); print(f4(m1))
cat("每增加 100 克的比值比 exp(b) =", round(exp(coef(m1)[2]), 3), "\n")
for (w in c(7.5, 10, 12.5, 15)) cat("  出生体重", w * 100, "克的 BPD 概率", round(plogis(sum(coef(m1) * c(1, w))), 3), "\n")
m2 <- glm(bpd ~ bw + gestage + toxemia, family = binomial, data = bpd)
cat("== 表 11.3\n"); print(f4(m2))
cat("比值比：", round(exp(coef(m2)[-1]), 3), "\n")
cat("-2 logL：m1", round(-2 * logLik(m1), 2), " m2", round(-2 * logLik(m2), 2),
    " 似然比 G2 =", round(-2 * (logLik(m1) - logLik(m2)), 2), "\n")

## ---- 表 11.5：CHD 的对数线性回归（以 log 人年为偏移量）----
data(chd)
p1 <- glm(chd ~ smoke + behavior + bp + offset(log(pyrs)), family = poisson, data = chd)
cat("== CHD 数据：", sum(chd$chd), "例，", round(sum(chd$pyrs), 1), "人年\n")
cat("== 表 11.5\n"); print(f4(p1))
cat("率比：吸烟 20 支 =", round(exp(20 * coef(p1)["smoke"]), 3), " A 型行为 =", round(exp(coef(p1)["behavior"]), 3),
    " 高血压 =", round(exp(coef(p1)["bp"]), 3), "\n")
cat("偏差", round(deviance(p1), 2), "自由度", df.residual(p1),
    " Pearson X2", round(sum(residuals(p1, "pearson")^2), 2), "\n")

## ---- 表 11.7：只含吸烟的四种模型 ----
pa <- glm(chd ~ smoke + offset(log(pyrs)), family = poisson, data = chd)
cat("== 表 11.7 (a) Poisson\n"); print(f4(pa))
phi <- sum(residuals(pa, "pearson")^2) / df.residual(pa)
dphi <- deviance(pa) / df.residual(pa)
cat("(b) 过度离散因子：Pearson X2/df =", round(phi, 3), "  偏差/df =", round(dphi, 3), "\n")
cat("    标准误乘以 sqrt(phi)：", round(sqrt(diag(vcov(pa))) * sqrt(phi), 4),
    "  用偏差估计：", round(sqrt(diag(vcov(pa))) * sqrt(dphi), 4), "\n")
chd$obs <- factor(seq_len(nrow(chd)))
pc <- glmer(chd ~ smoke + (1 | obs) + offset(log(pyrs)), family = poisson, data = chd, nAGQ = 25)
cat("== (c) Poisson-正态（观测水平随机效应，25 点求积）\n"); print(round(coef(summary(pc))[, 1:3], 4))
cat("    随机效应标准差", round(attr(VarCorr(pc)$obs, "stddev"), 4), " 方差", round(VarCorr(pc)$obs[1], 4), "\n")
pd <- glm.nb(chd ~ smoke + offset(log(pyrs)), data = chd)
cat("== (d) 负二项（Poisson-gamma）\n"); print(f4(pd))
cat("    R 的 theta =", round(pd$theta, 4), "；SAS 的离散参数 k = 1/theta =", round(1 / pd$theta, 4), "\n")
# glm.nb 的标准误把 theta 当作已知；SAS GENMOD 用 (beta, k) 的完整观测信息
llnb <- function(th) { mu <- exp(th[1] + th[2] * chd$smoke + log(chd$pyrs)); -sum(dnbinom(chd$chd, size = exp(-th[3]), mu = mu, log = TRUE)) }
g <- optim(c(coef(pd), log(1 / pd$theta)), llnb, method = "BFGS", hessian = TRUE, control = list(reltol = 1e-14))
cat("    完整观测信息的标准误（截距、吸烟）：", round(sqrt(diag(solve(g$hessian)))[1:2], 4), "\n")
cat("吸烟 20 支的率比：(a)", round(exp(20 * coef(pa)[2]), 3), "(c)", round(exp(20 * fixef(pc)[2]), 3),
    "(d)", round(exp(20 * coef(pd)[2]), 3), "\n")

## ---- 表 11.6：关节炎试验第 6 个月的比例优势模型 ----
data(arthritis)
a <- subset(arthritis, !is.na(y4))
cat("== 关节炎数据：", nrow(arthritis), "人，第 6 个月有结局", nrow(a), "人，其中年龄缺失", sum(is.na(a$age)), "人\n")
a <- subset(a, !is.na(age)); a$age10 <- a$age / 10
print(table(trt = a$trt, y4 = a$y4))
# 原书：logit P(Y <= k) = alpha_k + b1 Age + b2 Trt；polr 写作 zeta_k - x'b，故斜率变号
po <- polr(factor(y4) ~ age10 + trt, data = a, method = "logistic", Hess = TRUE)
est <- c(po$zeta, -coef(po)); se <- sqrt(diag(vcov(po)))[c(names(po$zeta), names(coef(po)))]
cat("== 表 11.6（截距 alpha_1–alpha_4，年龄以 10 岁为单位，Trt 符号按原书）\n")
print(round(cbind(Est = est, SE = se, z = est / se), 4))
cat("exp(Trt) =", round(exp(-coef(po)["trt"]), 3), " exp(Age) =", round(exp(-coef(po)["age10"]), 3), "\n")
# 标准误：观测信息（polr 的 Hessian）与期望信息（Fisher 信息）对照
probs <- function(th, x) { cum <- plogis(th[1:4] + sum(th[5:6] * x)); c(cum[1], diff(cum), 1 - cum[4]) }
Xa <- cbind(a$age10, a$trt); Ie <- matrix(0, 6, 6)
for (i in seq_len(nrow(Xa))) {
  pr <- probs(est, Xa[i, ])
  J <- sapply(1:6, function(j) { e <- replace(numeric(6), j, 1e-6); (probs(est + e, Xa[i, ]) - probs(est - e, Xa[i, ])) / 2e-6 })
  Ie <- Ie + t(J) %*% diag(1 / pr) %*% J
}
cat("标准误：观测信息", round(se, 4), "\n        期望信息", round(sqrt(diag(solve(Ie))), 4), "\n")
# 非比例优势模型：每个分界点各有一组斜率（4 个截距 + 4×2 个斜率），直接极大化似然
y <- a$y4; X <- cbind(a$age10, a$trt)
nll <- function(th) {
  al <- th[1:4]; B <- matrix(th[5:12], 4, 2)
  cum <- sapply(1:4, function(k) plogis(al[k] + X %*% B[k, ]))
  P <- cbind(cum[, 1], cum[, 2] - cum[, 1], cum[, 3] - cum[, 2], cum[, 4] - cum[, 3], 1 - cum[, 4])
  if (any(P <= 0)) return(1e10)
  -sum(log(P[cbind(seq_along(y), y)]))
}
st <- c(est[1:4], rep(est[5:6], each = 4))
fit <- optim(st, nll, method = "BFGS", control = list(maxit = 2000, reltol = 1e-12))
G2 <- 2 * (as.numeric(-logLik(po)) - fit$value)
cat("比例优势假定检验：G2 =", round(G2, 2), " 自由度 6  p =", round(pchisq(G2, 6, lower.tail = FALSE), 3), "\n")
