# 第 20 章（S25）补充模拟：用 Monte Carlo 检查样本量公式给出的效能。
# (1) 连续响应（20.3.4 节例子）：随机截距与随机斜率，g22 = 2，sigma_e^2 = 7，tau = 2；
#     分析 = 逐人 OLS 斜率 + 两样本 t 检验（公式 (20.2) 背后的两阶段分析），另做随机斜率 LMM 对照。
# (2) 二分类响应（20.4.3 节例子）：用高斯 copula 生成可交换相关 rho = 0.5 的二分类序列，
#     分析 = 工作独立 GEE + 三明治标准误（公式 (20.9) 所设想的分析），另做可交换 GEE 对照。
# 单核约 5 分钟。运行：cd code && taskpolicy -b Rscript ch20_sim.R > ch20_sim.out 2>&1
suppressPackageStartupMessages({library(mvtnorm); library(geepack); library(nlme)})
set.seed(20201)
dir.create("ch20_data", showWarnings = FALSE)
za <- 1.96; zg <- 1.282

## ---- (1) 连续响应 ----
tt <- c(0, .5, 1, 1.5, 2); n <- 5
sim_cont <- function(N, R = 4000, g22 = 2, s2e = 7, delta = 1.2, g11 = 4, g12 = 0) {
  G <- matrix(c(g11, g12, g12, g22), 2)
  grp <- rep(1:2, each = N / 2)
  a <- (tt - mean(tt)) / sum((tt - mean(tt))^2)          # OLS 斜率的权重
  rej <- replicate(R, {
    b <- rmvnorm(N, sigma = G)
    slope_mean <- ifelse(grp == 1, delta, 0)
    Y <- outer(b[, 1], rep(1, n)) + outer(b[, 2] + slope_mean, tt) + matrix(rnorm(N * n, sd = sqrt(s2e)), N)
    s <- drop(Y %*% a)
    t.test(s[grp == 1], s[grp == 2], var.equal = TRUE)$p.value < 0.05
  })
  mean(rej)
}
pow_formula <- function(N, g22 = 2, s2e = 7, delta = 1.2) {
  sb2 <- s2e / sum((tt - mean(tt))^2) + g22
  pnorm(sqrt(N * .25 * delta^2 / sb2) - za)
}
cont <- data.frame(N = c(40, 82, 120, 142, 200))
cont$formula <- pow_formula(cont$N)
cont$sim <- sapply(cont$N, sim_cont)
cont$formula_g0 <- pow_formula(cont$N, g22 = 0)
cat("== 连续响应：公式效能与模拟效能（各 4000 次） ==\n"); print(round(cont, 3))
write.csv(cont, "ch20_data/sim_cont.csv", row.names = FALSE)

# 随机斜率 LMM（REML）在 N = 142 时的效能（400 次，较慢）
lmm_rej <- replicate(400, {
  N <- 142; grp <- rep(1:2, each = N / 2)
  b <- rmvnorm(N, sigma = matrix(c(4, 0, 0, 2), 2))
  Y <- outer(b[, 1], rep(1, n)) + outer(b[, 2] + ifelse(grp == 1, 1.2, 0), tt) + matrix(rnorm(N * n, sd = sqrt(7)), N)
  d <- data.frame(id = rep(1:N, each = n), g1 = rep(as.numeric(grp == 1), each = n), t = rep(tt, N), y = c(t(Y)))
  f <- try(lme(y ~ g1 * t, random = ~ t | id, data = d, control = lmeControl(returnObject = TRUE)), silent = TRUE)
  if (inherits(f, "try-error")) NA else summary(f)$tTable["g1:t", "p-value"] < 0.05
})
cat(sprintf("随机斜率 LMM（N = 142，400 次）：拒绝比例 %.3f（失败 %d 次）\n", mean(lmm_rej, na.rm = TRUE), sum(is.na(lmm_rej))))

## ---- (2) 二分类响应 ----
b1 <- qlogis(.3); d2 <- (qlogis(.15) - qlogis(.3)) / 2
mu <- list(plogis(b1 + d2 * tt), rep(.3, 5))
# 找潜变量相关 r，使两个二分类变量的相关为 rho
latent_r <- function(p, q, rho) {
  target <- p * q + rho * sqrt(p * (1 - p) * q * (1 - q))
  f <- function(r) pmvnorm(upper = qnorm(c(p, q)), corr = matrix(c(1, r, r, 1), 2))[1] - target
  uniroot(f, c(-0.99, 0.999), tol = 1e-9)$root
}
latent_R <- function(m, rho) {
  L <- diag(5)
  for (j in 1:4) for (k in (j + 1):5) L[j, k] <- L[k, j] <- latent_r(m[j], m[k], rho)
  L
}
LR <- lapply(mu, latent_R, rho = 0.5)
cat("\n潜变量相关矩阵（组 1）最小特征值：", round(min(eigen(LR[[1]])$values), 4), "\n")
gen_bin <- function(N) {
  out <- vector("list", 2)
  for (g in 1:2) {
    Z <- rmvnorm(N / 2, sigma = LR[[g]])
    Y <- (Z < matrix(qnorm(mu[[g]]), N / 2, 5, byrow = TRUE)) * 1
    out[[g]] <- data.frame(id = (g - 1) * N / 2 + rep(1:(N / 2), each = 5), g1 = as.numeric(g == 1),
                           t = rep(tt, N / 2), y = c(t(Y)))
  }
  do.call(rbind, out)
}
# 核对生成的相关
chk <- gen_bin(20000); Yw <- matrix(chk$y[chk$g1 == 1], ncol = 5, byrow = TRUE)
cat("模拟数据（组 1，10000 人）的边际均值：", round(colMeans(Yw), 3), "\n")
cat("两两相关（取上三角）：", round(cor(Yw)[upper.tri(diag(5))], 3), "\n")

pow_bin <- function(N, nu = 4.44) pnorm(sqrt(N * d2^2 / nu) - za)
sim_bin <- function(N, R, corstr = "independence") {
  rej <- replicate(R, {
    d <- gen_bin(N)
    f <- suppressWarnings(geeglm(y ~ g1 * t, family = binomial, data = d, id = id, corstr = corstr))
    s <- summary(f)$coefficients["g1:t", ]
    2 * pnorm(-abs(s$Estimate / s$Std.err)) < 0.05
  })
  mean(rej)
}
bin <- data.frame(N = c(100, 160, 238, 320))
bin$formula <- pow_bin(bin$N)
bin$sim_ind <- sapply(bin$N, sim_bin, R = 1000)
cat("\n== 二分类响应：公式效能与工作独立 GEE 的模拟效能（各 1000 次） ==\n"); print(round(bin, 3))
ex238 <- sim_bin(238, 1000, "exchangeable")
cat(sprintf("N = 238，可交换 GEE（1000 次）：%.3f\n", ex238))
bin$sim_exch <- c(NA, NA, ex238, NA)
write.csv(bin, "ch20_data/sim_bin.csv", row.names = FALSE)
cat("Monte Carlo 标准误（p = 0.9，1000 次）约", round(sqrt(.09 / 1000), 3), "；4000 次约", round(sqrt(.09 / 4000), 3), "\n")
