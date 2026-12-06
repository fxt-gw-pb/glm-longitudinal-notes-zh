# 第 20 章（S25）R 复算：纵向研究的样本量与效能。
# 本章没有数据集，例子全是公式计算；最后用 geepack 复现 20.6 节的伪数据 GEE（表 20.5）。
# 运行：cd code && Rscript ch20_check.R > ch20_check.out 2>&1
suppressPackageStartupMessages(library(geepack))
options(width = 110)
z  <- function(p) qnorm(p)
za <- 1.96; zg <- 1.282                     # 原书取的两个分位数
cat("精确分位数：Z(0.975) =", round(z(0.975), 6), " Z(0.90) =", round(z(0.90), 6), "\n")
cat("(1.96 + 1.282)^2 =", (za + zg)^2, "；精确值 =", round((z(.975) + z(.9))^2, 4), "\n\n")

## ---- 20.3.1 ----
cat("== 20.3.1 ==\n")
cat("Phi(1.08) =", round(pnorm(1.08), 4), "（原书 0.86）\n")
# 等距时 sum (t_j - tbar)^2 = tau^2 n (n+1) / {12 (n-1)}
ss_t <- function(n, tau) tau^2 * n * (n + 1) / (12 * (n - 1))
for (n in c(2, 3, 5, 10)) {
  t <- seq(0, 2, length.out = n)
  cat(sprintf("n=%2d tau=2：直接求和 %.4f  公式 %.4f\n", n, sum((t - mean(t))^2), ss_t(n, 2)))
}
cat("前 n 个整数的方差 (n+1)(n-1)/12，n=5：", var(1:5) * 4 / 5, "=", 6 * 4 / 12, "\n")

## ---- 20.3.2 ----
cat("\n== 20.3.2 ==\n")
w <- function(n) 12 * (n - 1) / (n * (n + 1))   # 个体内方差的乘子 / tau^2
for (n in c(4, 6, 8, 10))
  cat(sprintf("n = 2 -> %2d：个体内变异的影响减少 %.1f%%\n", n, 100 * (1 - w(n) / w(2))))
cat("（原书：10%、29%、42%、50%）\n")
cat("tau 加倍：乘子之比", ss_t(5, 2) / ss_t(5, 4), "\n")

## ---- 20.3.4 连续响应的例子 ----
cat("\n== 20.3.4 例子：比较斜率 ==\n")
N_slope <- function(n, tau, s2e = 7, g22 = 2, delta = 1.2, pi = 0.5, zz = za + zg) {
  sb2 <- s2e / ss_t(n, tau) + g22
  zz^2 * sb2 / (pi * (1 - pi) * delta^2)
}
cat("sigma_e^2 / sum(t - tbar)^2 =", 7 / ss_t(5, 2), "（原书 2.8）\n")
cat("sigma_beta^2 =", 7 / ss_t(5, 2) + 2, "（原书 4.8）\n")
up_even <- function(N) 2 * ceiling(N / 2)        # 两组人数相等：每组向上取整
for (d in list(c(5, 2), c(3, 2), c(5, 3))) {
  N <- N_slope(d[1], d[2])
  cat(sprintf("n=%d tau=%d：N = %.2f -> 每组 %d，共 %d；用精确分位数 N = %.2f\n", d[1], d[2], N,
              ceiling(N / 2), up_even(N), N_slope(d[1], d[2], zz = z(.975) + z(.9))))
}
N0 <- N_slope(5, 2, g22 = 0)
cat(sprintf("g22 = 0：N = %.2f -> %d\n", N0, up_even(N0)))
pow_slope <- function(N, n, tau, s2e = 7, g22 = 2, delta = 1.2, pi = 0.5) {
  sb2 <- s2e / ss_t(n, tau) + g22
  pnorm(sqrt(N * pi * (1 - pi) * delta^2 / sb2) - za)
}
cat(sprintf("N = 82、真 g22 = 2 时的效能：%.3f（原书约 70%%）\n", pow_slope(82, 5, 2)))
cat(sprintf("N = 142 时的效能：%.3f\n", pow_slope(142, 5, 2)))

cat("\n表 20.1（tau = 2, delta = 1.2, g22 = 2, sigma_e^2 = 7）：\n")
tab1 <- outer(c(40, 80, 120, 160, 200), c(2, 4, 6, 8, 10), Vectorize(function(N, n) pow_slope(N, n, 2)))
dimnames(tab1) <- list(N = c(40, 80, 120, 160, 200), n = c(2, 4, 6, 8, 10))
print(round(tab1, 2))
book1 <- rbind(c(.37, .39, .43, .47, .50), c(.63, .66, .72, .76, .79), c(.80, .83, .87, .90, .93),
               c(.90, .92, .95, .97, .98), c(.95, .96, .98, .99, .99))
cat("与原书不同的格：", sum(round(tab1, 2) != book1), "\n")
cat("上限（n -> 无穷）：N=40 时", round(pnorm(sqrt(40 * .25 * 1.44 / 2) - za), 3),
    "；N=200 时", round(pnorm(sqrt(200 * .25 * 1.44 / 2) - za), 3), "\n")

## ---- 20.3.4 时间平均响应（表 20.2） ----
cat("\n表 20.2（delta = 1, sigma^2 = 8, n = 5, CS 相关 rho）：\n")
rho <- c(.4, .5, .6, .7, .8); K <- (za + zg)^2 * 4      # 42.04
cat("系数 (1.96+1.282)^2 * 4 / 1.0 =", round(K, 3), "\n")
s2_t  <- 8 / 4 * (1 + 3 * rho)
s2_an <- 8 / 4 * (1 - rho) * (1 + 4 * rho)
tab2 <- rbind(`t-test` = K * s2_t, ANCOVA = K * s2_an)
colnames(tab2) <- rho
print(round(tab2, 2)); print(rbind(`t-test` = up_even(K * s2_t), ANCOVA = up_even(K * s2_an)))
# 用协方差矩阵直接核对 sigma_C^2 的两种表达式
for (r in c(.5)) {
  S <- 8 * (matrix(r, 5, 5) + diag(1 - r, 5))
  a <- c(0, rep(1 / 4, 4)); vC <- drop(t(a) %*% S %*% a)
  cv <- drop(S[1, ] %*% a); vA <- vC - cv^2 / S[1, 1]
  cat(sprintf("rho = %.1f：Var(C) 矩阵 %.4f 公式 %.4f；ANCOVA 残差方差 矩阵 %.4f 公式 %.4f\n",
              r, vC, 2 * (1 + 3 * r), vA, 2 * (1 - r) * (1 + 4 * r)))
}
cat("286 / 186 =", round(286 / 186, 3), "；128 / 212 =", round(128 / 212, 3), "；96 / 262 =", round(96 / 262, 3), "\n")
cat("包含基线时 C = 5 次均值：Var =", 8 / 5 * (1 + 4 * .5), "（rho=0.5）\n")
cat("15% 缺失的放大倍数 1/0.85 =", round(1 / 0.85, 4), "\n")

## ---- 20.4.3 二分类响应的例子 ----
cat("\n== 20.4.3 例子：二分类响应 ==\n")
tt <- c(0, .5, 1, 1.5, 2)
b1 <- qlogis(.3); b2_1 <- (qlogis(.15) - qlogis(.3)) / 2; b2_2 <- 0
cat(sprintf("beta1 = %.4f  beta2(1) = %.4f  beta2(2) = %.4f\n", b1, b2_1, b2_2))
mu1 <- plogis(b1 + b2_1 * tt); mu2 <- plogis(b1 + b2_2 * tt)
cat("mu(1) =", sprintf("%.10f", mu1), "\n")
nu_wi <- function(mu, R) {             # (20.9)：工作独立 GEE 的闭式表达式
  s <- sqrt(mu * (1 - mu)); tb <- sum(s^2 * tt) / sum(s^2)
  num <- sum(outer(s * (tt - tb), s * (tt - tb)) * R)
  c(tbar = tb, nu = num / sum(s^2 * (tt - tb)^2)^2)
}
nu_mb <- function(mu, R) {             # (20.8)：工作相关取真 R 的模型方差
  s <- sqrt(mu * (1 - mu)); D <- cbind(s, tt * s)
  solve(t(D) %*% solve(R) %*% D)[2, 2]
}
Ncalc <- function(nu1, nu2, pi = .5) (za + zg)^2 * (nu1 / pi + nu2 / (1 - pi)) / b2_1^2
for (r in c(.5, .3)) {
  R <- matrix(r, 5, 5); diag(R) <- 1
  a1 <- nu_wi(mu1, R); a2 <- nu_wi(mu2, R)
  m1 <- nu_mb(mu1, R); m2 <- nu_mb(mu2, R)
  cat(sprintf("rho = %.1f：(20.9) tbar1 = %.4f tbar2 = %.4f nu1 = %.4f nu2 = %.4f -> N = %.2f\n",
              r, a1["tbar"], a2["tbar"], a1["nu"], a2["nu"], Ncalc(a1["nu"], a2["nu"])))
  cat(sprintf("           (20.8) nu1 = %.4f nu2 = %.4f -> nu1/pi + nu2/(1-pi) = %.4f, N = %.2f\n",
              m1, m2, m1 / .5 + m2 / .5, Ncalc(m1, m2)))
}
maxcor <- function(p, q) { lo <- min(p, q); hi <- max(p, q); sqrt(lo * (1 - hi) / (hi * (1 - lo))) }
cat(sprintf("边际概率 0.15 与 0.30 的最大可能相关：%.4f（原书“小于 0.64”）\n", maxcor(.15, .3)))
cat(sprintf("0.15 与 0.2556：%.4f；0.30 与 0.30：1\n", maxcor(.15, mu1[2])))

## ---- 20.6 伪数据 GEE（表 20.3–20.5） ----
cat("\n== 20.6 伪数据 GEE ==\n")
pseudo <- data.frame(id = rep(1:2, each = 5), wt = .5, group = rep(1:2, each = 5), time = rep(tt, 2),
                     y = c(mu1, mu2))
pseudo$g1 <- as.numeric(pseudo$group == 1)
print(format(pseudo[, c("id", "wt", "group", "time", "y")], digits = 10))
for (r in c(.5, .3)) {
  R <- matrix(r, 5, 5); diag(R) <- 1
  zc <- fixed2Zcor(R, id = pseudo$id, waves = rep(1:5, 2))
  fit <- suppressWarnings(geeglm(y ~ g1 * time, family = binomial, data = pseudo, id = id, weights = wt,
                                 corstr = "fixed", zcor = zc, scale.fix = TRUE, std.err = "san.se"))
  # 模型方差（MODELSE）：(sum_g w_g D' V^{-1} D)^{-1}
  X <- model.matrix(~ g1 * time, pseudo); mu <- fitted(fit); s <- sqrt(mu * (1 - mu))
  H <- matrix(0, 4, 4)
  for (g in 1:2) {
    ix <- pseudo$id == g; D <- diag(s[ix]^2) %*% X[ix, ]
    V <- diag(s[ix]) %*% R %*% diag(s[ix])
    H <- H + 0.5 * t(D) %*% solve(V) %*% D
  }
  se_mb <- sqrt(diag(solve(H)))
  tab5 <- cbind(Estimate = coef(fit), SE = se_mb, Z = coef(fit) / se_mb)
  cat(sprintf("rho = %.1f：\n", r)); print(round(tab5, 4))
  cat(sprintf("  SE(delta)^2 = %.4f -> N = %.2f\n", se_mb[4]^2, (za + zg)^2 * se_mb[4]^2 / b2_1^2))
}
cat("（原书表 20.5，rho = 0.5：SE 2.7603、3.9158、1.3801、2.1071；SE(delta)^2 = 4.4399，N = 237.04；",
    "rho = 0.3：SE 2.4783，6.1420，N = 327.91）\n")
