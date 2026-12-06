# Dobson & Barnett 第 4 版第 4 章：复算例题中的数字
# 运行：Rscript code/ch4_check.R
library(dobson)

## ---- 4.2 压力容器寿命，Weibull（lambda = 2），表 4.2 ----
data(failure)
y <- failure$lifetimes
N <- length(y); lam <- 2
cat("N =", N, " mean =", round(mean(y), 1), "(书 8805.7)\n")
U  <- function(th) sum(-lam / th + lam * y^lam / th^(lam + 1))
Up <- function(th) sum(lam / th^2 - lam * (lam + 1) * y^lam / th^(lam + 2))
I  <- function(th) lam^2 * N / th^2
ll <- function(th) sum((lam - 1) * log(y) + log(lam) - lam * log(th) - (y / th)^lam)
th <- mean(y); tab <- NULL
for (m in 1:4) {
  tab <- rbind(tab, c(m, th, U(th) * 1e6, Up(th) * 1e6, -I(th) * 1e6,
                      U(th) / Up(th), -U(th) / I(th)))
  th <- th - U(th) / Up(th)
}
colnames(tab) <- c("iter", "theta", "U*1e6", "U'*1e6", "E(U')*1e6", "U/U'", "U/E(U')")
print(round(tab, 3))
cat(sprintf("theta(5) = %.2f；显式解 sqrt(mean(y^2)) = %.2f；l = %.3f (书 -480.850)\n",
            th, sqrt(mean(y^2)), ll(th)))
# 用表中四舍五入后的 U、U' 计算第一步：
cat(sprintf("8805.7 - 2915.10/(-3.52) = %.1f（书中 theta(2) 印作 9633.9）\n", 8805.7 + 2915.10 / 3.52))

## ---- 4.4 Poisson 回归（恒等连接），表 4.3、表 4.4 ----
data(poisson)
X <- cbind(1, poisson$x); yy <- poisson$y
b <- c(7, 5); hist <- b
for (m in 1:6) {
  mu <- drop(X %*% b); W <- diag(1 / mu); z <- yy        # 恒等连接：z = y
  A <- t(X) %*% W %*% X; r <- t(X) %*% W %*% z
  if (m == 1) { cat("\n(X'WX)(1) =\n"); print(round(A, 6)); cat("(X'Wz)(1) =", round(r, 6), "\n") }
  b <- drop(solve(A, r)); hist <- rbind(hist, b)
}
rownames(hist) <- paste0("m=", seq_len(nrow(hist)))
cat("表 4.4 迭代：\n"); print(round(hist, 5))
mu <- drop(X %*% b); Iinv <- solve(t(X) %*% diag(1 / mu) %*% X)
cat("I^{-1} =\n"); print(round(Iinv, 4))
cat("SE =", round(sqrt(diag(Iinv)), 4), " 95% CI for beta2:", round(b[2] + c(-1, 1) * 1.96 * sqrt(Iinv[2, 2]), 2), "\n")
res.p <- glm(y ~ x, family = poisson(link = "identity"), data = poisson)
print(round(coef(summary(res.p)), 5))
