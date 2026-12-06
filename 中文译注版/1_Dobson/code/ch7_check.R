# Dobson & Barnett 第 4 版第 7 章：复算例题中的数字
# 运行：Rscript code/ch7_check.R
library(dobson)
f <- function(...) cat(sprintf(...), "\n")

## ---- 7.3.1 甲虫死亡率：表 7.3 的迭代、[I(b)]^{-1}、D ----
data(beetle)
x <- beetle$x; n <- beetle$n; y <- beetle$y
X <- cbind(1, x)
lk <- function(b) { eta <- drop(X %*% b); sum(y * eta - n * log(1 + exp(eta))) }  # 不含 log C(n,y)
b <- c(0, 0); hist <- list()
for (m in 0:6) {
  p <- plogis(drop(X %*% b))
  hist[[m + 1]] <- list(b = b, l = lk(b), fit = n * p)
  W <- n * p * (1 - p); I <- t(X) %*% (W * X); U <- t(X) %*% (y - n * p)
  b <- drop(solve(I, I %*% b + U))
}
for (m in c(0, 1, 2, 6)) {
  h <- hist[[m + 1]]
  f("第 %d 次: b1 = %.3f, b2 = %.3f, l = %.3f; 拟合值 %s", m, h$b[1], h$b[2], h$l,
    paste(sprintf("%.3f", h$fit), collapse = " "))
}
res1 <- glm(cbind(y, n - y) ~ x, family = binomial(link = "logit"), data = beetle)
print(round(vcov(res1), 4))
f("D = %.4f (书 11.23); se = %.3f, %.3f (书 5.18, 2.91); chi2(6) 上 5%% 点 %.2f (书 12.59)",
  deviance(res1), sqrt(diag(vcov(res1)))[1], sqrt(diag(vcov(res1)))[2], qchisq(0.95, 6))
p <- fitted(res1); Iinfo <- t(X) %*% (n * p * (1 - p) * X)
f("信息矩阵（负 Hessian）: %.3f %.3f %.3f (书 58.484 104.011 185.094)", Iinfo[1, 1], Iinfo[1, 2], Iinfo[2, 2])
f("sum log C(n,y) = %.4f (书写作 -167.5203); R logLik = %.4f (书 Stata -18.715)",
  sum(lchoose(n, y)), as.numeric(logLik(res1)))

## ---- 表 7.4：三种剂量反应模型 ----
for (lnk in c("logit", "probit", "cloglog")) {
  r <- glm(cbind(y, n - y) ~ x, family = binomial(link = lnk), data = beetle)
  s <- sqrt(diag(vcov(r)))
  f("%-8s 拟合值 %s; D = %.2f; b1 = %.2f(%.2f), b2 = %.2f(%.2f); AIC = %.3f",
    lnk, paste(sprintf("%.2f", fitted(r) * n), collapse = " "), deviance(r),
    coef(r)[1], s[1], coef(r)[2], s[2], AIC(r))
}

## ---- 7.5 节：C、pseudo R^2、AIC、BIC（甲虫 logistic 模型） ----
r0 <- glm(cbind(y, n - y) ~ 1, family = binomial, data = beetle)
l0 <- as.numeric(logLik(r0)); l1 <- as.numeric(logLik(res1)); K <- sum(lchoose(n, y))
f("全对数似然 l0 = %.4f, l1 = %.4f；去掉常数项后 l0 = %.4f (书 -322.7205), l1 = %.4f (书 -186.2354)",
  l0, l1, l0 - K, l1 - K)
f("C = %.3f (书 272.970); pseudo R2（去常数项）= %.4f (书 0.4229)；（含常数项）= %.4f",
  2 * (l1 - l0), ((l0 - K) - (l1 - K)) / (l0 - K), (l0 - l1) / l0)
f("AIC = %.3f (书 41.430), AIC_Stata = %.3f (书 5.179), BIC_Stata = %.3f (书 -25.823)",
  AIC(res1), AIC(res1) / 8, deviance(res1) - 6 * log(sum(n)))
r3 <- glm(cbind(y, n - y) ~ x, family = binomial(link = "cloglog"), data = beetle)
f("极值模型: C = %.3f, pseudo R2（去常数项）= %.4f, AIC = %.3f, AIC_Stata = %.3f, BIC_Stata = %.3f",
  2 * (as.numeric(logLik(r3)) - l0), ((l0 - K) - (as.numeric(logLik(r3)) - K)) / (l0 - K),
  AIC(r3), AIC(r3) / 8, deviance(r3) - 6 * log(sum(n)))

## ---- 7.4.1 胚性花药：表 7.6、表 7.7 ----
data(anthers)
m1 <- glm(cbind(y, n - y) ~ newstor * x, family = binomial, data = anthers)
m2 <- glm(cbind(y, n - y) ~ newstor + x, family = binomial, data = anthers)
m3 <- glm(cbind(y, n - y) ~ x, family = binomial, data = anthers)
for (m in list(m1, m2, m3)) print(round(cbind(est = coef(m), se = sqrt(diag(vcov(m)))), 3))
f("D1 = %.3f, D2 = %.3f, D3 = %.3f (书 0.028, 2.619, 8.092); D2-D1 = %.3f, P = %.3f; D3-D2 = %.3f, P = %.4f",
  deviance(m1), deviance(m2), deviance(m3), deviance(m2) - deviance(m1),
  pchisq(deviance(m2) - deviance(m1), 1, lower.tail = FALSE), deviance(m3) - deviance(m2),
  pchisq(deviance(m3) - deviance(m2), 1, lower.tail = FALSE))
print(round(cbind(anthers[c("newstor", "y")], M1 = fitted(m1) * anthers$n,
                  M2 = fitted(m2) * anthers$n, M3 = fitted(m3) * anthers$n), 2))
f("x = log(40, 150, 350) = %s", paste(sprintf("%.3f", log(c(40, 150, 350))), collapse = ", "))

## ---- 7.8 老年痴呆症状与 WAIS：表 7.9–7.11 ----
data(senility)
sb <- glm(s ~ x, family = binomial, data = senility)
g <- aggregate(cbind(y = s, n = 1) ~ x, data = senility, FUN = sum)
sg <- glm(cbind(y, n - y) ~ x, family = binomial, data = g)
f("b1 = %.3f (%.3f), b2 = %.4f (%.4f) (书 2.404(1.192), -0.3235(0.1140))",
  coef(sg)[1], sqrt(vcov(sg)[1, 1]), coef(sg)[2], sqrt(vcov(sg)[2, 2]))
Xr <- residuals(sg, "pearson"); dr <- residuals(sg, "deviance")
f("X2 = %.3f (书 8.083), D = %.3f (书 9.419), m = %d", sum(Xr^2), sum(dr^2), nrow(g))
print(data.frame(g, pihat = round(fitted(sg), 3), X = round(Xr, 3), d = round(dr, 3)))
ph <- fitted(sg); grp <- cut(g$x, c(3, 9, 13, 20))
o1 <- tapply(g$y, grp, sum); e1 <- tapply(g$n * ph, grp, sum); tot <- tapply(g$n, grp, sum)
print(round(rbind(o1, e1, o0 = tot - o1, e0 = tot - e1, tot), 3))
f("X2_HL = %.2f (书 1.15)", sum((o1 - e1)^2 / e1 + ((tot - o1) - (tot - e1))^2 / (tot - e1)))
s0 <- glm(s ~ 1, family = binomial, data = senility); g0 <- glm(cbind(y, n - y) ~ 1, family = binomial, data = g)
gs <- sum(dbinom(g$y, g$n, g$y / g$n, log = TRUE))
f("未分组: l0 = %.5f, l1 = %.5f, lS = 0, D0 = %.5f, D1 = %.5f, diff = %.4f, R2 = %.4f, AIC = %.4f, AIC_Stata = %.5f",
  logLik(s0), logLik(sb), deviance(s0), deviance(sb), deviance(s0) - deviance(sb),
  1 - logLik(sb) / logLik(s0), AIC(sb), AIC(sb) / 54)
f("分组:   l0 = %.5f, l1 = %.5f, lS = %.5f, D0 = %.5f, D1 = %.5f, diff = %.4f, R2 = %.4f, AIC = %.4f, AIC_Stata = %.5f",
  logLik(g0), logLik(sg), gs, deviance(g0), deviance(sg), deviance(g0) - deviance(sg),
  1 - logLik(sg) / logLik(g0), AIC(sg), AIC(sg) / 17)

## ---- 7.9 优势比与患病率比：表 7.12、表 7.13 ----
a <- aggregate(anthers[c("n", "y")], by = anthers["newstor"], FUN = sum)
print(a)
f("PR = %.3f, OR = %.3f (书 1.182, 1.490)", (a$y[2] / a$n[2]) / (a$y[1] / a$n[1]),
  (a$y[2] / (a$n[2] - a$y[2])) / (a$y[1] / (a$n[1] - a$y[1])))
for (lnk in c("logit", "log")) {
  r <- glm(cbind(y, n - y) ~ newstor, family = binomial(link = lnk), data = a)
  ci <- exp(cbind(coef(r), coef(r) - 1.96 * sqrt(diag(vcov(r))), coef(r) + 1.96 * sqrt(diag(vcov(r)))))
  cat(lnk, "（Wald 区间）\n"); print(round(ci, 3))
}
ac <- glm(cbind(y, n - y) ~ newstor + factor(x), family = binomial, data = anthers)
se <- sqrt(vcov(ac)[2, 2])
f("加入离心力（三水平因子）后 OR = %.3f (%.3f, %.3f) (书 1.502 (1.067, 2.115)); 系数 %.3f",
  exp(coef(ac)[2]), exp(coef(ac)[2] - 1.96 * se), exp(coef(ac)[2] + 1.96 * se), coef(ac)[2])
