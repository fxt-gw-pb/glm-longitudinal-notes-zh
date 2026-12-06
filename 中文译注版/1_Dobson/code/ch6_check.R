# 第 6 章正文数字的 R 复算（数据来自 R 程序包 dobson）
suppressMessages(library(dobson))
options(width = 110)
cat("\n===== 6.3.1 碳水化合物饮食（表 6.3–6.6）=====\n")
d <- as.data.frame(carbohydrate)
X <- cbind(1, as.matrix(d[, c("age", "weight", "protein")])); y <- d$carbohydrate
print(crossprod(X, y)); print(crossprod(X))
m1 <- lm(carbohydrate ~ age + weight + protein, data = d)
m0 <- lm(carbohydrate ~ weight + protein, data = d)
print(round(solve(crossprod(X)), 4))
cat("yTy =", sum(y^2), " N*ybar^2 =", length(y) * mean(y)^2,
    " bTXTy =", sum(coef(m1) * crossprod(X, y)), "\n")
rss1 <- deviance(m1); rss0 <- deviance(m0)
cat("RSS (6.6) =", rss1, " sigma2hat =", rss1 / 16, "\n")
print(round(summary(m1)$coefficients[, 1:2], 3))
cat("b (6.7) =", round(coef(m0), 3), " RSS (6.7) =", rss0, " diff =", rss0 - rss1, "\n")
print(anova(m0, m1))
cat("R2 (6.6) =", summary(m1)$r.squared, " R2 (6.7) =", summary(m0)$r.squared, "\n")
tab66 <- data.frame(fit = fitted(m1), res = resid(m1), std = rstandard(m1),
                    dfits = dffits(m1), cook = cooks.distance(m1))
print(round(tab66, 5))
cat("杠杆值 h_ii 最大：", round(max(hatvalues(m1)), 3), " 2p/N =", 2 * 4 / 20, "\n")
cat("内学生化残差（rstandard）与外学生化（rstudent）对照：\n")
print(round(cbind(std = rstandard(m1), stud = rstudent(m1))[c(9, 13, 18), ], 4))

cat("\n===== 6.3.3 逐步回归（表 6.7）=====\n")
for (f in c("~protein", "~weight", "~age", "~protein+weight", "~protein+age")) {
  m <- lm(as.formula(paste("carbohydrate", f)), data = d)
  cat(sprintf("%-16s R2=%.3f  adjR2=%.3f  coef=%s  p(last)=%.4f\n", f, summary(m)$r.squared,
              summary(m)$adj.r.squared, paste(round(coef(m), 3), collapse = ", "),
              tail(summary(m)$coefficients[, 4], 1)))
}

cat("\n===== 6.3.4 VIF =====\n")
for (v in c("age", "weight", "protein")) {
  r2 <- summary(lm(as.formula(paste(v, "~ .")), data = d[, c("age", "weight", "protein")]))$r.squared
  cat(v, "VIF =", round(1 / (1 - r2), 3), "\n")
}
print(round(cor(d), 3))

cat("\n===== 6.7 中心化标准化（表 6.18）=====\n")
ds <- d; for (v in c("age", "weight", "protein")) ds[[v]] <- as.numeric(scale(d[[v]]))
print(round(summary(lm(carbohydrate ~ age + weight + protein, data = ds))$coefficients[, 1:2], 3))

cat("\n===== 6.4.1 单因素方差分析（表 6.9、6.11）=====\n")
p <- as.data.frame(plant.dried)
print(tapply(p$weight, p$group, function(z) c(sum = sum(z), ss = sum(z^2))))
Y.. <- sum(p$weight); N <- nrow(p)
cat("Y..^2/N =", Y..^2 / N, " sum Yj.^2/K =", sum(tapply(p$weight, p$group, sum)^2) / 10,
    " sum y^2 =", sum(p$weight^2), "\n")
a1 <- lm(weight ~ group, data = p); print(anova(a1))
print(round(summary(a1)$coefficients[, 1:2], 4))

cat("\n===== 6.4.2 双因素方差分析（表 6.12–6.14）=====\n")
b <- as.data.frame(balanced); names(b) <- c("A", "B", "y")
fs <- list(S = y ~ A * B, I = y ~ A + B, B = y ~ A, A = y ~ B, M = y ~ 1)
for (k in names(fs)) {
  m <- lm(fs[[k]], data = b)
  cat(sprintf("%s df=%d  bTXTy=%.4f  RSS=%.4f  b=%s\n", k, df.residual(m), sum(b$y^2) - deviance(m),
              deviance(m), paste(round(coef(m), 3), collapse = ", ")))
}
mS <- lm(y ~ A * B, data = b)
cat("F_I =", (2.68667 - 1.48) / 2 / (1.48 / 6), " F_B =", (3.09 - 2.686667) / (1.48 / 6),
    " F_A =", (15.42667 - 2.686667) / 2 / (1.48 / 6), "\n")
print(anova(mS))

cat("\n===== 6.5 协方差分析（表 6.15–6.16）=====\n")
a <- as.data.frame(achieve)
X <- cbind(model.matrix(~ method - 1, a), x = a$x)
print(crossprod(X)); print(crossprod(X, a$y))
mc1 <- lm(y ~ method - 1 + x, data = a); mc0 <- lm(y ~ x, data = a)
cat("b1 =", round(coef(mc1), 3), " RSS1 =", deviance(mc1), " b0 =", round(coef(mc0), 3),
    " RSS0 =", deviance(mc0), "\n")
print(anova(mc0, mc1))
cat("各组斜率分开拟合：", round(sapply(split(a, a$method), function(g) coef(lm(y ~ x, g))[2]), 3), "\n")

cat("\n===== 6.7.1 PLOS Medicine（表 6.19–6.21）=====\n")
P <- PLOS
cat("N =", nrow(P), " authors>30:", sum(P$authors > 30), " max:", max(P$authors), "\n")
l1 <- lm(nchar ~ authors, data = P); q1 <- lm(nchar ~ authors + I(authors^2), data = P)
print(round(summary(l1)$coefficients[, 1:2], 3)); print(round(summary(q1)$coefficients[, 1:2], 3))
print(anova(l1, q1))
x <- P$authors / 30
for (pw in c(-2, -1, -0.5, 0, 0.5, 1, 2, 3)) {
  xt <- if (pw == 0) log(x) else x^pw
  cat(sprintf("p=%5.1f  RSS=%.0f\n", pw, deviance(lm(P$nchar ~ xt))))
}
