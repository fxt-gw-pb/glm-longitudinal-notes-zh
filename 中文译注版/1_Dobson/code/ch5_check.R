# Dobson & Barnett 第 4 版第 5 章：复算例题中的数字
# 运行：Rscript code/ch5_check.R
library(dobson)

## ---- 5.6.3 Poisson 模型的偏差，表 5.1（数据为例 4.4） ----
data(poisson)
res.p <- glm(y ~ x, family = poisson(link = "identity"), data = poisson)
b <- coef(res.p); yhat <- fitted(res.p); y <- poisson$y
cat(sprintf("b1 = %.5f (书 7.45163), b2 = %.5f (书 4.93530)\n", b[1], b[2]))
tab <- data.frame(x = poisson$x, y = y, yhat = round(yhat, 5), ylog = round(y * log(y / yhat), 5))
print(tab)
cat(sprintf("Sum y = %d, Sum yhat = %.5f, Sum y log(y/yhat) = %.5f (书 0.94735)\n",
            sum(y), sum(yhat), sum(y * log(y / yhat))))
D <- 2 * (sum(y * log(y / yhat)) - sum(y - yhat))
cat(sprintf("D = %.4f (书 1.8947); glm 的 deviance = %.4f; df = %d\n", D, deviance(res.p), df.residual(res.p)))
cat(sprintf("chi2(7) 下侧 5%% 分位数 = %.3f；P(chi2(7) <= D) = %.3f\n",
            qchisq(0.05, 7), pchisq(D, 7)))

## ---- 5.7.1 正态线性模型的 F 检验（数据为 2.2.2 节出生体重） ----
S0 <- 658770.8; S1 <- 652424.5
Fv <- (S0 - S1) / 1 / (S1 / 20)
cat(sprintf("F = %.3f (书 0.19), P = %.3f\n", Fv, pf(Fv, 1, 20, lower.tail = FALSE)))
