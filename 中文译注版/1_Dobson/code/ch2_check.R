# Dobson & Barnett 第 4 版第 2 章：复算例题中的数字
# 运行：Rscript code/ch2_check.R
library(dobson)

## ---- 2.2.1 慢性病（表 2.1、表 2.2、式 (2.3)–(2.5)） ----
data(chronic)
y1 <- chronic$number[chronic$place == "town"]
y2 <- chronic$number[chronic$place == "country"]
cat("表 2.1  town:   n =", length(y1), " mean =", round(mean(y1), 3),
    " sd =", round(sd(y1), 3), " var =", round(var(y1), 3), "\n")
cat("表 2.1  country: n =", length(y2), " mean =", round(mean(y2), 3),
    " sd =", round(sd(y2), 3), " var =", round(var(y2), 3), "\n")

y <- c(y1, y2)
th  <- mean(y)                      # 模型 (2.1)
th1 <- mean(y1); th2 <- mean(y2)    # 模型 (2.2)
l0 <- sum(dpois(y, th, log = TRUE))
l1 <- sum(dpois(y1, th1, log = TRUE)) + sum(dpois(y2, th2, log = TRUE))
cat(sprintf("theta-hat = %.3f, l0 = %.4f (书 -68.3868)\n", th, l0))
cat(sprintf("theta1 = %.3f, theta2 = %.3f, l1 = %.4f (书 -67.0230)\n", th1, th2, l1))

# 表 2.2：各取值的频数与标准化残差
for (g in list(list("town", y1, th1), list("country", y2, th2))) {
  v <- sort(unique(g[[2]]))
  print(data.frame(group = g[[1]], y = v, freq = as.vector(table(g[[2]])),
                   r_model21 = round((v - th) / sqrt(th), 3),
                   r_model22 = round((v - g[[3]]) / sqrt(g[[3]]), 3)))
}
X2_21 <- sum((y - th)^2 / th)
X2_22 <- sum((y1 - th1)^2 / th1) + sum((y2 - th2)^2 / th2)
cat(sprintf("sum r^2: 模型 (2.1) %.3f (书 46.759, df 48); 模型 (2.2) %.3f (书 43.659, df 47); 差 %.2f\n",
            X2_21, X2_22, X2_21 - X2_22))
# 书中用表 2.2 里取三位小数的残差相乘相加；用未舍入的残差得到的值可能在第 3 位小数上不同。

## ---- 2.2.2 出生体重与孕龄（表 2.4–2.6、F 检验） ----
data(birthweight)
bw <- data.frame(
  sex = factor(rep(c("boy", "girl"), each = 12), levels = c("boy", "girl")),
  age = c(birthweight[["boys gestational age"]], birthweight[["girls gestational age"]]),
  wt  = c(birthweight[["boys weight"]], birthweight[["girls weight"]]))

# 表 2.4：分组汇总
print(aggregate(cbind(sum_x = age, sum_y = wt, sum_x2 = age^2, sum_y2 = wt^2, sum_xy = age * wt) ~ sex,
                data = bw, FUN = sum))

# 模型 (2.6)：截距不同、斜率相同；模型 (2.7)：截距和斜率都不同
m6 <- lm(wt ~ 0 + sex + age, data = bw)
m7 <- lm(wt ~ 0 + sex + sex:age, data = bw)
cat("\n表 2.5 模型 (2.6)：\n"); print(round(coef(m6), 3))
cat("S0-hat =", round(deviance(m6), 1), "(书 658770.8)\n")
cat("表 2.5 模型 (2.7)：\n"); print(round(coef(m7), 3))
cat("S1-hat =", round(deviance(m7), 1), "(书 652424.5)\n")

# 表 2.6：拟合值
print(data.frame(bw, fit26 = round(fitted(m6), 1), fit27 = round(fitted(m7), 1)))

# F 检验：(S0 - S1)/1 ÷ S1/20
Fv <- (deviance(m6) - deviance(m7)) / 1 / (deviance(m7) / 20)
cat(sprintf("\nF = %.3f (书 0.19), P = %.3f\n", Fv, pf(Fv, 1, 20, lower.tail = FALSE)))
print(anova(m6, m7))
