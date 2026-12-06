# 第 11 章补充图的数据导出（输出到 code/ch11_data/）。在 3_Fitzmaurice/code 下运行。
suppressMessages({library(ala2e); library(MASS); library(lme4)})
dir.create("ch11_data", showWarnings = FALSE)

## ---- BPD：按出生体重分组的观测比例与表 11.2 的拟合曲线 ----
data(bpd); bpd$bw <- bpd$weight / 100
m1 <- glm(bpd ~ bw, family = binomial, data = bpd)
br <- c(4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17.5)            # 百克
bpd$grp <- cut(bpd$bw, br, right = FALSE)
g <- aggregate(cbind(n = 1, y = bpd) ~ grp, bpd, sum)
g$mid <- aggregate(bw ~ grp, bpd, mean)$bw
write.csv(g, "ch11_data/bpd_groups.csv", row.names = FALSE)
grid <- data.frame(bw = seq(4, 17.5, by = 0.05))
pr <- predict(m1, grid, se.fit = TRUE)
grid$eta <- pr$fit; grid$se <- pr$se.fit; grid$p <- plogis(pr$fit)
lpm <- lm(bpd ~ bw, data = bpd); grid$lpm <- predict(lpm, grid)          # 线性概率模型（11.3.1 节提到的直线）
cat("线性概率模型：", round(coef(lpm), 4), "；预测概率在", round(100 * grid$bw[which(grid$lpm < 0)[1]]), "克以上为负\n")
write.csv(grid, "ch11_data/bpd_fit.csv", row.names = FALSE)
# IRLS：从 beta = 0 出发逐步迭代，记录每一步的系数与 -2 对数似然
X <- cbind(1, bpd$bw); y <- bpd$bpd; b <- c(0, 0); it <- NULL
for (k in 0:7) {
  eta <- drop(X %*% b); mu <- plogis(eta)
  it <- rbind(it, data.frame(iter = k, b1 = b[1], b2 = b[2], m2ll = -2 * sum(dbinom(y, 1, mu, log = TRUE))))
  w <- mu * (1 - mu); z <- eta + (y - mu) / w
  b <- solve(t(X) %*% (w * X), t(X) %*% (w * z))
}
write.csv(it, "ch11_data/bpd_irls.csv", row.names = FALSE)

## ---- CHD：16 个格子的观测率与表 11.5 模型的拟合率（每 1000 人年）----
data(chd)
p1 <- glm(chd ~ smoke + behavior + bp + offset(log(pyrs)), family = poisson, data = chd)
chd$rate <- 1000 * chd$chd / chd$pyrs; chd$fit <- 1000 * fitted(p1) / chd$pyrs
pa <- glm(chd ~ smoke + offset(log(pyrs)), family = poisson, data = chd)
chd$fit_a <- fitted(pa); chd$pres_a <- residuals(pa, "pearson"); chd$pres_full <- residuals(p1, "pearson")
write.csv(chd, "ch11_data/chd.csv", row.names = FALSE)
# 表 11.7 四种模型：吸烟 20 支的率比与 95% 置信区间（标准误按原书）
tab <- data.frame(model = c("a", "b", "c", "d"), est = c(0.0318, 0.0318, 0.0282, 0.0263),
                  se = c(0.0056, 0.0153, 0.0142, 0.0141))
tab$rr <- exp(20 * tab$est); tab$lo <- exp(20 * (tab$est - 1.96 * tab$se)); tab$hi <- exp(20 * (tab$est + 1.96 * tab$se))
write.csv(tab, "ch11_data/chd_models.csv", row.names = FALSE)

## ---- 关节炎：第 6 个月各组的累积比例与比例优势模型的拟合（年龄取均值）----
data(arthritis)
a <- subset(arthritis, !is.na(y4) & !is.na(age)); a$age10 <- a$age / 10
po <- polr(factor(y4) ~ age10 + trt, data = a, method = "logistic")
obs <- do.call(rbind, lapply(0:1, function(t) {
  yy <- a$y4[a$trt == t]; data.frame(trt = t, k = 1:4, cum = sapply(1:4, function(k) mean(yy <= k)), n = length(yy)) }))
am <- mean(a$age10)
obs$fit <- unlist(lapply(0:1, function(t) plogis(po$zeta - (coef(po)["age10"] * am + coef(po)["trt"] * t))))
write.csv(obs, "ch11_data/arthritis_cum.csv", row.names = FALSE)
cat("关节炎：平均年龄", round(10 * am, 1), "岁；截距", round(po$zeta, 3), "；Trt", round(-coef(po)["trt"], 4), "\n")
