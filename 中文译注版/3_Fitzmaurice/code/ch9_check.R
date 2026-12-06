# 第 9 章复算：Six Cities 研究 Topeka 女孩肺功能（表 9.1、9.2，9.6 节正文的数字）
# 数据：R 包 ala2e 的 fev1；响应 y = log(FEV1 / 身高^2) = logfev1 - 2 log(ht)
# 在 code/ 目录下运行：Rscript ch9_check.R > ch9_check.out
library(ala2e); library(nlme)
data(fev1)
fev1$y <- fev1$logfev1 - 2 * log(fev1$ht)
cat("全部：观测", nrow(fev1), "，女孩", length(unique(fev1$id)), "\n")
o <- which.min(fev1$y)
cat("最低值：id", fev1$id[o], "，y =", round(fev1$y[o], 3), "，该女孩的观测数",
    sum(fev1$id == fev1$id[o]), "；其余观测 y 的范围", round(range(fev1$y[-o]), 3), "\n")
d <- fev1[-o, ]
cat("删去后：观测", nrow(d), "，女孩", length(unique(d$id)), "（原书 1993、299）\n")
d$fid <- factor(d$id, levels = unique(d$id))

# ---- 表 9.1：固定效应模型（每名女孩一个截距），OLS ----
fe <- lm(y ~ 0 + fid + age, data = d)
s <- summary(fe)$coefficients
cat("\n== 表 9.1（原书 ID1 -0.399 0.0252；ID2 -0.302 0.0238；ID3 -0.243 0.0223；Age×100 2.982 0.0480，Z 62.15）\n")
tab <- rbind(s[1:3, 1:3], age_x100 = s["age", 1:3] * c(100, 100, 1))
print(round(tab, 4))

# ---- 表 9.2：随机截距模型，REML（SAS PROC MIXED 默认）----
re <- lme(y ~ age, random = ~ 1 | id, data = d, method = "REML")
cat("\n== 表 9.2（原书 截距 -0.355 0.0082；Age×100 2.981 0.0473；σb²×100 0.931 (0.0849)；σe²×100 0.419 (0.0144)）\n")
print(round(summary(re)$tTable[, c(1, 2, 4)] * c(1, 100, 1, 100, 1, 1), 4))
vc <- as.numeric(VarCorr(re)[, "Variance"])
cat("σb² ×100 =", round(100 * vc[1], 3), "；σe² ×100 =", round(100 * vc[2], 3), "\n")
# 方差成分的标准误：由 lme 的 apVar（log 标准差尺度）用 delta 法换算
ap <- re$apVar; th <- attr(ap, "Pars")
g <- diag(2 * exp(2 * th))                       # d(sigma^2)/d(log sigma) = 2 sigma^2
cat("方差成分标准误 ×100：", round(100 * sqrt(diag(g %*% ap %*% g)), 4), "\n")

# ---- 9.6 节：个体间变异所占比例与权重 w ----
ry <- vc[1] / sum(vc)
# 原书的 ρx = 0.172 是年龄的个体间平方和占总平方和的比例；ρy = 0.69 则来自上面随机截距模型的方差成分
ssb <- function(v) { m <- ave(v, d$id); sum((m - mean(v))^2) / sum((v - mean(v))^2) }
rx <- ssb(d$age)
ax <- lme(age ~ 1, random = ~ 1 | id, data = d, method = "REML")
vx <- as.numeric(VarCorr(ax)[, "Variance"])
cat("年龄：SSB/SST =", round(rx, 3), "；随机截距模型的个体间方差比例 =", round(vx[1] / sum(vx), 3),
    "；响应：SSB/SST =", round(ssb(d$y), 3), "\n")
nbar <- nrow(d) / length(unique(d$id))
w <- (1 - ry) * rx / ((1 - ry) + nbar * ry * (1 - rx))
cat("\nρy =", round(ry, 3), "（原书 0.69）；ρx =", round(rx, 3), "（原书 0.172）；n̄ =", round(nbar, 2),
    "（原书 6.67）；w =", round(w, 4), "（原书 0.013）\n")
cat("用原书的三个数代入：w =", round((1 - 0.69) * 0.172 / ((1 - 0.69) + 6.67 * 0.69 * (1 - 0.172)), 4), "\n")

# ---- 9.6 节：把年龄分成个体内与个体间两部分 ----
d$agebar <- ave(d$age, d$id); d$agedev <- d$age - d$agebar
dec <- lme(y ~ agedev + agebar, random = ~ 1 | id, data = d, method = "REML")
tt <- summary(dec)$tTable
cat("\n个体内（纵向）β_L ×100 =", round(100 * tt["agedev", 1], 3), "（SE", round(100 * tt["agedev", 2], 4),
    "；原书 2.982、0.0480）\n个体间（横断面）β_C ×100 =", round(100 * tt["agebar", 1], 3), "（SE",
    round(100 * tt["agebar", 2], 4), "；原书 2.923、0.2901）\n")
L <- c(0, 1, -1); b <- fixef(dec); V <- vcov(dec)
chi <- drop((L %*% b)^2 / (L %*% V %*% L))
cat("H0: β_L = β_C 的 Wald 卡方 =", round(chi, 3), "，P =", round(pchisq(chi, 1, lower.tail = FALSE), 3), "（原书 0.04，P > 0.80）\n")

# ---- 9.6 节：随机截距加随机斜率 ----
rs <- lme(y ~ age, random = ~ age | id, data = d, method = "REML", control = lmeControl(opt = "optim"))
cat("\n随机截距与斜率：Age×100 =", round(100 * fixef(rs)[2], 3), "（SE", round(100 * sqrt(vcov(rs)[2, 2]), 4),
    "；原书 3.010、0.0661）\n")

# ---- 补充图数据 ----
dir.create("ch910_data", showWarnings = FALSE)
gm <- aggregate(cbind(age, y) ~ id, d, mean)
write.csv(gm, "ch910_data/fev1_subject_means.csv", row.names = FALSE)
write.csv(transform(d[, c("id", "age", "y")], agedev = d$agedev, ydev = d$y - ave(d$y, d$id)),
          "ch910_data/fev1_centered.csv", row.names = FALSE)
write.csv(data.frame(rx = rx, ry = ry, nbar = nbar, w = w,
                     bL = 100 * tt["agedev", 1], bC = 100 * tt["agebar", 1], bRE = 100 * fixef(re)[2]),
          "ch910_data/fev1_summary.csv", row.names = FALSE)
