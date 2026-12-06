# 第 11 章正文数字的 R 复算（数据来自 R 程序包 dobson 的 stroke.wide）
suppressMessages({library(dobson); library(nlme); library(geepack); library(lme4)})
options(width = 110)
w <- as.data.frame(stroke.wide)
long <- reshape(w, direction = "long", varying = paste0("week", 1:8), v.names = "ability",
                timevar = "time", times = 1:8, idvar = "Subject")
long <- long[order(long$Subject, long$time), ]
long$Group <- factor(long$Group)
write.csv(long, "code/data/stroke_long.csv", row.names = FALSE)

cat("\n===== 表 11.2 各周得分的相关系数 =====\n")
print(round(cor(w[, paste0("week", 1:8)]), 2))

cat("\n===== 表 11.3 朴素分析（所有观测视为独立）=====\n")
m1 <- lm(ability ~ Group + time, data = long)
m2 <- lm(ability ~ Group * time, data = long)
print(round(summary(m1)$coefficients[, 1:2], 3))
print(round(summary(m2)$coefficients[, 1:2], 3))
cat("sigma (模型 11.2) =", round(summary(m2)$sigma, 2), " 自由度", df.residual(m2), "\n")

cat("\n===== 表 11.4–11.6 数据归约：每人一条直线 =====\n")
fit1 <- t(sapply(split(long, long$Subject), function(d) {
  s <- summary(lm(ability ~ time, data = d))$coefficients
  c(a = s[1, 1], se.a = s[1, 2], b = s[2, 1], se.b = s[2, 2])
}))
ind <- data.frame(Subject = w$Subject, Group = factor(w$Group), fit1)
print(cbind(ind[, 1:2], round(ind[, -(1:2)], 3)))  # 第 23 人斜率标准误 0.33847，书印 0.339
ra <- lm(a ~ Group, data = ind); rb <- lm(b ~ Group, data = ind)
print(anova(ra)); print(anova(rb))
print(round(summary(ra)$coefficients[, 1:2], 3)); print(round(summary(rb)$coefficients[, 1:2], 3))
cat("截距差 C-A 精确值 =", round(coef(ra)[3], 4), "（书中表 11.5、11.7 印作 -0.018）\n")
cat("组内标准差：截距", round(summary(ra)$sigma, 3), " 斜率", round(summary(rb)$sigma, 3), "\n")

cat("\n===== 表 11.7 GEE（稳健标准误）与随机截距模型 =====\n")
for (cs in c("independence", "exchangeable", "ar1", "unstructured")) {
  g <- geeglm(ability ~ Group * time, family = gaussian, data = long, id = Subject,
              waves = time, corstr = cs)
  s <- summary(g)$coefficients
  # Stata 的稳健标准误多乘一个小样本因子 sqrt(N/(N-1))，N = 24 个病人
  cat(sprintf("%-13s", cs), paste(sprintf("%.3f (%.3f)", s[, 1], s[, 2] * sqrt(24 / 23)), collapse = "  "), "\n")
  print(summary(g)$corr[1:min(2, nrow(summary(g)$corr)), , drop = FALSE])
  cat("  尺度参数平方根 =", round(sqrt(summary(g)$dispersion$Estimate), 2), "\n")
}
re <- lme(ability ~ Group * time, data = long, random = ~ 1 | Subject, method = "ML")
s <- summary(re)$tTable
cat("随机截距（ML）", paste(sprintf("%.3f (%.3f)", s[, 1], s[, 2]), collapse = "  "), "\n")
# nlme 的 ML 标准误多乘了 sqrt(N/(N-p)) = sqrt(192/186)；lme4 的 ML 标准误与书一致
r4 <- lmer(ability ~ Group * time + (1 | Subject), data = long, REML = FALSE)
s4 <- summary(r4)$coefficients
cat("随机截距（lme4, ML）", paste(sprintf("%.3f (%.3f)", s4[, 1], s4[, 2]), collapse = "  "), "\n")
vc <- as.numeric(VarCorr(re)[, "Variance"])
cat("组内相关系数 =", round(vc[1] / sum(vc), 3), "\n")

cat("\n===== 表 11.8 不同相关结构的 AIC（gls，REML）=====\n")
g.ind <- gls(ability ~ Group * time, data = long, correlation = corIdent(form = ~ 1 | Subject))
g.exc <- gls(ability ~ Group * time, data = long, correlation = corCompSymm(form = ~ 1 | Subject))
g.ar1 <- gls(ability ~ Group * time, data = long, correlation = corAR1(form = ~ 1 | Subject))
g.un  <- gls(ability ~ Group * time, data = long, correlation = corSymm(form = ~ 1 | Subject))
a <- AIC(g.ind, g.exc, g.ar1, g.un); a$diff <- a$AIC - a["g.ar1", "AIC"]; print(round(a, 1))
cat("AR(1) rho =", round(coef(g.ar1$modelStruct$corStruct, unconstrained = FALSE), 3),
    " sigma =", round(g.ar1$sigma, 2), "\n")

cat("\n===== 补充：按式 (11.14) 加随机斜率（a_j 与 b_j 独立）=====\n")
rs <- lmer(ability ~ Group * time + (1 | Subject) + (0 + time | Subject), data = long, REML = FALSE)
s5 <- summary(rs)$coefficients
cat("随机截距+斜率（ML）", paste(sprintf("%.3f (%.3f)", s5[, 1], s5[, 2]), collapse = "  "), "\n")
print(VarCorr(rs)); print(anova(r4, rs))

# 供补充图用：每人的最小二乘直线、两种混合模型给出的个人直线
blup <- function(m) { cf <- coef(m)$Subject; g <- w$Group
  data.frame(Subject = as.numeric(rownames(cf)),
             a = cf[, "(Intercept)"] + ifelse(g == "B", cf[, "GroupB"], ifelse(g == "C", cf[, "GroupC"], 0)),
             b = cf[, "time"] + ifelse(g == "B", cf[, "GroupB:time"], ifelse(g == "C", cf[, "GroupC:time"], 0))) }
out <- data.frame(Subject = ind$Subject, Group = ind$Group, ols_a = ind$a, ols_b = ind$b,
                  ols_se_a = ind$se.a, ols_se_b = ind$se.b,
                  ri_a = blup(r4)$a, ri_b = blup(r4)$b, rs_a = blup(rs)$a, rs_b = blup(rs)$b)
write.csv(out, "code/data/stroke_subject_lines.csv", row.names = FALSE)
h <- as.data.frame(hepatitis); names(h) <- c("time", "censor", "group")
write.csv(h, "code/data/hepatitis.csv", row.names = FALSE)
