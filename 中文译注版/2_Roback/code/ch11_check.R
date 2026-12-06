# Roback & Legler 第 11 章（多层广义线性模型，大学篮球裁判）复算
# 运行：cd 2_Roback/code && taskpolicy -b Rscript ch11_check.R > ch11_check.out 2>&1
# 单核，约 3–5 分钟（模型 B3、B6 较慢）。参数自助法不重跑，读书稿保存的结果（每个 100 次）。
suppressPackageStartupMessages({library(lme4); library(dplyr)})
options(width = 110)
repo <- "../../src/2_Roback/_repo"
dat <- "ch11_data"; dir.create(dat, showWarnings = FALSE)
refdata <- read.csv(file.path(repo, "data/basketball0910.csv"))
pct <- function(x) sprintf("%.1f%%", 100 * x)

## 11.3.1–11.3.2 探索性分析
cat("维数", dim(refdata), "；比赛", length(unique(refdata$game)),
    "；主队", length(unique(refdata$hometeam)), "；客队", length(unique(refdata$visitor)), "\n")
for (v in c("time", "score.diff", "foul.diff"))
  cat(sprintf("%-10s 均值 %.2f  SD %.2f\n", v, mean(refdata[[v]]), sd(refdata[[v]])))
cat("判给主队", pct(mean(refdata$foul.home)), "；主队领先", pct(mean(refdata$lead.home)), "\n")
print(round(prop.table(table(refdata$foul.type)), 3))
print(with(refdata, tapply(foul.diff, foul.home, mean)))
for (v in c("lead.home", "previous.foul.home", "foul.type"))   # 图 11.3 的百分比
  print(round(100 * tapply(refdata$foul.home, refdata[[v]], mean), 1))
og <- refdata %>% group_by(game) %>% slice(1) %>% ungroup()
hpg <- sort(table(refdata$hometeam) / table(og$hometeam), decreasing = TRUE)
vpg <- sort(table(refdata$visitor) / table(og$visitor), decreasing = TRUE)
dpg <- sort((table(refdata$hometeam) / table(og$hometeam))[names(hpg)] -
            (table(refdata$visitor) / table(og$visitor))[names(hpg)], decreasing = TRUE)
cat("表 11.2 主队前/后 3：\n"); print(round(c(head(hpg, 3), tail(hpg, 3)), 1))
cat("客队前/后 3：\n"); print(round(c(head(vpg, 3), tail(vpg, 3)), 1))
cat("差值前/后 3：\n"); print(round(c(head(dpg, 3), tail(dpg, 3)), 1))
write.csv(as.data.frame(table(home = og$hometeam, visitor = og$visitor)),
          file.path(dat, "pairs.csv"), row.names = FALSE)

## 11.4.1 单层 logistic 回归
mod0 <- glm(foul.home ~ foul.diff + score.diff + lead.home + time + foul.diff:time + lead.home:time,
            family = binomial, data = refdata)
print(round(coef(summary(mod0)), 4)); cat("残差偏差", deviance(mod0), "df", df.residual(mod0), "\n")

## 11.4.2 两阶段：第 110 场与逐场回归
g110 <- filter(refdata, game == 110)
l110 <- glm(foul.home ~ foul.diff, family = binomial, data = g110)
cat("第 110 场：犯规数", nrow(g110), "\n"); print(round(coef(summary(l110)), 4))
cat(sprintf("e^a = %.4f, 1/e^a = %.0f, 1/e^b = %.2f\n", exp(coef(l110)[1]),
            1 / exp(coef(l110)[1]), 1 / exp(coef(l110)[2])))
pg <- do.call(rbind, lapply(split(refdata, refdata$game), function(d) {
  f <- suppressWarnings(glm(foul.home ~ foul.diff, family = binomial, data = d))
  data.frame(game = d$game[1], n = nrow(d), int = coef(f)[1], rate = coef(f)[2])
}))
cat("逐场截距：\n"); print(summary(pg$int)); cat("逐场斜率：\n"); print(summary(pg$rate))
cat("斜率为 NA 的比赛", sum(is.na(pg$rate)), "\n")

## 11.4.3 统一的多层模型
model.b1 <- glmer(foul.home ~ foul.diff + (foul.diff | game), family = binomial, data = refdata)
print(VarCorr(model.b1), comp = c("Variance", "Std.Dev.")); print(round(coef(summary(model.b1)), 4))
cat("AIC", AIC(model.b1), "BIC", BIC(model.b1), "；isSingular", isSingular(model.b1), "\n")
# 奇异拟合：lme4 2.x 不计算 Hessian，summary 的标准误来自 RX 近似（方差参数视为已知），与书（旧版、Hessian）不同
cat("B1 的 Hessian 是否可用", !is.null(model.b1@optinfo$derivs), "\n")
mod0a <- glm(foul.home ~ foul.diff, family = binomial, data = refdata)
print(round(coef(summary(mod0a)), 4)); cat("残差偏差", deviance(mod0a), "\n")
cat(sprintf("1/e^b：多层 %.3f，单层 %.3f\n", 1 / exp(fixef(model.b1)[2]), 1 / exp(coef(mod0a)[2])))
# 补充：犯规差分解为场内偏离与场均值（解释多层与单层斜率之差）
refdata <- refdata %>% group_by(game) %>%
  mutate(fd.mean = mean(foul.diff), fd.within = foul.diff - fd.mean) %>% ungroup() %>% as.data.frame()
mwb <- glmer(foul.home ~ fd.within + fd.mean + (1 | game), family = binomial, data = refdata)
mwb0 <- glm(foul.home ~ fd.within + fd.mean, family = binomial, data = refdata)
cat("场内/场间分解（多层）：\n"); print(round(coef(summary(mwb)), 4))
cat("场内/场间分解（单层）：\n"); print(round(coef(summary(mwb0)), 4))
gm <- refdata %>% group_by(game) %>% summarise(n = n(), fd.mean = mean(foul.diff), ph = mean(foul.home))
write.csv(gm, file.path(dat, "gamemeans.csv"), row.names = FALSE)
write.csv(rbind(data.frame(model = "glmer", term = rownames(coef(summary(mwb))), coef(summary(mwb))[, 1:2]),
                data.frame(model = "glm", term = rownames(coef(summary(mwb0))), coef(summary(mwb0))[, 1:2]),
                data.frame(model = "glmer_b1", term = names(fixef(model.b1)), Estimate = fixef(model.b1),
                           Std..Error = sqrt(diag(vcov(model.b1)))),
                data.frame(model = "glm_0a", term = names(coef(mod0a)), coef(summary(mod0a))[, 1:2])),
          file.path(dat, "withinbetween.csv"), row.names = FALSE)

## 11.5 交叉随机效应：按主队的两阶段与模型 A3
ph <- do.call(rbind, lapply(split(refdata, refdata$hometeam), function(d) {
  f <- glm(foul.home ~ foul.diff, family = binomial, data = d)
  data.frame(team = d$hometeam[1], int = coef(f)[1], rate = coef(f)[2])
}))
cat(sprintf("按主队：截距均值 %.2f sd %.2f；斜率均值 %.2f sd %.2f\n",
            mean(ph$int), sd(ph$int), mean(ph$rate), sd(ph$rate)))
cat("每队犯规数 / 每场犯规数：", round(mean(table(refdata$hometeam)), 1), "/",
    round(mean(table(refdata$game)), 1), "\n")
model.a1 <- glmer(foul.home ~ foul.diff + (1 | game), family = binomial, data = refdata)
cat("模型 A1：\n"); print(round(coef(summary(model.a1)), 4))
model.a3 <- glmer(foul.home ~ foul.diff + (1 | game) + (1 | hometeam) + (1 | visitor),
                  family = binomial, data = refdata)
print(VarCorr(model.a3), comp = c("Variance", "Std.Dev.")); print(coef(summary(model.a3)))
cat("AIC", AIC(model.a3), "BIC", BIC(model.a3), "\n")
cat(sprintf("1/e^a0 = %.3f, p 主 = %.3f；1/e^b0 = %.3f\n", 1 / exp(fixef(model.a3)[1]),
            plogis(fixef(model.a3)[1]), 1 / exp(fixef(model.a3)[2])))

## 11.6 方差占比与模型比较
va3 <- sapply(VarCorr(model.a3), function(x) x[1])
cat("模型 A3 方差占比（未取整）："); print(round(100 * va3 / sum(va3), 1))
cat("按取整值 0.1716/0.0681/0.0232："); print(round(100 * c(0.1716, 0.0681, 0.0232) / 0.2629, 1))
print(anova(model.a3, model.a1, test = "Chisq"))
model.b3 <- glmer(foul.home ~ foul.diff + (1 | game) + (1 | hometeam) + (1 | visitor) +
                    (0 + foul.diff | game) + (0 + foul.diff | hometeam) + (0 + foul.diff | visitor),
                  family = binomial, data = refdata)
print(VarCorr(model.b3), comp = c("Variance")); print(anova(model.b3, model.a3))
model.b6 <- glmer(foul.home ~ foul.diff + (1 + foul.diff | game) + (1 + foul.diff | hometeam) +
                    (1 + foul.diff | visitor), family = binomial, data = refdata)
print(VarCorr(model.b6), comp = c("Variance")); print(anova(model.b6, model.a3))
cat("isSingular：B3", isSingular(model.b3), "B6", isSingular(model.b6), "\n")
cat(sprintf("P(chi2_6 > 6.49) = %.3f；P(chi2_3 > 0.349) = %.3f；P(chi2_2 > 16.074) = %.5f\n",
            pchisq(6.49, 6, lower.tail = FALSE), pchisq(0.349, 3, lower.tail = FALSE),
            pchisq(16.074, 2, lower.tail = FALSE)))
boots <- list()
for (f in c("modelaVS0a11", "modela3VSa11", "modela6VSa11")) {
  e <- new.env(); load(file.path(repo, "data", paste0(f, ".rda")), envir = e)
  nd <- attr(e$bRLRT, "nulldist"); obs <- e$bRLRT$Chisq[2]
  cat(sprintf("%s：B = %d，观测 %.3f，自助 p = %.2f（>= 观测者 %d 个），零值 %d 个，最大 %.2f\n",
              f, length(nd), obs, mean(nd >= obs), sum(nd >= obs), sum(nd < 1e-6), max(nd)))
  boots[[f]] <- data.frame(cmp = f, obs = obs, lrt = nd)
}
write.csv(do.call(rbind, boots), file.path(dat, "bootnull.csv"), row.names = FALSE)

## 11.7 模型 F
model.f <- glmer(foul.home ~ foul.diff + score.diff + lead.home + time + offensive + personal +
                   foul.diff:offensive + foul.diff:personal + foul.diff:time + lead.home:time +
                   (1 | game) + (1 | hometeam) + (1 | visitor), family = binomial, data = refdata)
print(VarCorr(model.f), comp = c("Variance", "Std.Dev.")); print(coef(summary(model.f)))
cat("AIC", AIC(model.f), "BIC", BIC(model.f), "\n")
b <- fixef(model.f)
cat(sprintf("e^a0 = %.3f（p = %.3f）；1/e^b0 = %.3f；e^g0 = %.3f；1/e^mu = %.3f；1/e^nu = %.3f；1/e^om = %.4f\n",
            exp(b[1]), plogis(b[1]), 1 / exp(b["foul.diff"]), exp(b["score.diff"]),
            1 / exp(b["foul.diff:offensive"]), 1 / exp(b["foul.diff:personal"]), 1 / exp(b["foul.diff:time"])))
s10 <- b["foul.diff"] + 10 * b["foul.diff:time"]
cat(sprintf("time=10：投篮 %.3f，进攻 %.3f，侵人 %.3f；time=0：投篮 %.3f\n", 1 / exp(s10),
            1 / exp(s10 + b["foul.diff:offensive"]), 1 / exp(s10 + b["foul.diff:personal"]),
            1 / exp(b["foul.diff"])))
vf <- sapply(VarCorr(model.f), function(x) x[1])
cat("模型 F 方差占比："); print(round(100 * vf / sum(vf), 1))
write.csv(data.frame(model = rep(c("A3", "F"), each = 3), grp = rep(names(va3), 2),
                     vcov = c(va3, vf[names(va3)])), file.path(dat, "varcomp.csv"), row.names = FALSE)

## 11.8 随机效应估计值
re <- ranef(model.f, condVar = TRUE)
rh <- data.frame(team = rownames(re$hometeam), est = re$hometeam[, 1],
                 se = sqrt(attr(re$hometeam, "postVar")[1, 1, ]))
rv <- data.frame(team = rownames(re$visitor), est = re$visitor[, 1],
                 se = sqrt(attr(re$visitor, "postVar")[1, 1, ]))
cat(sprintf("主队随机效应：SD %.3f（sigma_v = %.3f）；客队：SD %.3f（sigma_w = %.3f）\n",
            sd(rh$est), sqrt(vf["hometeam"]), sd(rv$est), sqrt(vf["visitor"])))
print(head(rh[order(-rh$est), ], 3)); print(tail(rh[order(-rh$est), ], 3))
tm <- merge(rh, rv, by = "team", suffixes = c(".home", ".vis"))
cat("主队效应与客队效应的相关", round(cor(tm$est.home, tm$est.vis), 3), "\n")
cat("主队效应 95% 区间不含 0 的球队数", sum(abs(rh$est) > 1.96 * rh$se), "\n")
write.csv(tm, file.path(dat, "teamre.csv"), row.names = FALSE)
