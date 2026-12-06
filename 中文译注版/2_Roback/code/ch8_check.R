# Roback 第 8 章复算：音乐表演焦虑数据，模型 A–F、表 8.3、伪 R^2、似然比检验
# 运行：cd src/2_Roback/_repo && Rscript ../../../2_Roback/code/ch8_check.R
suppressPackageStartupMessages({library(tidyverse); library(lme4)})
music <- read.csv("data/musicdata.csv") %>%
  mutate(orch = ifelse(instrument == "orchestral instrument", 1, 0),
         large = ifelse(perform_type == "Large Ensemble", 1, 0),
         students = ifelse(audience == "Student(s)", 1, 0),
         juried = ifelse(audience == "Juried Recital", 1, 0),
         public = ifelse(audience == "Public Performance", 1, 0),
         solo = ifelse(perform_type == "Solo", 1, 0),
         previous = diary - 1)
cat("观测数", nrow(music), " 人数", n_distinct(music$id), "\n")
pct <- function(x) round(100 * prop.table(table(x)), 1)
print(pct(music$perform_type)); print(pct(music$audience)); print(pct(music$memory))
lev2 <- music %>% group_by(id) %>% slice(1) %>% ungroup()
print(table(lev2$gender)); print(table(lev2$instrument))
mna <- music %>% group_by(id) %>% summarise(m = mean(na), n = n())
cat("平均 NA 范围:", round(range(mna$m), 1), " 每人日记数范围:", range(mna$n), "\n")
cat("从未参加大型合奏的人数:", sum(tapply(music$large, music$id, sum) == 0), "\n")

cat("\n== 忽略结构的 LLSR（modelc0）==\n")
c0 <- lm(na ~ orch + large + orch:large, data = music); print(round(coef(summary(c0)), 4))
cat("R2 =", round(summary(c0)$r.squared, 5), " sigma =", round(summary(c0)$sigma, 3), "\n")

cat("\n== 22 号演奏者 ==\n")
r22 <- lm(na ~ large, data = filter(music, id == 22)); print(round(coef(summary(r22)), 4))
cat("R2 =", round(summary(r22)$r.squared, 4), " sigma =", round(summary(r22)$sigma, 2), "\n")

cat("\n== 两阶段 ==\n")
two <- music %>% group_by(id) %>%
  summarise(int = coef(lm(na ~ large))[1], rate = coef(lm(na ~ large))[2],
            orch = first(orch), n = n(), nlarge = sum(large))
print(summary(two$int)); print(summary(two$rate))
cat("截距—斜率相关 r =", round(cor(two$int, two$rate, use = "pairwise.complete.obs"), 3), "\n")
mi <- lm(int ~ orch, data = two); mr <- lm(rate ~ orch, data = two)
print(round(coef(summary(mi)), 3)); print(round(coef(summary(mr)), 3))
lv <- music %>% group_by(id) %>% slice(n()) %>% ungroup()
cat("LVCF:\n"); print(round(coef(summary(lm(na ~ orch, data = lv))), 2))

cat("\n== 模型 A ==\n")
mA <- lmer(na ~ 1 + (1 | id), REML = TRUE, data = music)
print(VarCorr(mA), comp = c("Variance", "Std.Dev.")); print(coef(summary(mA)))
vA <- as.data.frame(VarCorr(mA))$vcov
cat("ICC =", round(vA[1] / sum(vA), 4), "\n")

cat("\n== 模型 B ==\n")
mB <- lmer(na ~ large + (large | id), data = music)
print(VarCorr(mB), comp = c("Variance", "Std.Dev.")); print(coef(summary(mB)))
cat("\n== 模型 C ==\n")
mC <- lmer(na ~ orch + large + orch:large + (large | id), data = music)
print(VarCorr(mC), comp = c("Variance", "Std.Dev.")); print(coef(summary(mC)))
cat("REML 准则:", REMLcrit(mC), "\n")
mCml <- update(mC, REML = FALSE)
cat("ML 拟合: AIC", AIC(mCml), " BIC", BIC(mCml), " logLik", logLik(mCml), " deviance", deviance(mCml), "\n")
vc <- function(m) { d <- as.data.frame(VarCorr(m)); setNames(d$vcov, paste(d$var1, d$var2)) }
vB <- vc(mB); vC <- vc(mC)
cat("伪R2 L1 (A->B):", round((vA[2] - vB["NA NA"]) / vA[2], 4), "\n")
cat("伪R2 L2u (B->C):", round((vB["(Intercept) NA"] - vC["(Intercept) NA"]) / vB["(Intercept) NA"], 4),
    " 伪R2 L2v:", round((vB["large NA"] - vC["large NA"]) / vB["large NA"], 4), "\n")
cat("用一位小数代入书中公式: (6.33-5.66)/6.33 =", round((6.33-5.66)/6.33, 3),
    " (0.74-0.45)/0.74 =", round((0.74-0.45)/0.74, 3), " (22.5-21.8)/22.5 =", round((22.5-21.8)/22.5, 3), "\n")

cat("\n== 模型 C2 ==\n")
mC2 <- lmer(na ~ orch + large + orch:large + (1 | id), data = music)
print(VarCorr(mC2), comp = c("Variance", "Std.Dev.")); print(coef(summary(mC2)))
print(AIC(mC, mC2)); print(BIC(mC, mC2))

cat("\n== 模型 D ==\n")
mD <- lmer(na ~ orch + mpqnem + large + orch:large + mpqnem:large + (large | id), data = music)
print(VarCorr(mD), comp = c("Variance", "Std.Dev.")); print(coef(summary(mD)))
cat("NEM 最小值", min(lev2$mpqnem), " 人均 NEM 均值", round(mean(lev2$mpqnem), 2),
    " 观测级 NEM 均值", round(mean(music$mpqnem), 2), "\n")
print(anova(mD, mC, test = "Chisq"))
mD1 <- lmer(na ~ orch + mpqnem + large + orch:large + (large | id), data = music)
print(anova(mD, mD1, test = "Chisq"))
cat("ML AIC/BIC: C", AIC(mCml), BIC(mCml), " D", AIC(update(mD, REML = FALSE)), BIC(update(mD, REML = FALSE)), "\n")

cat("\n== 模型 E ==\n")
music <- music %>% mutate(cmpqnem = mpqnem - mean(mpqnem))
mE <- lmer(na ~ orch + cmpqnem + large + orch:large + cmpqnem:large + (large | id), REML = TRUE, data = music)
print(round(coef(summary(mE)), 5))

cat("\n== 模型 F ==\n")
mF <- lmer(na ~ previous + students + juried + public + solo + mpqpem + mpqab + orch + mpqnem +
             mpqnem:solo + (previous + students + juried + public + solo | id), REML = TRUE, data = music)
print(VarCorr(mF), comp = c("Variance", "Std.Dev.")); print(round(coef(summary(mF)), 5))
fe <- fixef(mF); cat("独奏时 NEM 斜率 =", round(fe["mpqnem"] + fe["solo:mpqnem"], 3),
                     " 增幅比例 =", round(fe["solo:mpqnem"] / fe["mpqnem"], 3), "\n")

# 补充图用数据：两阶段 OLS 截距/斜率与模型 B 的经验贝叶斯估计
eb <- coef(mB)$id %>% rownames_to_column("id") %>% mutate(id = as.integer(id)) %>%
  rename(eb_int = `(Intercept)`, eb_slope = large)
out <- two %>% left_join(eb, by = "id")
write.csv(out, "../../../2_Roback/code/ch8_shrink.csv", row.names = FALSE)
cat("\n已写出 ch8_shrink.csv（", nrow(out), "行）\n")
