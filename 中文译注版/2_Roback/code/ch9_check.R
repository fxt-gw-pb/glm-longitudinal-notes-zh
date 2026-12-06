# Roback & Legler 第 9 章（两层纵向数据，特许学校）复算
# 运行：cd 2_Roback/code && taskpolicy -b Rscript ch9_check.R > ch9_check.out 2>&1
suppressPackageStartupMessages({library(lme4); library(nlme); library(dplyr); library(tidyr); library(readr)})
options(width = 110)
repo <- "../../src/2_Roback/_repo"
chart.wide <- read_csv(file.path(repo, "data/chart_wide_condense.csv"), show_col_types = FALSE)
cat("学校数", nrow(chart.wide), "\n")

## 9.3.2 缺失模式（表 9.2）：md.pattern 的替代
miss <- chart.wide %>% transmute(s0 = !is.na(MathAvgScore.0), s1 = !is.na(MathAvgScore.1),
                                 s2 = !is.na(MathAvgScore.2))
print(miss %>% count(s0, s1, s2) %>% arrange(desc(n)))
cat("缺失观测总数", sum(!miss), "；完整学校", sum(rowSums(miss) == 3), "\n")

chart.long <- chart.wide %>%
  pivot_longer(MathAvgScore.0:MathAvgScore.2, names_to = "key", values_to = "MathAvgScore") %>%
  mutate(year08 = as.numeric(sub("MathAvgScore\\.", "", key))) %>%
  arrange(schoolid, year08) %>%
  mutate(SchPctFree = schPctfree * 100, SchPctSped = schPctsped * 100, SchPctNonw = schPctnonw * 100)
chart.wide <- chart.wide %>% mutate(SchPctFree = schPctfree * 100)
cat("长格式行数", nrow(chart.long), "；非缺失", sum(!is.na(chart.long$MathAvgScore)), "\n")

## 9.3.3 描述：三年平均
chart.wide <- chart.wide %>% mutate(mean3yr = rowMeans(cbind(MathAvgScore.0, MathAvgScore.1, MathAvgScore.2), na.rm = TRUE))
print(summary(chart.wide$mean3yr))
print(tapply(chart.wide$mean3yr, chart.wide$charter, summary))
print(tapply(chart.wide$mean3yr, chart.wide$urban, summary))

## 9.4.1 两阶段：每校 OLS
ols <- chart.long %>% filter(!is.na(MathAvgScore)) %>% group_by(schoolid) %>%
  group_modify(~{ f <- lm(MathAvgScore ~ year08, data = .x)   # 只有 1 个观测时截距 = 该成绩，斜率为 NA
    tibble(int = coef(f)[1], rate = coef(f)[2],
           r2 = if (nrow(.x) > 2) summary(f)$r.squared else NA_real_, n = nrow(.x)) }) %>% ungroup()
cat("两阶段：学校数", nrow(ols), "；观测数分布\n"); print(table(ols$n))
cat("截距（618 所）均值", round(mean(ols$int), 2), " SD", round(sd(ols$int), 2), "\n")
cat("斜率（", sum(!is.na(ols$rate)), "所）均值", round(mean(ols$rate, na.rm = TRUE), 2),
    " SD", round(sd(ols$rate, na.rm = TRUE), 2), "\n")
cat("截距—斜率相关", round(cor(ols$int, ols$rate, use = "complete.obs"), 3), "\n")
w2 <- chart.wide %>% select(schoolid, charter, SchPctFree) %>% right_join(ols, by = "schoolid")
print(w2 %>% group_by(charter) %>% summarise(n = n(), mint = mean(int), mrate = mean(rate, na.rm = TRUE)))

## 9.5 初始模型
fit <- function(f, reml = TRUE) lmer(f, REML = reml, data = chart.long)
show <- function(m, nm) {
  cat("\n==========", nm, "==========\n")
  print(VarCorr(m), comp = c("Variance", "Std.Dev."))
  print(round(coef(summary(m)), 4))
  cat("AIC =", round(AIC(m), 2), " BIC =", round(BIC(m), 2), " logLik =", round(as.numeric(logLik(m)), 2),
      " deviance(REML crit) =", round(-2 * as.numeric(logLik(m)), 2), "\n")
}
model.a <- fit(MathAvgScore ~ 1 + (1 | schoolid)); show(model.a, "Model A")
va <- as.data.frame(VarCorr(model.a))$vcov
cat("ICC =", va[1] / sum(va), "\n")
model.b <- fit(MathAvgScore ~ year08 + (year08 | schoolid)); show(model.b, "Model B")
vb <- as.data.frame(VarCorr(model.b))
cat("Pseudo R2_L1 (A->B) =", (va[2] - vb$vcov[4]) / va[2], "\n")
model.b1 <- fit(MathAvgScore ~ year08 + (1 | schoolid)); show(model.b1, "Model B1")
chart.long <- chart.long %>% mutate(yearc = year08 - 1, yearc2 = yearc^2,
                                    year0809 = as.numeric(year08 == 1), year0810 = as.numeric(year08 == 2))
model.b2 <- fit(MathAvgScore ~ yearc + yearc2 + (1 | schoolid)); show(model.b2, "Model B2 二次")
model.b6 <- fit(MathAvgScore ~ year0809 + year0810 + (1 | schoolid)); show(model.b6, "Model B6 分段")

## 9.6 建模
model.c <- fit(MathAvgScore ~ charter + year08 + charter:year08 + (year08 | schoolid)); show(model.c, "Model C")
vc <- as.data.frame(VarCorr(model.c))
cat("Pseudo R2 L2 截距 (B->C) =", (vb$vcov[1] - vc$vcov[1]) / vb$vcov[1],
    "; 斜率 =", (vb$vcov[2] - vc$vcov[2]) / vb$vcov[2], "\n")
model.d2 <- fit(MathAvgScore ~ charter + SchPctFree + year08 + charter:year08 + SchPctFree:year08 + (year08 | schoolid))
show(model.d2, "Model D (d2)")
vd <- as.data.frame(VarCorr(model.d2))
cat("Pseudo R2 L2 截距 (C->D) =", (vc$vcov[1] - vd$vcov[1]) / vc$vcov[1],
    "; 斜率 =", (vc$vcov[2] - vd$vcov[2]) / vc$vcov[2], "\n")
model.d2ml <- update(model.d2, REML = FALSE); model.cml <- update(model.c, REML = FALSE)
print(anova(model.d2ml, model.cml))
model.f2 <- fit(MathAvgScore ~ charter + urban + SchPctFree + SchPctSped + charter:year08 + urban:year08 +
                  SchPctSped:year08 + year08 + (year08 | schoolid)); show(model.f2, "Model F")
model.f0 <- fit(MathAvgScore ~ charter + urban + SchPctFree + SchPctSped + charter:year08 + urban:year08 +
                  SchPctSped:year08 + year08 + (1 | schoolid)); show(model.f0, "Model F0")
cat("\n--- anova(F, F0)（默认 ML 重拟合）---\n"); print(anova(model.f2, model.f0, test = "Chisq"))
cat("\n--- REML 差异（不重拟合）---\n"); print(anova(model.f2, model.f0, refit = FALSE))

## 9.6.4 参数自助法：单次示例（book seed 3333）和书中存档的 1000 次结果
model.f2ml <- update(model.f2, REML = FALSE); model.f0ml <- update(model.f0, REML = FALSE)
set.seed(3333)
d <- drop(simulate(model.f0ml))
m2 <- refit(model.f2ml, newresp = d); m1 <- refit(model.f0ml, newresp = d)
print(anova(m2, m1, test = "Chisq"))
load(file.path(repo, "data/modelFvsF0.rda"))
print(bRLRT)
nl <- attr(bRLRT, "nulldist")
cat("自助法零分布：n =", length(nl), " 均值 =", mean(nl), " P(>=0.3376) =", mean(nl >= 0.3376),
    " P(>0.3376) =", mean(nl > 0.3376), "\n")
cat("卡方(2) p =", pchisq(0.3376, 2, lower.tail = FALSE), "；0.5chi1+0.5chi2 p =",
    0.5 * pchisq(0.3376, 1, lower.tail = FALSE) + 0.5 * pchisq(0.3376, 2, lower.tail = FALSE), "\n")
cat("零分布中 < 0.01 的比例 =", mean(nl < 0.01), "\n")
saveRDS(nl, "ch9_nullLRT.rds")

## 9.7.1 模型 C 隐含的协方差阵（lmer）
s <- as.data.frame(VarCorr(model.c))
sig <- s$vcov[4]; sig0 <- s$vcov[1]; sig1 <- s$vcov[2]; sig01 <- s$vcov[3]
t <- 0:2
V <- outer(t, t, function(a, b) sig0 + (a + b) * sig01 + a * b * sig1) + diag(sig, 3)
cat("\n模型 C 隐含 Cov(Y_i):\n"); print(round(V, 2)); print(round(cov2cor(V), 4))
cat("rho_uv =", s$sdcor[3], "\n")
# 不相关随机效应（sig01 = 0）
V0 <- outer(t, t, function(a, b) sig0 + a * b * sig1) + diag(sig, 3)
print(round(V0, 2)); print(round(cov2cor(V0), 4))
# 样本协方差（完整学校）
cc <- chart.wide %>% select(MathAvgScore.0:MathAvgScore.2) %>% na.omit()
cat("完整学校样本协方差 / 相关:\n"); print(round(cov(cc), 2)); print(round(cor(cc), 4))

## 9.7.2 其他协方差结构（gls/lme，REML），按书中隐藏代码
ctrl <- lmeControl(opt = "optim")
std.lme <- lme(MathAvgScore ~ year08 * charter, data = chart.long, random = ~ year08 | schoolid,
               control = ctrl, na.action = na.exclude)
unstruct <- gls(MathAvgScore ~ year08 * charter, chart.long, correlation = corSymm(form = ~ 1 | schoolid),
                weights = varIdent(form = ~ 1 | year08), method = "REML", na.action = na.exclude)
comsym <- gls(MathAvgScore ~ year08 * charter, chart.long, na.action = na.exclude,
              correlation = corCompSymm(form = ~ 1 | schoolid), method = "REML")
hcs <- gls(MathAvgScore ~ year08 * charter, chart.long, na.action = na.exclude,
           correlation = corCompSymm(form = ~ 1 | schoolid), weights = varIdent(form = ~ 1 | year08), method = "REML")
auto1 <- gls(MathAvgScore ~ year08 * charter, chart.long, na.action = na.exclude,
             correlation = corAR1(form = ~ 1 | schoolid), method = "REML")
har1 <- gls(MathAvgScore ~ year08 * charter, chart.long, na.action = na.exclude,
            correlation = corAR1(form = ~ 1 | schoolid), weights = varIdent(form = ~ 1 | year08), method = "REML")
toep <- gls(MathAvgScore ~ year08 * charter, chart.long, na.action = na.exclude,
            correlation = corARMA(form = ~ 1 | schoolid, p = 2, q = 0), method = "REML")
cs <- function(m) c(df = attr(logLik(m), "df"), AIC = AIC(m), BIC = BIC(m), logLik = as.numeric(logLik(m)))
tab <- rbind(standard = cs(std.lme), unstructured = cs(unstruct), CS = cs(comsym), hetCS = cs(hcs),
             AR1 = cs(auto1), hetAR1 = cs(har1), Toeplitz = cs(toep))
cat("\n协方差结构比较（REML）:\n"); print(round(tab, 2))
fx <- function(m) round(cbind(est = fixef_or(m), se = sqrt(diag(vcov(m)))), 3)
fixef_or <- function(m) if (inherits(m, "lme")) fixef(m) else coef(m)
for (nm in c("std.lme", "unstruct", "comsym", "hcs", "auto1", "har1", "toep")) { cat("\n--", nm, "\n"); print(fx(get(nm))) }

## 9.8 不相关随机效应
model.f2a <- fit(MathAvgScore ~ charter + urban + SchPctFree + SchPctSped + charter:year08 + urban:year08 +
                   SchPctSped:year08 + year08 + (1 | schoolid) + (0 + year08 | schoolid)); show(model.f2a, "Model F2a")
print(anova(update(model.f2a, REML = FALSE), model.f2ml))

## 9.6.4 自助法置信区间（较慢）
set.seed(3333)
print(confint(model.f2, method = "boot", oldNames = FALSE, nsim = 500))

## 补充图用：模型 B 的经验 Bayes 截距/斜率与 OLS
saveRDS(list(ols = ols, reB = ranef(model.b)$schoolid, feB = fixef(model.b),
             reC = ranef(model.c)$schoolid, feC = fixef(model.c),
             vcA = as.data.frame(VarCorr(model.a)), vcB = vb, vcC = vc, vcD = vd,
             vcF = as.data.frame(VarCorr(model.f2)), vcF0 = as.data.frame(VarCorr(model.f0)),
             nobs = chart.long %>% filter(!is.na(MathAvgScore)) %>% count(schoolid),
             wide = chart.wide), "ch9_supfig.rds")
