# Roback & Legler 第 10 章（多于两层的数据，种子萌发）复算
# 运行：cd 2_Roback/code && taskpolicy -b Rscript ch10_check.R > ch10_check.out 2>&1
suppressPackageStartupMessages({library(lme4); library(dplyr); library(tidyr)})
options(width = 110)
repo <- "../../src/2_Roback/_repo"
seedwd <- read.csv(file.path(repo, "data/seeds2.csv"))

## 10.3.1 数据整理
cat("宽格式植株数", nrow(seedwd), "\n")
nope <- with(seedwd, is.na(hgt13) + is.na(hgt18) + is.na(hgt23) + is.na(hgt28))
cat("无身高数据", sum(nope == 4), "；四次齐全", sum(nope == 0), "\n")
seedwd <- seedwd[nope < 4, ]
pat <- with(seedwd, paste0(1 - is.na(hgt13), 1 - is.na(hgt18), 1 - is.na(hgt23), 1 - is.na(hgt28)))
print(table(pat))
cat("第 13 天无数据、之后齐全（晚萌发）", sum(grepl("^0+1+$", pat)),
    "；第 13 天有数据、第 28 天前死亡", sum(grepl("^1+0+$", pat)), "\n")
seedlg <- seedwd %>% pivot_longer(hgt13:hgt28, names_to = "time", values_to = "hgt") %>%
  mutate(time = as.integer(substr(time, 4, 5)), time13 = time - 13) %>%
  mutate(cult = as.numeric(soil == "CULT"), rem = as.numeric(soil == "REM"),
         strl = as.numeric(sterile == "Y"))
seedlg <- as.data.frame(seedlg)
cat("长格式非缺失观测", sum(!is.na(seedlg$hgt)), "\n")
nn <- seedlg %>% filter(!is.na(hgt))
print(table(nn$species)); print(table(nn$soil)); print(table(nn$sterile))
leaddata <- seedlg %>% filter(species == "L")
cat("铅叶植株", length(unique(leaddata$plant)), "；花盆", length(unique(leaddata$pot)), "\n")

## 10.3.2 每株、每盆分别拟合直线
byplant <- leaddata %>% filter(!is.na(hgt)) %>% group_by(pot, plant) %>%
  group_modify(~{ f <- lm(hgt ~ time13, data = .x)
    tibble(int = coef(f)[1], rate = coef(f)[2],
           rsq = if (nrow(.x) > 2) summary(f)$r.squared else NA_real_, n = nrow(.x)) }) %>% ungroup()
cat("按株：", nrow(byplant), "株；截距均值", round(mean(byplant$int), 3), "SD", round(sd(byplant$int), 3),
    "；斜率均值", round(mean(byplant$rate, na.rm = TRUE), 4), "SD", round(sd(byplant$rate, na.rm = TRUE), 4),
    "；R2>=0.8 比例", round(mean(byplant$rsq >= .8, na.rm = TRUE), 3), "\n")
cat("（lmList 的 R2：两点拟合 R2=1 也计入）", round(mean(byplant$rsq[byplant$n >= 2] >= .8 |
    byplant$n[byplant$n >= 2] == 2, na.rm = TRUE), 3), "\n")
bypot <- leaddata %>% filter(!is.na(hgt)) %>% group_by(pot) %>%
  group_modify(~{ f <- lm(hgt ~ time13, data = .x)
    tibble(int = coef(f)[1], rate = coef(f)[2], rsq = summary(f)$r.squared) }) %>% ungroup()
cat("按盆：", nrow(bypot), "盆；截距均值", round(mean(bypot$int), 3), "SD", round(sd(bypot$int), 3),
    "；斜率均值", round(mean(bypot$rate, na.rm = TRUE), 4), "SD", round(sd(bypot$rate, na.rm = TRUE), 4), "；斜率为 NA 的盆", bypot$pot[is.na(bypot$rate)], "\n")
bp <- byplant %>% group_by(pot) %>% summarise(sd_int = sd(int), mean_int = mean(int),
                                               sd_rate = sd(rate, na.rm = TRUE), mean_rate = mean(rate, na.rm = TRUE))
cat("盆内株间 SD（截距、斜率）", round(mean(bp$sd_int, na.rm = TRUE), 3), round(mean(bp$sd_rate, na.rm = TRUE), 3),
    "；盆间 SD", round(sd(bp$mean_int, na.rm = TRUE), 3), round(sd(bp$mean_rate, na.rm = TRUE), 3), "\n")

## 10.4–10.8 模型
show <- function(m, nm) {
  cat("\n==========", nm, "==========\n")
  print(VarCorr(m), comp = c("Variance", "Std.Dev."))
  print(round(coef(summary(m)), 5))
  cat("AIC =", round(AIC(m), 2), " BIC =", round(BIC(m), 2), " logLik =", round(as.numeric(logLik(m)), 2),
      " REMLcrit =", round(REMLcrit(m), 2), "\n")
}
fit <- function(f, reml = TRUE) lmer(f, REML = reml, data = leaddata)
model.a <- fit(hgt ~ 1 + (1 | plant) + (1 | pot)); show(model.a, "Model A")
va <- as.data.frame(VarCorr(model.a))$vcov   # plant, pot, residual
cat("组内相关：同盆不同株", round(va[2] / sum(va), 3), "；同株", round((va[1] + va[2]) / sum(va), 3),
    "；方差比例 L1/L2/L3", round(va[c(3, 1, 2)] / sum(va), 3), "\n")
model.b <- fit(hgt ~ time13 + (time13 | plant) + (time13 | pot)); show(model.b, "Model B")
vb <- as.data.frame(VarCorr(model.b))
print(vb)
cat("伪 R2_L1（A->B）", round((va[3] - vb$vcov[7]) / va[3], 3), "\n")

fC <- hgt ~ time13 + strl + cult + rem + time13:strl + time13:cult + time13:rem
model.c <- fit(update(fC, . ~ . + (time13 | plant) + (time13 | pot))); show(model.c, "Model C")
cat("\n--- anova(B, C)（ML 重拟合）\n"); print(anova(model.b, model.c))
model.c.nocorr <- fit(update(fC, . ~ . + (time13 | plant) + (1 | pot) + (0 + time13 | pot)))
show(model.c.nocorr, "Model C 去掉第三层相关")
model.c0 <- fit(update(fC, . ~ . + (time13 | plant) + (1 | pot))); show(model.c0, "Model C.1（modelcl0）")
cat("\n--- anova(C.1, C)\n"); print(anova(model.c0, model.c))

## 10.6 参数自助法：一组模拟数据 + 原书存档的 1000 次结果
model.c0.ml <- fit(update(fC, . ~ . + (time13 | plant) + (1 | pot)), FALSE)
model.c.ml <- fit(update(fC, . ~ . + (time13 | plant) + (time13 | pot)), FALSE)
set.seed(3333)
d <- drop(simulate(model.c0.ml))
m2 <- refit(model.c.ml, newresp = d); m1 <- refit(model.c0.ml, newresp = d)
cat("\n--- 一组模拟数据的 LRT（set.seed(3333)）\n"); print(anova(m2, m1))
load(file.path(repo, "data/modelclVScl0.rda"))
cat("\n--- 存档 bRLRT\n"); print(bRLRT)
nullLRT <- attr(bRLRT, "nulldist")
cat("自助法 P =", mean(nullLRT >= 2.089), "；chi2(2) P =", round(pchisq(2.089, 2, lower.tail = FALSE), 4),
    "；零分布中 LRT≈0 的比例", round(mean(nullLRT < 1e-6), 3), "\n")
cat("零分布分位数\n"); print(round(quantile(nullLRT, c(.5, .9, .95, .99)), 3))
cat("chi2(2) 分位数", round(qchisq(c(.5, .9, .95, .99), 2), 3), "\n")

## 10.8 模型 D、F、E
fD <- hgt ~ time13 + strl + cult + rem + time13:strl + time13:cult + time13:rem + strl:cult +
  strl:rem + time13:strl:cult + time13:strl:rem + (time13 | plant) + (1 | pot)
fF <- hgt ~ time13 + time13:strl + time13:rem + time13:strl:rem + (time13 | plant) + (1 | pot)
fE <- hgt ~ time13 + time13:strl + (time13 | plant) + (1 | pot)
model.d <- fit(fD); show(model.d, "Model D")
model.f <- fit(fF); show(model.f, "Model F")
cat("\n--- anova(F, D)\n"); print(anova(model.f, model.d))
load(file.path(repo, "data/modeldl0VSfl0.rda"))
cat("\n--- 存档 bRLRT2\n"); print(bRLRT2)
nullLRT2 <- attr(bRLRT2, "nulldist")
cat("自助法 P =", mean(nullLRT2 >= 11.14747), "；chi2(7) P =", round(pchisq(11.14747, 7, lower.tail = FALSE), 4), "\n")
model.e <- fit(fE); show(model.e, "Model E")
cat("\n--- anova(E, F)\n"); print(anova(model.e, model.f))

# 模型 F 的 4 种处理组合的生长率（mm/天）
bF <- fixef(model.f)
gr <- c(`STP,未灭菌` = bF[["time13"]],
        `STP,灭菌` = bF[["time13"]] + bF[["time13:strl"]],
        `REM,未灭菌` = bF[["time13"]] + bF[["time13:rem"]],
        `REM,灭菌` = bF[["time13"]] + bF[["time13:strl"]] + bF[["time13:rem"]] + bF[["time13:strl:rem"]])
cat("\n模型 F 各组生长率\n"); print(round(gr, 4))

## 10.9 协方差结构（模型 B 的 REML 估计）
vb <- as.data.frame(VarCorr(model.b))
s2 <- vb$vcov[vb$grp == "Residual"]
Gp <- VarCorr(model.b)$plant; Gt <- VarCorr(model.b)$pot
tt <- c(0, 5, 10, 15)
covmat <- function(G2, G3, s2, tt, sameplant = TRUE) {
  Z <- cbind(1, tt)
  V3 <- Z %*% G3 %*% t(Z)
  if (sameplant) Z %*% G2 %*% t(Z) + V3 + diag(s2, length(tt)) else V3
}
V <- covmat(Gp, Gt, s2, tt); Vb <- covmat(Gp, Gt, s2, tt, FALSE)
sdv <- sqrt(diag(V))
cat("\n各时间点 SD", round(sdv, 3), "\n同株相关\n"); print(round(cov2cor(V), 3))
cat("同盆不同株相关\n"); print(round(Vb / outer(sdv, sdv), 3))
Gt0 <- Gt; Gt0[] <- 0; Gt0[1, 1] <- Gt[1, 1]
V0 <- covmat(Gp, Gt0, s2, tt); Vb0 <- covmat(Gp, Gt0, s2, tt, FALSE); sd0 <- sqrt(diag(V0))
cat("\n去掉第三层斜率后：SD", round(sd0, 3), "\n同株相关\n"); print(round(cov2cor(V0), 3))
cat("同盆不同株相关\n"); print(round(Vb0 / outer(sd0, sd0), 3))

saveRDS(list(byplant = byplant, bypot = bypot, nullLRT = nullLRT, nullLRT2 = nullLRT2,
             fixF = fixef(model.f), vcF = as.data.frame(VarCorr(model.f)),
             vcB = vb, Gp = Gp, Gt = Gt, s2 = s2),
        "ch10_supfig.rds")

## 导出补充图数据（code/ch10_data/）
dir.create("ch10_data", showWarnings = FALSE)
reb <- function(m, g) { r <- ranef(m)[[g]]; data.frame(id = rownames(r), r, check.names = FALSE) }
write.csv(reb(model.b, "plant"), "ch10_data/reB_plant.csv", row.names = FALSE)
write.csv(reb(model.b, "pot"), "ch10_data/reB_pot.csv", row.names = FALSE)
write.csv(reb(model.c, "plant"), "ch10_data/reC_plant.csv", row.names = FALSE)
write.csv(reb(model.c, "pot"), "ch10_data/reC_pot.csv", row.names = FALSE)
write.csv(reb(model.c0, "pot"), "ch10_data/reC0_pot.csv", row.names = FALSE)
write.csv(data.frame(term = names(fixef(model.b)), est = fixef(model.b)), "ch10_data/feB.csv", row.names = FALSE)
write.csv(data.frame(term = names(fixef(model.f)), est = fixef(model.f)), "ch10_data/feF.csv", row.names = FALSE)
write.csv(leaddata[, c("pot", "plant", "soil", "sterile", "time", "time13", "hgt")], "ch10_data/leaddata.csv", row.names = FALSE)
write.csv(data.frame(nullLRT = nullLRT), "ch10_data/nullLRT.csv", row.names = FALSE)
vcs <- bind_rows(lapply(list(A = model.a, B = model.b, C = model.c, C1 = model.c0, D = model.d, F = model.f, E = model.e),
  function(m) as.data.frame(VarCorr(m))), .id = "model")
write.csv(vcs, "ch10_data/varcomp.csv", row.names = FALSE)
write.csv(data.frame(V = c(V), Vb = c(Vb), V0 = c(V0), Vb0 = c(Vb0)), "ch10_data/covB.csv", row.names = FALSE)
cat("盆间斜率 SD 未取整", sd(bp$mean_rate, na.rm = TRUE), "\n")
