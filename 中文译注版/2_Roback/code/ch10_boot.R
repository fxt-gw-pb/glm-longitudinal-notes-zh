# 第 10 章：模型 C 的参数自助（复现 10.6 节 confint(modelcl, method = "boot") 并保存每次的估计）
# 运行：cd 2_Roback/code && taskpolicy -b Rscript ch10_boot.R > ch10_boot.out 2>&1   （单核约数分钟）
suppressPackageStartupMessages({library(lme4); library(dplyr); library(tidyr)})
d <- read.csv("ch10_data/leaddata.csv") %>%
  mutate(cult = as.numeric(soil == "CULT"), rem = as.numeric(soil == "REM"), strl = as.numeric(sterile == "Y"))
modelcl <- lmer(hgt ~ time13 + strl + cult + rem + time13:strl + time13:cult + time13:rem +
                  (time13 | plant) + (time13 | pot), REML = TRUE, data = d)
set.seed(3313)
t0 <- Sys.time()
ci <- confint(modelcl, method = "boot", oldNames = FALSE)
print(round(ci, 5)); cat("耗时", format(Sys.time() - t0), "\n")
# 同一种子下用 bootMer 取出每次的估计（confint 内部就是 bootMer + 同一个 FUN）
FUN <- function(m) { s <- as.data.frame(VarCorr(m), order = "lower.tri")
  c(setNames(s$sdcor, paste(s$grp, s$var1, s$var2, sep = "|")), fixef(m)) }
set.seed(3313)
bb <- bootMer(modelcl, FUN, nsim = 500)
cat("bootMer 分位数（应与上面 confint 一致）\n")
print(round(t(apply(bb$t, 2, quantile, c(.025, .975), na.rm = TRUE)), 5))
write.csv(as.data.frame(bb$t), "ch10_data/bootC.csv", row.names = FALSE)
