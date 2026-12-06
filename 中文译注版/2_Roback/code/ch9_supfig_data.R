# 导出第 9 章补充图所需的汇总数据（读 ch9_check.R 存的 rds）。运行：Rscript ch9_supfig_data.R
suppressPackageStartupMessages({library(dplyr); library(tidyr)})
x <- readRDS("ch9_supfig.rds")
reB <- x$reB; reB$schoolid <- rownames(reB)
eb <- tibble(schoolid = reB$schoolid, eb_int = x$feB[1] + reB[, 1], eb_rate = x$feB[2] + reB[, 2])
# 每校 OLS（至少 2 个观测），用于和经验 Bayes 比较
long <- x$wide %>% select(schoolid, charter, MathAvgScore.0:MathAvgScore.2) %>%
  pivot_longer(starts_with("MathAvg"), values_to = "y", names_to = "k") %>%
  mutate(t = as.numeric(sub("MathAvgScore\\.", "", k))) %>% filter(!is.na(y))
ols <- long %>% group_by(schoolid, charter) %>% filter(n() >= 2) %>%
  summarise(n = n(), ols_int = coef(lm(y ~ t))[1], ols_rate = coef(lm(y ~ t))[2], .groups = "drop")
write.csv(left_join(ols, eb, by = "schoolid"), "ch9_data/shrink.csv", row.names = FALSE)
vc <- bind_rows(lapply(c("vcA", "vcB", "vcC", "vcD", "vcF", "vcF0"), function(k)
  x[[k]] %>% mutate(model = sub("vc", "", k)) %>% select(model, grp, var1, var2, vcov, sdcor)))
write.csv(vc, "ch9_data/varcomp.csv", row.names = FALSE)
write.csv(data.frame(nullLRT = readRDS("ch9_nullLRT.rds")), "ch9_data/nullLRT.csv", row.names = FALSE)
write.csv(long, "ch9_data/long.csv", row.names = FALSE)
cat(nrow(ols), "schools with >=2 obs\n"); print(vc)
