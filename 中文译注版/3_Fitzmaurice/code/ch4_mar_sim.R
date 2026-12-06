# 第 4 章 4.3 节补充图：随机性缺失（MAR）脱落下，可得观测的均值有偏，而用全部观测的极大似然估计没有偏。
# 设定照搬原书 TLC 的估计：均值 = 表 5.5 的 8 个格子均值，协方差 = 表 5.3；每组 1000 名儿童（模拟，不是原书数据）。
# 脱落：第 1 周血铅越高，越可能在第 4 周及以后缺失（只依赖已观测的第 1 周值，所以是 MAR）。
library(nlme); library(MASS)
set.seed(20261203)
mu <- list(P = c(26.272, 24.660, 24.070, 23.646), S = c(26.540, 13.522, 15.514, 20.762))
Sig <- matrix(c(25.2, 19.1, 19.7, 22.2, 19.1, 44.3, 35.5, 29.7, 19.7, 35.5, 47.4, 30.6, 22.2, 29.7, 30.6, 58.7), 4)
n <- 1000; wk <- c(0, 1, 4, 6)
d <- do.call(rbind, lapply(c("P", "S"), function(g) {
  Y <- mvrnorm(n, mu[[g]], Sig)
  drop <- runif(n) < plogis(-1.2 + 0.18 * (Y[, 2] - mean(mu[[g]][2])))      # 第 1 周越高越易脱落
  Y[drop, 3:4] <- NA
  data.frame(id = paste0(g, 1:n)[rep(1:n, each = 4)], group = g, week = rep(wk, n), occ = rep(1:4, n), y = as.vector(t(Y)))
}))
cat("脱落比例：", round(tapply(is.na(d$y[d$week == 6]), d$group[d$week == 6], mean), 3), "\n")
obs <- d[!is.na(d$y), ]
obs$week <- factor(obs$week); obs$group <- factor(obs$group)
ml <- gls(y ~ 0 + group:week, data = obs, correlation = corSymm(form = ~ occ | id),
          weights = varIdent(form = ~ 1 | week), method = "ML")
cc <- aggregate(y ~ group + week, obs, mean)
res <- data.frame(group = rep(c("P", "S"), 4), week = rep(wk, each = 2),
                  truth = unlist(lapply(1:4, function(j) c(mu$P[j], mu$S[j]))),
                  available = NA, ml = NA, ml_se = NA)
for (i in seq_len(nrow(res))) {
  nm <- paste0("group", res$group[i], ":week", res$week[i])
  res$available[i] <- cc$y[cc$group == res$group[i] & cc$week == res$week[i]]
  res$ml[i] <- coef(ml)[nm]; res$ml_se[i] <- sqrt(vcov(ml)[nm, nm])
}
print(round(res[, -1], 2)); res$group <- ifelse(res$group == "P", "安慰剂", "succimer")
write.csv(res, "ch45_data/mar_sim.csv", row.names = FALSE)
