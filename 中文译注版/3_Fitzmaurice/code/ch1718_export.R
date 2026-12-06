# 第 17–18 章补充图的作图数据（ch1718_check.R 之外的两项）。在 3_Fitzmaurice/ 下运行：
#   taskpolicy -b Rscript code/ch1718_export.R
# 1. 17.4 节 NMAR 脱落（theta = (-0.5, 0, 0.5)）下，斜率估计随 rho 的变化（每个 rho 100 次重复）
# 2. TLC：ML(UN) 与 ML(IND) 对第 6 周缺失儿童的“隐式预测” E(Y6 | Y_O)，以及这些儿童在完整数据中的真实值
suppressPackageStartupMessages({ library(nlme) })
expit <- function(x) 1 / (1 + exp(-x))
set.seed(17418)
src <- readLines("code/ch1718_check.R")
eval(parse(text = src[grep("^sim_drop", src):(grep("^mech <-", src) - 1)]))   # sim_drop()、fit_both()
suppressPackageStartupMessages(library(sandwich))

rhos <- c(0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)
rs <- do.call(rbind, lapply(rhos, function(rho) do.call(rbind, lapply(c("MAR", "NMAR"), function(type) {
  th <- if (type == "MAR") c(-0.5, 0.5, 0) else c(-0.5, 0, 0.5)
  m <- t(replicate(100, fit_both(sim_drop(1000, rho, th))))
  data.frame(rho = rho, type = type, ml_b2 = mean(m[, "ml_b2"]), gee_b2 = mean(m[, "gee_b2"]))
}))))
print(format(rs, digits = 3))
write.csv(rs, "code/ch1718_data/sim_rho.csv", row.names = FALSE)

# ---- TLC 的隐式预测 ----
wk <- c(0, 1, 4, 6)
lm_ <- read.csv("code/ch1718_data/tlcmiss_long.csv"); lc <- read.csv("code/ch1718_data/tlc_long.csv")
lm_$wf <- factor(lm_$week)
o <- lm_[!is.na(lm_$y), ]
f_un <- gls(y ~ wf * grp, data = o, correlation = corSymm(form = ~ occ | id), weights = varIdent(form = ~ 1 | wf), method = "REML")
Sig <- as.matrix(getVarCov(f_un, individual = names(which(table(o$id) == 4))[1]))   # 完整观测者的 4×4 协方差
nd <- expand.grid(wf = factor(wk), grp = 0:1); mu_un <- matrix(predict(f_un, nd), 4)   # 列：组别
f_ind <- lm(y ~ wf * grp, data = o); mu_ind <- matrix(predict(f_ind, nd), 4)
miss6 <- unique(lm_$id[lm_$grp == 1 & lm_$week == 6 & is.na(lm_$y)])
out <- do.call(rbind, lapply(miss6, function(i) {
  yi <- lm_$y[lm_$id == i][order(lm_$week[lm_$id == i])]; ob <- which(!is.na(yi)); m <- mu_un[, 2]
  pred_un <- m[4] + Sig[4, ob, drop = FALSE] %*% solve(Sig[ob, ob]) %*% (yi[ob] - m[ob])
  data.frame(id = i, y0 = yi[1], pred_un = drop(pred_un), pred_ind = mu_ind[4, 2],
             true6 = lc$y[lc$id == i & lc$week == 6])
}))
print(round(out, 2))
cat("第 6 周缺失的 Succimer 儿童：真实均值", round(mean(out$true6), 2), "；UN 隐式预测均值", round(mean(out$pred_un), 2),
    "；IND 预测（观测者均值）", round(mean(out$pred_ind), 2), "\n")
write.csv(out, "code/ch1718_data/tlc_implicit_pred.csv", row.names = FALSE)
write.csv(data.frame(week = wk, mu_un_succ = mu_un[, 2], mu_ind_succ = mu_ind[, 2],
                     true_succ = tapply(lc$y[lc$grp == 1], lc$week[lc$grp == 1], mean)),
          "code/ch1718_data/tlc_means_un_ind.csv", row.names = FALSE)
