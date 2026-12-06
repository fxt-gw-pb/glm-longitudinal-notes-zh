# 第 16 章补充图数据：心电图交叉试验中，在顺序 1 的 (1,0) 抽样零格加 eps（0 到 1）时，
# 边际模型（ALR）、随机截距 logistic（100 点自适应求积）与条件 ML 的处理效应估计怎样变化。
# 在 3_Fitzmaurice 目录下运行：taskpolicy -b Rscript code/ch16_ecg_eps.R > code/ch16_ecg_eps.out 2>&1
suppressMessages(library(GLMMadaptive))
source("code/ch1213_alr.R")
TIGHT <- list(iter_EM = 0, tol1 = 1e-12, tol2 = 1e-12, tol3 = 1e-12, numeric_deriv = "cd")
cnt <- data.frame(seq = rep(1:2, each = 4), y1 = rep(c(1, 1, 0, 0), 2), y2 = rep(c(1, 0, 1, 0), 2), n = c(6, 0, 6, 22, 9, 4, 2, 18))
mk_long <- function(cnt) {
  rows <- cnt[rep(seq_len(nrow(cnt)), cnt$n), ]; rows$id <- seq_len(nrow(rows))
  d <- rbind(data.frame(id = rows$id, period = 0, y = rows$y1, trt = as.numeric(rows$seq == 2)),
             data.frame(id = rows$id, period = 1, y = rows$y2, trt = as.numeric(rows$seq == 1)))
  d[order(d$id, d$period), ]
}
pat <- do.call(rbind, lapply(seq_len(nrow(cnt)), function(r) data.frame(pid = r, period = 0:1, y = c(cnt$y1[r], cnt$y2[r]),
                                                                    trt = if (cnt$seq[r] == 1) c(0, 1) else c(1, 0))))
K <- 20                                     # 复制倍数：eps 取 1/20 的整数倍，ALR 用复制数据，SE 乘 sqrt(K)
out <- NULL
for (e in c(0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1)) {
  w <- cnt$n; w[2] <- e
  d <- mk_long(transform(cnt, n = round(w * K)))
  fa <- alr_fit(d$y, cbind(Int = 1, Trt = d$trt, Per = d$period), d$id, d$period + 1, function(j, k) 1, 1)
  keep <- w > 0
  g <- mixed_model(y ~ trt + period, random = ~ 1 | pid, data = pat[pat$pid %in% which(keep), ], family = binomial(),
                   weights = w[keep], control = c(list(nAGQ = 100), TIGHT))
  sg <- summary(g)$coef_table
  cml <- if (e > 0) c(0.5 * log(12 / e), 0.5 * sqrt(1 / 6 + 1 / e + 1 / 4 + 1 / 2)) else c(Inf, NA)
  out <- rbind(out, data.frame(eps = e, gee = unname(fa$coef[2]), gee_se = unname(sqrt(diag(fa$vcov))[2]) * sqrt(K), alpha = unname(fa$coef[4]),
                               glmm = sg[2, 1], glmm_se = sg[2, 2], g11 = g$D[1, 1], cml = cml[1], cml_se = cml[2]))
  cat("eps =", e, "完成\n")
}
rownames(out) <- NULL
print(round(out, 4))
write.csv(out, "code/ch1516_data/ecg_eps.csv", row.names = FALSE)
