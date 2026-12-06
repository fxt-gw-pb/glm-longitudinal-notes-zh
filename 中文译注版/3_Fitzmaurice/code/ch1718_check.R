# 第 17–18 章 R 复算：17.4 节模拟（表 17.2）、TLC 缺失数据（表 18.1–18.4）、闭经脱落（表 18.5–18.7）、
# 18.5 节估计权重后的三明治方差。在 3_Fitzmaurice/ 下运行：
#   taskpolicy -b Rscript code/ch1718_check.R > code/ch1718_check.out 2>&1
suppressPackageStartupMessages({ library(nlme); library(sandwich); library(numDeriv) })
source("code/ch1213_alr.R")
dir.create("code/ch1718_data", showWarnings = FALSE)
expit <- function(x) 1 / (1 + exp(-x))
set.seed(20261203)

# ---------------------------------------------------------------------------------------------
cat("==== 1. 17.4 节的模拟（表 17.2）====\n")
p <- expit(-0.5)
cat("MCAR 下每次脱落的条件概率 expit(-0.5) =", round(p, 4), "；第 2–5 次缺失比例",
    paste0(round(100 * (1 - (1 - p)^(1:4))), "%", collapse = "、"), "（原书 0.38；38%、61%、76%、85%）\n")

sim_drop <- function(N, rho, th, beta = c(5, 0.25)) {
  tt <- 1:5; mu <- beta[1] + beta[2] * tt
  S <- rho^abs(outer(tt, tt, "-")); Y <- matrix(rnorm(N * 5), N) %*% chol(S) + rep(mu, each = N)
  obs <- matrix(TRUE, N, 5)
  for (k in 2:5) {
    pk <- expit(th[1] + th[2] * (Y[, k - 1] - mu[k - 1]) + th[3] * (Y[, k] - mu[k]))
    drop <- obs[, k - 1] & (runif(N) < pk)
    obs[drop, k:5] <- FALSE
  }
  d <- data.frame(id = rep(1:N, 5), t = rep(tt, each = N), y = as.vector(Y), obs = as.vector(obs))
  d[order(d$id, d$t), ]
}
fit_both <- function(d) {
  o <- d[d$obs, ]
  ml <- gls(y ~ t, data = o, correlation = corAR1(form = ~ t | id), method = "ML")
  ols <- lm(y ~ t, data = o)
  se_ols <- sqrt(diag(vcovCL(ols, cluster = ~ id, type = "HC0", cadjust = FALSE)))
  c(ml_b1 = coef(ml)[[1]], ml_b2 = coef(ml)[[2]], ml_se1 = sqrt(vcov(ml)[1, 1]), ml_se2 = sqrt(vcov(ml)[2, 2]),
    gee_b1 = coef(ols)[[1]], gee_b2 = coef(ols)[[2]], gee_se1 = se_ols[[1]], gee_se2 = se_ols[[2]])
}
mech <- list(MCAR = c(-0.5, 0, 0), MAR = c(-0.5, 0.5, 0), NMAR = c(-0.5, 0, 0.5))
cat("\n单次模拟（N = 1000，rho = 0.7；随机种子与原书不同，只能比较量级）：\n")
one <- t(sapply(mech, function(th) round(fit_both(sim_drop(1000, 0.7, th)), 3))); print(one)
cat("原书表 17.2：MCAR ML 5.015/0.257，GEE 5.022/0.253；MAR ML 5.003/0.261，GEE 5.062/0.182；NMAR ML 5.058/0.201，GEE 5.071/0.162\n")
cat("（原书 SE：ML 0.031/0.016、0.041/0.016、0.040/0.016；GEE 0.032/0.018、0.043/0.018、0.043/0.018）\n")

R <- 200
cat("\n", R, "次重复的平均估计（看偏倚，而不是单次的抽样误差）：\n", sep = "")
grid <- expand.grid(mech = names(mech), rho = c(0.7, 0.9), stringsAsFactors = FALSE)
rep_res <- do.call(rbind, lapply(seq_len(nrow(grid)), function(g) {
  th <- mech[[grid$mech[g]]]; rho <- grid$rho[g]
  m <- t(replicate(R, fit_both(sim_drop(1000, rho, th))))
  data.frame(mech = grid$mech[g], rho = rho, ml_b2 = mean(m[, "ml_b2"]), gee_b2 = mean(m[, "gee_b2"]),
             ml_b1 = mean(m[, "ml_b1"]), gee_b1 = mean(m[, "gee_b1"]),
             sd_ml_b2 = sd(m[, "ml_b2"]), mean_se_ml_b2 = mean(m[, "ml_se2"]),
             sd_gee_b2 = sd(m[, "gee_b2"]), mean_se_gee_b2 = mean(m[, "gee_se2"]))
}))
print(format(rep_res, digits = 3))
cat("原书：rho = 0.9 的 NMAR，ML 斜率 0.24，OLS/GEE 斜率 0.11\n")
write.csv(rep_res, "code/ch1718_data/sim_table17_2_rep.csv", row.names = FALSE)

# 作图用：斜率偏倚随 theta2（MAR 强度）与 theta3（NMAR 强度）的变化，rho = 0.7 与 0.9
cat("\n作图数据：斜率随脱落依赖强度的变化（每格 60 次重复）……\n")
sweep <- do.call(rbind, lapply(c(0.7, 0.9), function(rho) do.call(rbind, lapply(c("MAR", "NMAR"), function(type) {
  do.call(rbind, lapply(seq(0, 1, by = 0.25), function(s) {
    th <- if (type == "MAR") c(-0.5, s, 0) else c(-0.5, 0, s)
    m <- t(replicate(60, fit_both(sim_drop(1000, rho, th))))
    data.frame(rho = rho, type = type, strength = s, ml_b2 = mean(m[, "ml_b2"]), gee_b2 = mean(m[, "gee_b2"]))
  }))
}))))
print(format(sweep, digits = 3))
write.csv(sweep, "code/ch1718_data/sim_sweep.csv", row.names = FALSE)
# 作图用：一次 MAR 模拟里，脱落者与留下者在脱落前一时点的取值
dm <- sim_drop(1000, 0.7, mech$MAR); write.csv(dm, "code/ch1718_data/sim_mar_one.csv", row.names = FALSE)

# ---------------------------------------------------------------------------------------------
cat("\n==== 2. TLC 试验（表 18.1–18.4）====\n")
wk <- c(0, 1, 4, 6)
to_long <- function(w, ycols) {
  d <- data.frame(id = rep(w$id, 4), grp = rep(w$grp, 4), week = rep(wk, each = nrow(w)), y = unlist(w[ycols]))
  d$occ <- match(d$week, wk); d$wf <- factor(d$week); d <- d[order(d$id, d$week), ]; rownames(d) <- NULL; d
}
tc <- as.data.frame(ala2e::tlc); tc$grp <- as.integer(tc$trt == "Succimer")
tm <- as.data.frame(ala2e::tlcmiss); tm$grp <- tm$trt
lc <- to_long(tc, c("y0", "y1", "y4", "y6")); lm_ <- to_long(tm, c("y1", "y2", "y3", "y4"))
chk <- merge(lc, lm_, by = c("id", "week"), suffixes = c(".c", ".m"))
cat("tlcmiss 与 tlc 的对应：观测值全部相同？", with(chk[!is.na(chk$y.m), ], all(abs(y.c - y.m) < 1e-6)),
    "；组别一致？", all(chk$grp.c == chk$grp.m), "\n")
fun <- function(d, method) gls(y ~ wf * grp, data = d[!is.na(d$y), ], correlation = corSymm(form = ~ occ | id),
                               weights = varIdent(form = ~ 1 | wf), method = method)
tab <- function(f) { s <- summary(f)$tTable; round(cbind(Estimate = s[, 1], SE = s[, 2], z = s[, 3]), 3) }
f_c <- fun(lc, "REML"); cat("\n表 18.1（完整数据，REML，非结构化协方差）：\n"); print(tab(f_c))

w <- reshape(lm_[, c("id", "grp", "week", "y")], idvar = c("id", "grp"), timevar = "week", direction = "wide")
pat <- apply(!is.na(w[, paste0("y.", wk)]), 1, function(r) paste(ifelse(r, "O", "M"), collapse = ""))
cat("\n表 18.2（缺失模式）：\n")
t2 <- as.data.frame(table(组 = ifelse(w$grp == 1, "Succimer", "Placebo"), 模式 = pat)); t2 <- t2[t2$Freq > 0, ]
t2$Percent <- round(100 * t2$Freq / 50); print(t2[order(t2$组, -t2$Freq), ], row.names = FALSE)
cat("各时点缺失比例（Succimer／Placebo）：\n")
print(round(100 * sapply(paste0("y.", wk), function(v) tapply(is.na(w[[v]]), w$grp, mean)), 0))
cat("\n表 18.3（缺失数据的均值；括号内为完整数据）：\n")
print(round(rbind(缺失 = with(lm_, tapply(y, list(grp, week), mean, na.rm = TRUE)),
                  完整 = with(lc, tapply(y, list(grp, week), mean))), 1))
write.csv(lm_, "code/ch1718_data/tlcmiss_long.csv", row.names = FALSE)
write.csv(lc, "code/ch1718_data/tlc_long.csv", row.names = FALSE)

int <- c("wf1:grp", "wf4:grp", "wf6:grp")
pick <- function(est, se) sprintf("%.3f (%.3f)", est[int], se[int])
f_un_ml <- fun(lm_, "ML"); f_un_reml <- fun(lm_, "REML")
f_ind <- lm(y ~ wf * grp, data = lm_[!is.na(lm_$y), ])
se_ind <- sqrt(diag(vcovCL(f_ind, cluster = ~ id, type = "HC0", cadjust = FALSE)))
cat("\n表 18.4（组 × 周交互作用；括号内为标准误）：\n")
out4 <- data.frame(row.names = int,
  `ML(C) REML` = pick(coef(f_c), sqrt(diag(vcov(f_c)))),
  `ML(UN) ML` = pick(coef(f_un_ml), sqrt(diag(vcov(f_un_ml)))),
  `ML(UN) REML` = pick(coef(f_un_reml), sqrt(diag(vcov(f_un_reml)))),
  `ML(IND) 三明治` = pick(coef(f_ind), se_ind), check.names = FALSE)
print(out4)
cat("原书：ML(C) -11.406(1.120) -8.824(1.153) -3.152(1.257)；ML(UN) -11.276(1.213) -8.985(1.189) -2.937(1.532)；",
    "ML(IND) -11.372(1.325) -9.120(1.342) -4.669(2.021)；ML(MI) -11.279(1.216) -8.986(1.210) -3.030(1.542)\n")

# 多重插补：多元正态的数据扩充（I 步 + P 步，Jeffreys 先验）。均值按组别不同（Y_i ~ N(B'x_i, Sigma)，x_i = (1, 组别)），
# 两组共用协方差（与 ML(UN) 的假定一致）；5000 次预烧，之后每 500 次取一套，共 50 套
rinvwish <- function(df, S) { W <- rWishart(1, df, solve(S))[, , 1]; solve(W) }
da_impute <- function(Y, X, m = 50, burn = 5000, thin = 500, trace_col = NULL) {
  n <- nrow(Y); p <- ncol(Y); q <- ncol(X); M <- is.na(Y)
  XtXi <- solve(crossprod(X))
  Yc <- Y; for (j in seq_len(p)) Yc[M[, j], j] <- mean(Y[, j], na.rm = TRUE)
  Bc <- XtXi %*% crossprod(X, Yc); Sig <- crossprod(Yc - X %*% Bc) / (n - q)
  pats <- split(seq_len(n), apply(M, 1, paste, collapse = ""))
  out <- list(); tr <- numeric(0); it <- 0
  while (length(out) < m) {
    it <- it + 1
    Mu <- X %*% Bc
    for (rows in pats) {                                         # I 步：给定 (B, Sigma) 抽缺失值
      mi <- M[rows[1], ]; if (!any(mi)) next
      oi <- !mi
      Bm <- Sig[mi, oi, drop = FALSE] %*% solve(Sig[oi, oi, drop = FALSE])
      cm <- Mu[rows, mi, drop = FALSE] + (Y[rows, oi, drop = FALSE] - Mu[rows, oi, drop = FALSE]) %*% t(Bm)
      cv <- Sig[mi, mi, drop = FALSE] - Bm %*% Sig[oi, mi, drop = FALSE]
      Yc[rows, mi] <- cm + matrix(rnorm(length(rows) * sum(mi)), length(rows)) %*% chol(cv)
    }
    Bh <- XtXi %*% crossprod(X, Yc); S <- crossprod(Yc - X %*% Bh)   # P 步：给定完整数据抽 (B, Sigma)
    Sig <- rinvwish(n - q, S)
    Bc <- Bh + t(chol(XtXi)) %*% matrix(rnorm(q * p), q) %*% chol(Sig)
    if (!is.null(trace_col)) tr <- c(tr, sum(Bc[, trace_col]))
    if (it > burn && (it - burn) %% thin == 0) out[[length(out) + 1]] <- Yc
  }
  list(imp = out, trace = tr)
}
rubin <- function(est, var) {                                    # est: m × k，var: m × k
  m <- nrow(est); qb <- colMeans(est); W <- colMeans(var); B <- apply(est, 2, var)
  Tt <- W + (1 + 1 / m) * B
  list(est = qb, se = sqrt(Tt), W = W, B = B, r = (1 + 1 / m) * B / W,
       df = (m - 1) * (1 + W / ((1 + 1 / m) * B))^2)
}
t0 <- Sys.time()
yc <- paste0("y.", wk)
imp <- da_impute(as.matrix(w[, yc]), cbind(1, w$grp), trace_col = 4)   # 追踪 Succimer 组第 6 周均值
cat("\n（数据扩充用时", format(round(Sys.time() - t0, 1)), "）\n")
mi_fits <- lapply(1:50, function(k) {
  wk_ <- w; wk_[, yc] <- imp$imp[[k]]
  d <- to_long(data.frame(id = wk_$id, grp = wk_$grp, y0 = wk_$y.0, y1 = wk_$y.1, y4 = wk_$y.4, y6 = wk_$y.6),
               c("y0", "y1", "y4", "y6"))
  f <- fun(d, "REML"); list(b = coef(f)[int], v = diag(vcov(f))[int])
})
rb <- rubin(t(sapply(mi_fits, `[[`, "b")), t(sapply(mi_fits, `[[`, "v")))
cat("ML(MI)，50 套插补，Rubin 合并：\n")
print(round(data.frame(Estimate = rb$est, SE = rb$se, W = rb$W, B = rb$B, r = rb$r, df = rb$df), 3))
write.csv(data.frame(k = 1:50, t(sapply(mi_fits, `[[`, "b")), t(sqrt(sapply(mi_fits, `[[`, "v")))),
          "code/ch1718_data/tlc_mi_estimates.csv", row.names = FALSE)
write.csv(data.frame(iter = seq_along(imp$trace), mu_week6_succimer = imp$trace),
          "code/ch1718_data/tlc_da_trace.csv", row.names = FALSE)
tab4 <- data.frame(term = int,
  C = coef(f_c)[int], C_se = sqrt(diag(vcov(f_c)))[int],
  UN = coef(f_un_reml)[int], UN_se = sqrt(diag(vcov(f_un_reml)))[int],
  IND = coef(f_ind)[int], IND_se = se_ind[int], MI = rb$est, MI_se = rb$se)
write.csv(tab4, "code/ch1718_data/table18_4_R.csv", row.names = FALSE)

# ---------------------------------------------------------------------------------------------
cat("\n==== 3. 避孕试验：闭经的脱落（表 18.5–18.7）====\n")
a0 <- as.data.frame(ala2e::amenorrhea); a0$t <- a0$time - 1; a0 <- a0[order(a0$id, a0$t), ]
wa <- reshape(a0[, c("id", "trt", "time", "y")], idvar = c("id", "trt"), timevar = "time", direction = "wide")
nobs <- rowSums(!is.na(wa[, paste0("y.", 1:4)]))
cat("妇女", nrow(wa), "人（100 mg", sum(wa$trt == 0), "人，150 mg", sum(wa$trt == 1), "人）\n")
for (g in 0:1) cat(ifelse(g == 0, "100 mg", "150 mg"), "：脱落", round(100 * mean(nobs[wa$trt == g] < 4), 1),
                   "%；只有 1、2、3 次观测", paste0(round(100 * sapply(1:3, function(k) mean(nobs[wa$trt == g] == k)), 1), "%", collapse = "、"), "\n")
cat("（原书 100 mg：37%，17%、12%、8%；150 mg：39%，17%、15%、6%）\n")
Xfun <- function(d) cbind(Int = 1, t = d$t, t2 = d$t^2, Dose = d$trt, tDose = d$t * d$trt, t2Dose = d$t^2 * d$trt)
pairs6 <- t(combn(4, 2)); zUN6 <- function(j, k) as.numeric(pairs6[, 1] == j & pairs6[, 2] == k)
rates <- function(b, V) {
  do.call(rbind, lapply(0:3, function(tt) {
    x0 <- c(1, tt, tt^2, 0, 0, 0); x1 <- c(1, tt, tt^2, 1, tt, tt^2)
    p0 <- expit(sum(x0 * b)); p1 <- expit(sum(x1 * b))
    g <- p1 * (1 - p1) * x1 - p0 * (1 - p0) * x0; se <- sqrt(drop(t(g) %*% V %*% g))
    data.frame(月 = 3 * (tt + 1), mg100 = p0, mg150 = p1, 差 = p1 - p0, SE = se, z = (p1 - p0) / se)
  }))
}
fit_alr <- function(d) { d <- d[!is.na(d$y), ]; alr_fit(d$y, Xfun(d), d$id, d$time, zUN6, 6) }
show_rates <- function(lab, b, V) { r <- rates(b, V); cat(lab, "\n"); print(cbind(r[1], round(r[-1], 3)), row.names = FALSE); r }
cc_ids <- wa$id[nobs == 4]
f_cc <- fit_alr(a0[a0$id %in% cc_ids, ]); f_ad <- fit_alr(a0)
lv <- a0
for (r in split(seq_len(nrow(lv)), lv$id)) { k <- cummax(seq_along(r) * !is.na(lv$y[r])); lv$y[r] <- lv$y[r][k] }
f_lv <- fit_alr(lv)
cat("\n表 18.5（GEE，二次趋势，6 个两两对数比值比；SE 按 delta 方法）：\n")
r5 <- list(CC = show_rates("CC 完整病例", f_cc$coef[1:6], f_cc$vcov[1:6, 1:6]),
           AD = show_rates("AD 可用数据", f_ad$coef[1:6], f_ad$vcov[1:6, 1:6]),
           LVCF = show_rates("LVCF", f_lv$coef[1:6], f_lv$vcov[1:6, 1:6]))
cat("回归系数（AD）：\n"); print(alr_tab(f_ad))

cat("\n表 18.6（留在研究中的 logistic 模型，叠放数据）：\n")
st <- do.call(rbind, lapply(2:4, function(j) {
  prev <- wa[[paste0("y.", j - 1)]]; cur <- wa[[paste0("y.", j)]]
  k <- !is.na(prev)
  data.frame(id = wa$id[k], j = j, t = j - 1, R = as.integer(!is.na(cur[k])), Dose = wa$trt[k], Yprev = prev[k])
}))
fr <- glm(R ~ I(t == 2) + I(t == 3) + Dose + Yprev + Dose:Yprev, family = binomial, data = st)
print(round(cbind(Estimate = coef(fr), SE = sqrt(diag(vcov(fr))), z = coef(fr) / sqrt(diag(vcov(fr)))), 3))
cat("原书：1.668(0.104)、0.137(0.119)、0.729(0.144)、0.068(0.131)、-0.451(0.162)、-0.238(0.220)\n")
cat("100 mg 组脱落比值之比 exp(0.451) =", round(exp(-coef(fr)[["Yprev"]]), 2), "；150 mg 组 exp(0.451 + 0.238) =",
    round(exp(-sum(coef(fr)[c("Yprev", "Dose:Yprev")])), 2), "\n")
st$pi <- fitted(fr)
a0$w <- NA_real_
a0$w[a0$time == 1] <- 1
for (j in 2:4) {
  sj <- st[st$j <= j & st$R == 1, ]; ids <- unique(sj$id[sj$j == j])
  wj <- sapply(split(sj$pi[sj$id %in% ids], sj$id[sj$id %in% ids]), function(v) 1 / prod(v))
  a0$w[a0$time == j & !is.na(a0$y)] <- wj[as.character(a0$id[a0$time == j & !is.na(a0$y)])]
}
cat("观测值上的权重范围：", round(range(a0$w[!is.na(a0$y)]), 2), "（原书 1.0 至 2.1）\n")
write.csv(a0, "code/ch1718_data/amenorrhea_weights.csv", row.names = FALSE)

ao <- a0[!is.na(a0$y), ]
Xo <- Xfun(ao)
f_ipw <- glm(ao$y ~ Xo - 1, family = quasibinomial, weights = ao$w)
b_ipw <- coef(f_ipw); names(b_ipw) <- colnames(Xo)
V_ipw <- vcovCL(f_ipw, cluster = ao$id, type = "HC0", cadjust = FALSE)
cat("\n表 18.7（IPW-GEE，工作独立，三明治 SE，权重当作已知）：\n")
r7_ipw <- show_rates("IPW", b_ipw, V_ipw)

# 18.5 节：把权重模型的估计方程叠在一起，得到考虑权重估计的三明治方差
th <- coef(fr); Xr <- model.matrix(fr); ids_r <- st$id
Ubeta <- function(b, theta) {                                    # 每人的 IPW-GEE 得分（工作独立）
  pi_ <- expit(drop(Xr %*% theta)); st2 <- st; st2$pi <- pi_
  ww <- rep(1, nrow(ao))
  for (j in 2:4) {
    sj <- st2[st2$j <= j, ]; cpj <- tapply(sj$pi, sj$id, prod)
    k <- ao$time == j; ww[k] <- 1 / cpj[as.character(ao$id[k])]
  }
  mu <- expit(drop(Xo %*% b)); rowsum(Xo * (ww * (ao$y - mu)), ao$id)
}
Utheta <- rowsum(Xr * (st$R - fitted(fr)), ids_r)
allid <- sort(unique(ao$id)); Ub <- Ubeta(b_ipw, th)[as.character(allid), ]
Ut <- matrix(0, length(allid), ncol(Xr)); rownames(Ut) <- allid; Ut[rownames(Utheta), ] <- Utheta
Abb <- -jacobian(function(b) colSums(Ubeta(b, th)), b_ipw)
Abt <- -jacobian(function(tt) colSums(Ubeta(b_ipw, tt)), th)
Att <- crossprod(Xr * sqrt(fitted(fr) * (1 - fitted(fr))))
Ainv_bb <- solve(Abb)
# 调整后：Var(b) = Abb^-1 E[(Ub - Abt Att^-1 Ut)(...)'] Abb^-T
Qi <- Ub - Ut %*% t(Abt %*% solve(Att))
V_adj <- Ainv_bb %*% crossprod(Qi) %*% t(Ainv_bb)
V_un <- Ainv_bb %*% crossprod(Ub) %*% t(Ainv_bb)
# 原书 18.5 节的写法：S_i* = S_i(beta) 对 S_i(theta) 作多元线性回归的残差（用得分外积代替导数矩阵）
Sstar <- Ub - Ut %*% solve(crossprod(Ut)) %*% crossprod(Ut, Ub)
V_book <- Ainv_bb %*% crossprod(Sstar) %*% t(Ainv_bb)
cat("\n18.5 节：权重当已知与考虑权重估计的三明治 SE（回归系数）：\n")
print(round(cbind(Estimate = b_ipw, SE_known = sqrt(diag(V_un)), SE_vcovCL = sqrt(diag(V_ipw)),
                  SE_adj_deriv = sqrt(diag(V_adj)), SE_adj_book = sqrt(diag(V_book))), 4))
write.csv(data.frame(term = names(b_ipw), est = b_ipw, se_known = sqrt(diag(V_un)), se_adj = sqrt(diag(V_book))),
          "code/ch1718_data/ipw_adjusted_se.csv", row.names = FALSE)
r7_adj <- rates(b_ipw, V_book)
cat("考虑权重估计后，组间差的 SE：", round(r7_adj$SE, 4), "（权重当已知：", round(r7_ipw$SE, 4), "）\n")
write.csv(data.frame(月 = r7_ipw$月, 差 = r7_ipw$差, se_known = r7_ipw$SE, se_adj = r7_adj$SE),
          "code/ch1718_data/ipw_adjusted_rates.csv", row.names = FALSE)

# 多重插补：按时点依次用 logistic 回归插补（单调缺失），参数从近似后验 N(theta_hat, V_hat) 抽取；25 套
cat("\n多重插补（logistic 回归，25 套；每套用与表 18.5 相同的 GEE 分析）：\n")
t0 <- Sys.time()
imp_bin <- function() {
  wi <- wa
  for (j in 2:4) {
    prevs <- paste0("y.", 1:(j - 1)); cur <- paste0("y.", j)
    fml <- as.formula(paste(cur, "~ trt * (", paste(prevs, collapse = " + "), ")"))
    f <- glm(fml, family = binomial, data = wi[!is.na(wi[[cur]]), ])
    bt <- MASS::mvrnorm(1, coef(f), vcov(f))
    miss <- is.na(wi[[cur]]); Xm <- model.matrix(delete.response(terms(fml)), wi[miss, ])
    wi[[cur]][miss] <- rbinom(sum(miss), 1, expit(drop(Xm %*% bt)))
  }
  wi
}
mi_bin <- lapply(1:25, function(k) {
  wi <- imp_bin()
  d <- reshape(wi, direction = "long", varying = paste0("y.", 1:4), v.names = "y", timevar = "time", idvar = "id")
  d$t <- d$time - 1; d <- d[order(d$id, d$t), ]
  f <- fit_alr(d); list(b = f$coef[1:6], V = f$vcov[1:6, 1:6])
})
cat("（用时", format(round(Sys.time() - t0, 1)), "）\n")
# 对每个时点的率与组间差合并（先对每套插补算率与 SE，再按 Rubin 规则合并）
per <- lapply(mi_bin, function(z) rates(z$b, z$V))
rb_rate <- function(col, secol = NULL) {
  est <- sapply(per, `[[`, col)
  if (is.null(secol)) return(rowMeans(est))
  rubin(t(est), t(sapply(per, `[[`, secol))^2)
}
rbd <- rb_rate("差", "SE")
r7_mi <- data.frame(月 = c(3, 6, 9, 12), mg100 = rb_rate("mg100"), mg150 = rb_rate("mg150"), 差 = rbd$est, SE = rbd$se, z = rbd$est / rbd$se)
cat("MI\n"); print(cbind(r7_mi[1], round(r7_mi[-1], 3)), row.names = FALSE)
cat("原书 IPW 差 0.017(0.023) 0.084(0.026) 0.104(0.031) 0.049(0.037)；MI 差 0.016(0.026) 0.089(0.026) 0.113(0.030) 0.061(0.033)\n")

allr <- do.call(rbind, c(lapply(names(r5), function(n) cbind(method = n, r5[[n]])),
                         list(cbind(method = "IPW", r7_ipw), cbind(method = "MI", r7_mi))))
write.csv(allr, "code/ch1718_data/amenorrhea_rates_R.csv", row.names = FALSE)
cat("\n完成。\n")
