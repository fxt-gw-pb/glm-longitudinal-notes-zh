# 第 14 章 R 复算：14.3 节的假想数值、闭经（表 14.2–14.4）、癫痫（表 14.6–14.8）、关节炎（表 14.9）。
# 在 3_Fitzmaurice 目录下运行：taskpolicy -b Rscript code/ch14_check.R > code/ch14_check.out 2>&1
# 原书用 SAS PROC GLIMMIX 的自适应 Gauss 求积（50 点；表 14.9 为 30 点）。这里用 GLMMadaptive（自适应 Gauss-Hermite 求积，
# 收敛容差要调紧，默认容差下截距差 0.02）；比例优势模型 GLMMadaptive 不支持，自写二维 Gauss-Hermite 求积的边际似然。
suppressMessages({library(GLMMadaptive); library(lme4); library(MASS); library(numDeriv)})
source("code/ch1213_alr.R")
dir.create("code/ch14_data", showWarnings = FALSE)
TIGHT <- list(iter_EM = 0, tol1 = 1e-12, tol2 = 1e-12, tol3 = 1e-12, numeric_deriv = "cd")
wald <- function(b, V, L) { e <- L %*% b; drop(t(e) %*% solve(L %*% V %*% t(L)) %*% e) }
expit <- plogis
t00 <- Sys.time()

# GLMMadaptive 的方差成分按 log-Cholesky 参数化，标准误用 delta 法换到 G 的元素上
vc_tab <- function(f) {
  V <- vcov(f); nm <- grep("^D_", rownames(V), value = TRUE)
  if (nrow(f$D) > 1 && length(nm) == nrow(f$D)) {    # G 取对角（random = ~ x || id）：参数是 log 方差；只有随机截距时参数是 log sd，走下面的 Cholesky 分支
    v <- diag(f$D); s <- v * sqrt(diag(V[nm, nm, drop = FALSE]))
    return(data.frame(par = paste0("g", seq_along(v), seq_along(v)), Estimate = round(v, 4), SE = round(s, 4)))
  }
  x <- GLMMadaptive:::chol_transf(f$D)
  fun <- function(x) { D <- GLMMadaptive:::chol_transf(x); D[upper.tri(D, TRUE)] }
  J <- jacobian(fun, x); Vd <- J %*% V[nm, nm] %*% t(J)
  k <- nrow(f$D); idx <- which(upper.tri(f$D, TRUE), arr.ind = TRUE)
  data.frame(par = paste0("g", idx[, 1], idx[, 2]), Estimate = round(fun(x), 4), SE = round(sqrt(diag(Vd)), 4))
}
fe_tab <- function(f) { s <- summary(f)$coef_table; data.frame(Estimate = round(s[, 1], 4), SE = round(s[, 2], 4), z = round(s[, 3], 2)) }

cat("==== 0. 14.3 节的假想数值（表 14.1、图 14.1）====\n")
p0 <- c(A = 0.80, B = 0.50, C = 0.20); p1 <- c(A = 0.67, B = 0.33, C = 0.11)
lor <- qlogis(p1) - qlogis(p0)
cat("表 14.1 第 5 列 log OR：", round(lor, 3), "；平均", round(mean(lor), 4), "（原书 -0.68、-0.71、-0.70，平均 -0.697）\n")
cat("总体平均：基线", mean(p0), "，基线后", round(mean(p1), 4), "；log(0.37/0.63) =", round(qlogis(0.37), 4), "；相对 -0.697 小",
    round(100 * (1 - qlogis(0.37) / -0.697), 1), "%\n")
mprob <- function(m, s = 1) integrate(function(b) expit(b) * dnorm(b, m, s), -Inf, Inf)$value
cat("图 14.1：基线中位概率", round(expit(1.5), 4), "，均值", round(mprob(1.5), 4), "（原书 0.82、0.7785）；95% 范围",
    round(expit(1.5 + c(-1, 1) * 1.96), 3), "\n")
cat("        基线后中位概率", round(expit(-1.5), 4), "，均值", round(mprob(-1.5), 4), "（原书 0.18、0.2215）；95% 范围",
    round(expit(-1.5 + c(-1, 1) * 1.96), 3), "\n")
bm <- qlogis(mprob(-1.5)) - qlogis(mprob(1.5))
cat("        总体 log odds", round(qlogis(mprob(1.5)), 3), "与", round(qlogis(mprob(-1.5)), 3), "，边际效应", round(bm, 3),
    "，比 -3.0 小", round(100 * (1 - bm / -3), 1), "%（原书 -2.514，约 15%）\n")
cat("        近似公式 beta* ≈ beta / sqrt(1 + 0.346 sigma^2)：", round(-3 / sqrt(1 + 0.346), 3), "\n")

cat("\n==== 1. 避孕试验：闭经（表 14.2–14.4）====\n")
a0 <- as.data.frame(ala2e::amenorrhea); a <- a0[!is.na(a0$y), ]; a <- a[order(a$id, a$time), ]
ni <- table(a$id)
cat("妇女", length(ni), "人，观测", nrow(a), "次；观测次数分布", paste(names(table(ni)), table(ni), sep = "次:", collapse = "，"),
    "；少于 4 次的占", round(100 * mean(ni < 4), 1), "%（原书 37%）\n")
cat("各时点闭经比例（低／高剂量）：\n"); print(round(with(a, tapply(y, list(剂量 = trt, 时间 = time), mean)), 3))
write.csv(a, "code/ch14_data/amenorrhea.csv", row.names = FALSE)
fa <- mixed_model(y ~ time + I(time^2) + time:trt + I(time^2):trt, random = ~ 1 | id, data = a,
                  family = binomial(), control = c(list(nAGQ = 50), TIGHT))
cat("\n表 14.2（50 点自适应 Gauss-Hermite 求积）：\n"); print(fe_tab(fa)); print(vc_tab(fa))
cat("logLik =", format(as.numeric(logLik(fa)), nsmall = 3), "\n")
b <- fixef(fa); Vb <- vcov(fa)[1:5, 1:5]
eff <- function(t, hi) sum(b[c("time", "I(time^2)")] * c(t, t^2)) + hi * sum(b[c("time:trt", "I(time^2):trt")] * c(t, t^2))
cat("低剂量 log odds 增量（3、6、9、12 个月）：", round(sapply(1:4, eff, hi = 0), 2), "，OR", round(exp(sapply(1:4, eff, hi = 0)), 1), "\n")
cat("高剂量 log odds 增量：", round(sapply(1:4, eff, hi = 1), 2), "，OR", round(exp(sapply(1:4, eff, hi = 1)), 1), "\n")
L12 <- c(0, 0, 0, 4, 16); e12 <- sum(L12 * b); s12 <- sqrt(drop(t(L12) %*% Vb %*% L12))
cat("12 个月高／低剂量 OR 之比", round(exp(e12), 2), "，95% CI", round(exp(e12 + c(-1, 1) * 1.96 * s12), 2), "（原书 1.66，1.03–2.66）\n")
s2 <- fa$D[1]
cat("基线闭经风险 95% 范围：", round(100 * expit(b[1] + c(-1, 1) * 1.96 * sqrt(s2)), 2), "%（原书 0.03% 至 64.68%）\n")
cat("潜变量组内相关 rho =", round(s2 / (s2 + pi^2 / 3), 3), "\n")
Ld <- rbind(c(0, 0, 0, 1, 0), c(0, 0, 0, 0, 1))
cat("H0: beta4 = beta5 = 0 的 W2 =", round(wald(b, Vb, Ld), 2), "（原书 12.4）\n")
ga <- glmer(y ~ time + I(time^2) + time:trt + I(time^2):trt + (1 | id), data = a, family = binomial, nAGQ = 25,
            control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))
cat("对照 lme4::glmer（nAGQ = 25）：", round(fixef(ga), 4), "；sigma2 =", round(VarCorr(ga)$id[1], 4), "；logLik =", round(as.numeric(logLik(ga)), 3), "\n")

cat("\n表 14.3（求积点数的敏感性；GLMMadaptive 的自适应求积。点数很少时各软件的实现不同，结果不可比；Laplace 近似见下面 lme4 的对照）：\n")
t3 <- t(sapply(c(1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 100), function(q) {
  t0 <- Sys.time()
  f <- tryCatch(mixed_model(y ~ time + I(time^2) + time:trt + I(time^2):trt, random = ~ 1 | id, data = a,
                            family = binomial(), control = c(list(nAGQ = q), TIGHT)), error = function(e) NULL)
  if (is.null(f)) return(c(q, NA, NA, NA, NA))
  c(q, round(as.numeric(logLik(f)), 3), round(f$D[1], 4), round(fixef(f)[1], 4), round(as.numeric(Sys.time() - t0, units = "secs"), 2))
}))
colnames(t3) <- c("求积点", "logLik", "sigma2", "截距", "秒"); print(t3)
write.csv(t3, "code/ch14_data/table14_3_R.csv", row.names = FALSE)
g1 <- glmer(y ~ time + I(time^2) + time:trt + I(time^2):trt + (1 | id), data = a, family = binomial, nAGQ = 1,
            control = glmerControl(optimizer = "bobyqa"))
cat("对照 lme4 Laplace（nAGQ = 1）：logLik =", round(as.numeric(logLik(g1)), 3), "，sigma2 =", round(VarCorr(g1)$id[1], 4), "\n")
cat("非自适应 Gauss-Hermite 求积（自写，固定参数为表 14.2 的估计值，只看对数似然的近似误差）：\n")
gh <- function(n) { i <- seq_len(n - 1); J <- matrix(0, n, n); J[cbind(i, i + 1)] <- J[cbind(i + 1, i)] <- sqrt(i / 2)
  e <- eigen(J, symmetric = TRUE); list(z = sqrt(2) * e$values, w = e$vectors[1, ]^2) }
Xa <- model.matrix(~ time + I(time^2) + time:trt + I(time^2):trt, a); sp <- split(seq_len(nrow(a)), a$id)
ll_nagq <- function(beta, s2, q, adaptive = FALSE) {
  g <- gh(q); eta <- drop(Xa %*% beta)
  sum(sapply(sp, function(r) {
    if (!adaptive) { bq <- sqrt(s2) * g$z; P <- sapply(bq, function(bb) prod(dbinom(a$y[r], 1, expit(eta[r] + bb)))); log(sum(g$w * P)) }
    else NA }))
}
for (q in c(5, 10, 20, 50)) cat("  ", q, "点：logLik =", round(ll_nagq(b, s2, q), 3), "\n")
cat("\n表 14.4（边际 logistic 模型，GEE／ALR，非结构化对数比值比）：\n")
pairs6 <- t(combn(4, 2))
zUN6 <- function(j, k) as.numeric(pairs6[, 1] == j & pairs6[, 2] == k)
Xm <- cbind(Intercept = 1, Time = a$time, Time2 = a$time^2, DoseTime = a$trt * a$time, DoseTime2 = a$trt * a$time^2)
t0 <- Sys.time(); fm <- alr_fit(a$y, Xm, a$id, a$time, zUN6, 6)
cat("（ALR 迭代", fm$iter, "次，", format(round(Sys.time() - t0, 1)), "）\n")
tm <- alr_tab(fm); rownames(tm)[6:11] <- paste0("alpha", pairs6[, 1], pairs6[, 2]); print(tm)
bm2 <- fm$coef[1:5]; Vm <- fm$vcov[1:5, 1:5]; em <- sum(L12 * bm2); sm <- sqrt(drop(t(L12) %*% Vm %*% L12))
cat("12 个月高／低剂量总体比值之比", round(exp(em), 2), "，95% CI", round(exp(em + c(-1, 1) * 1.96 * sm), 2), "（原书 1.30，0.98–1.71）\n")
cat("H0: beta4 = beta5 = 0 的 W2 =", round(wald(bm2, Vm, Ld), 2), "（原书 12.3）\n")
cat("固定效应与边际系数之比：", round(b / bm2, 3), "；近似因子 sqrt(1 + 0.346 sigma2) =", round(sqrt(1 + 0.346 * s2), 3), "\n")
# 作图用：两种模型的拟合概率
tt <- seq(0, 4, by = 0.05)
cur <- do.call(rbind, lapply(0:1, function(d) {
  Xt <- cbind(1, tt, tt^2, d * tt, d * tt^2)
  ss <- expit(drop(Xt %*% b))
  pa <- sapply(drop(Xt %*% b), function(m) integrate(function(u) expit(m + u) * dnorm(u, 0, sqrt(s2)), -Inf, Inf)$value)
  mm <- expit(drop(Xt %*% bm2))
  data.frame(dose = d, time = tt, ss = ss, pa_from_glmm = pa, marginal = mm)
}))
write.csv(cur, "code/ch14_data/amen_curves.csv", row.names = FALSE)
obs <- aggregate(y ~ trt + time, a, mean); write.csv(obs, "code/ch14_data/amen_obs.csv", row.names = FALSE)
eb <- ranef(fa); write.csv(data.frame(id = rownames(eb), b = eb[, 1], n = as.numeric(ni[rownames(eb)]),
                                       s = tapply(a$y, a$id, sum)[rownames(eb)]), "code/ch14_data/amen_eblup.csv", row.names = FALSE)

cat("\n==== 2. 抗癫痫药 progabide（表 14.6–14.8）====\n")
ep <- as.data.frame(ala2e::epilepsy)
cat("49 号患者：基线", ep$y0[ep$id == 49], "，随访", paste(unlist(ep[ep$id == 49, paste0("y", 1:4)]), collapse = "+"), "\n")
el <- do.call(rbind, lapply(0:4, function(j) data.frame(id = ep$id, trt = ep$trt, j = j, y = ep[[paste0("y", j)]],
                                                       T = ifelse(j == 0, 8, 2), time = as.numeric(j > 0))))
el <- el[order(el$id, el$j), ]; el$obs <- seq_len(nrow(el))
write.csv(el, "code/ch14_data/epilepsy_long.csv", row.names = FALSE)
cat("每周平均发作率（图 14.2 的数值）：\n"); print(round(with(el, tapply(y / T, list(组 = trt, 时段 = j), mean)), 2))
fit_pois <- function(d, random = ~ time | id) mixed_model(y ~ time * trt + offset(log(T)), random = random, data = d,
                                                         family = poisson(), control = c(list(nAGQ = 50), TIGHT))
f6 <- fit_pois(el)
cat("\n表 14.6（N = 59）：\n"); print(fe_tab(f6)); print(vc_tab(f6)); cat("logLik =", round(as.numeric(logLik(f6)), 3), "\n")
b6 <- fixef(f6); G6 <- f6$D
cat("基线发作率 95% 范围（每周）：", round(exp(b6[1] + c(-1, 1) * 1.96 * sqrt(G6[1, 1])), 2), "；按原书取整的数",
    round(exp(1.071 + c(-1, 1) * 1.96 * sqrt(0.501)), 2), "（原书 0.8 至 12.0）\n")
cat("progabide 组变化 95% 范围：", round(exp(sum(b6[c(2, 4)]) + c(-1, 1) * 1.96 * sqrt(G6[2, 2])), 3), "；按原书取整的数",
    round(exp(-0.307 + c(-1, 1) * 1.96 * sqrt(0.233)), 3), "（原书减少 71% 至增加 88%）\n")
cat("安慰剂 e^b2 =", round(exp(b6[2]), 3), "，progabide e^(b2+b4) =", round(exp(sum(b6[c(2, 4)])), 3), "\n")
el58 <- el[el$id != 49, ]
f7 <- fit_pois(el58)
cat("\n表 14.7（去掉 49 号，N = 58）：\n"); print(fe_tab(f7)); print(vc_tab(f7)); cat("logLik =", round(as.numeric(logLik(f7)), 3), "\n")
f7d <- fit_pois(el58, ~ time || id)
G2c <- 2 * (as.numeric(logLik(f7)) - as.numeric(logLik(f7d)))
cat("H0: g12 = 0 的似然比 G2 =", round(G2c, 2), "，P =", round(pchisq(G2c, 1, lower.tail = FALSE), 3), "（原书 0.08，p > 0.95）\n")
f8 <- mixed_model(y ~ time * trt + offset(log(T)), random = ~ time || id, data = el58, family = GLMMadaptive::negative.binomial(),
                  control = c(list(nAGQ = 50), TIGHT))
cat("\n表 14.8（负二项，G 取对角，N = 58）：\n"); print(fe_tab(f8)); print(vc_tab(f8))
lphi <- f8$phis; slphi <- sqrt(vcov(f8)["phi_1", "phi_1"])   # GLMMadaptive：Var = mu + mu^2 / phi，theta = 1 / phi
cat("theta = Var{exp(e_ij)} =", round(exp(-lphi), 4), "，SE =", round(exp(-lphi) * slphi, 4), "（原书 0.1173、0.0254）\n")
cat("与对角 G 的 Poisson 模型比较的似然比 G2 =", round(2 * (as.numeric(logLik(f8)) - as.numeric(logLik(f7d))), 1), "（原书 77.9）\n")
cat("对角 G 的 Poisson 模型（作对照）：\n"); print(fe_tab(f7d)); print(vc_tab(f7d))
cat("g22 相对表 14.7 减少", round(100 * (1 - f8$D[2, 2] / f7$D[2, 2]), 1), "%；Trt x Time 标准误之比", round(sqrt(vcov(f8)[4, 4] / vcov(f7)[4, 4]), 3), "\n")
gn <- glmer(y ~ time * trt + offset(log(T)) + (1 | id) + (0 + time | id) + (1 | obs), data = el58, family = poisson,
            control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))
cat("正态误差 e_ij 的扩展模型（lme4，Laplace 近似）：beta4 =", round(fixef(gn)[4], 4), "，SE =", round(sqrt(vcov(gn)[4, 4]), 4),
    "（原书 -0.3525，0.1608）\n"); print(VarCorr(gn), comp = "Variance")
# 作图用：经验 BLUP 与每个人的观测率
re6 <- ranef(f6); write.csv(data.frame(id = rownames(re6), b1 = re6[, 1], b2 = re6[, 2]), "code/ch14_data/epi_eblup.csv", row.names = FALSE)
# 观测计数的方差／均值比（去掉 49 号），以及三个模型的边际方差（按经验 BLUP 不易，直接给每时段样本方差／均值）
cat("各时段样本方差／均值（去掉 49 号）：\n"); print(round(with(el58, tapply(y, list(trt, j), var) / tapply(y, list(trt, j), mean)), 1))

cat("\n==== 3. 类风湿关节炎（表 14.9）====\n")
ar <- as.data.frame(ala2e::arthritis)
al <- do.call(rbind, lapply(1:4, function(j) data.frame(id = ar$id, trt = ar$trt, month = 2 * (j - 1), y = ar[[paste0("y", j)]])))
al <- al[!is.na(al$y), ]; al <- al[order(al$id, al$month), ]; al$sm <- sqrt(al$month)
cat("患者", length(unique(al$id)), "人，观测", nrow(al), "次\n")
write.csv(al, "code/ch14_data/arthritis_long.csv", row.names = FALSE)
spl <- split(seq_len(nrow(al)), al$id)
# 自写边际似然：logit Pr(Y <= k | b) = alpha_k + b1 Trt + b2 sqrt(Month) + b3 Trt x sqrt(Month) + b1i + b2i sqrt(Month)
# 二维 Gauss-Hermite 求积（非自适应），b = L z，L 为 G 的 Cholesky 因子
ord_ll <- function(par, Q = 30) {
  al4 <- par[1:4]; be <- par[5:7]; L <- matrix(c(par[8], par[9], 0, par[10]), 2)
  if (any(diff(al4) <= 0)) return(-1e10)
  g <- gh(Q); Z <- as.matrix(expand.grid(g$z, g$z)); W <- as.vector(outer(g$w, g$w))
  B <- Z %*% t(L)                                           # Q^2 x 2
  eta <- be[1] * al$trt + be[2] * al$sm + be[3] * al$trt * al$sm
  lin <- outer(eta, B[, 1], "+") + outer(al$sm, B[, 2])      # N x Q^2
  P <- matrix(0, nrow(lin), ncol(lin))
  for (k in 1:5) { r <- al$y == k; if (any(r)) P[r, ] <- (if (k == 5) 1 else expit(al4[k] + lin[r, , drop = FALSE])) -
                                                        (if (k == 1) 0 else expit(al4[k - 1] + lin[r, , drop = FALSE])) }
  lP <- log(pmax(P, 1e-300))
  S <- rowsum(lP, al$id)                                    # 每人 x 节点的对数似然
  m <- apply(S, 1, max)
  sum(m + log(drop(exp(S - m) %*% W)))
}
pf <- polr(factor(y) ~ trt * sm, data = al, method = "logistic")
st <- c(pf$zeta, -coef(pf), 2, 0, 0.5)
t0 <- Sys.time()
oo <- optim(st, function(p) -ord_ll(p, 20), method = "BFGS", control = list(maxit = 500, reltol = 1e-12))
oo <- optim(oo$par, function(p) -ord_ll(p, 30), method = "BFGS", control = list(maxit = 500, reltol = 1e-14))
cat("（优化", format(round(Sys.time() - t0, 1)), "，收敛码", oo$convergence, "）\n")
toG <- function(p) { L <- matrix(c(p[8], p[9], 0, p[10]), 2); G <- L %*% t(L); c(p[1:7], G[1, 1], G[2, 2], G[1, 2]) }
fromG <- function(q) { G <- matrix(c(q[8], q[10], q[10], q[9]), 2); L <- t(chol(G)); c(q[1:7], L[1, 1], L[2, 1], L[2, 2]) }
est <- toG(oo$par)
H <- hessian(function(q) ord_ll(fromG(q), 30), est)
se <- sqrt(diag(solve(-H)))
t9 <- data.frame(Estimate = round(est, 4), SE = round(se, 4), z = round(est / se, 2),
                 row.names = c(paste0("alpha", 1:4), "Trt", "sqrtMonth", "Trt x sqrtMonth", "g11", "g22", "g12"))
print(t9); cat("logLik =", round(-oo$value, 3), "\n")
for (Q in c(10, 20, 40)) cat("  同一组参数下 ", Q, " 点求积的 logLik =", round(ord_ll(oo$par, Q), 4), "\n")
b9 <- est[5:7]; g22 <- est[9]
cat("6 个月相对基线：安慰剂 OR =", round(exp(b9[2] * sqrt(6)), 2), "，auranofin OR =", round(exp(sum(b9[2:3]) * sqrt(6)), 2),
    "，两组之比", round(exp(b9[3] * sqrt(6)), 2), "（原书 2.66、7.11、2.67）\n")
cat("斜率 95% 范围：安慰剂", round(b9[2] + c(-1, 1) * 1.96 * sqrt(g22), 2), "，auranofin", round(sum(b9[2:3]) + c(-1, 1) * 1.96 * sqrt(g22), 2),
    "；斜率为正的比例", round(pnorm(b9[2] / sqrt(g22)), 3), round(pnorm(sum(b9[2:3]) / sqrt(g22)), 3), "（原书 76%、92%）\n")
cat("按原书数值：", round(0.400 + c(-1, 1) * 1.96 * sqrt(0.324), 2), round(0.801 + c(-1, 1) * 1.96 * sqrt(0.324), 2),
    round(pnorm(0.400 / sqrt(0.3243)), 3), round(pnorm(0.8005 / sqrt(0.3243)), 3), "\n")
cat("对照 polr（不含随机效应）：", round(c(pf$zeta, -coef(pf)), 4), "\n")
write.csv(data.frame(par = rownames(t9), t9), "code/ch14_data/table14_9_R.csv", row.names = FALSE)

cat("\n==== 4. 14.6 节：闭经数据的条件极大似然（条件 logistic 回归）与 GLMM 对照 ====\n")
suppressMessages(library(survival))
gi <- aggregate(y ~ id, a, function(v) c(n = length(v), s = sum(v)))
gi <- data.frame(id = gi$id, n = gi$y[, "n"], s = gi$y[, "s"])
cat("全 0：", sum(gi$s == 0), "人；全 1：", sum(gi$s == gi$n & gi$n > 0), "人（其中只有 1 次观测的", sum(gi$n == 1), "人必在这两类里）；",
    "进入条件似然的（响应有变化）：", sum(gi$s > 0 & gi$s < gi$n), "人\n")
cl <- clogit(y ~ time + I(time^2) + time:trt + I(time^2):trt + strata(id), data = a, method = "exact")
tc <- cbind(条件ML = coef(cl), SE = sqrt(diag(vcov(cl))), GLMM = b[-1], GLMM_SE = sqrt(diag(Vb))[-1])
print(round(tc, 4))
# 表 14.2 没有 Dose 主效应（随机化），但观测从 Time = 1 开始，等于假定两条二次曲线在 Time = 0 相交；
# clogit 的个体截距会吸收任何时不变的 Dose 主效应，所以要与加了 Dose 主效应的 GLMM 比较
fd <- mixed_model(y ~ trt + time + I(time^2) + time:trt + I(time^2):trt, random = ~ 1 | id, data = a,
                  family = binomial(), nAGQ = 50, control = TIGHT)
sd_ <- summary(fd)$coef_table
cat("GLMM 加 Dose 主效应：Dose =", round(sd_["trt", 1], 3), "（SE", round(sd_["trt", 2], 3), "），sigma2 =", round(fd$D[1], 3),
    "，logLik =", round(as.numeric(logLik(fd)), 3), "，与表 14.2 的似然比 G2 =", round(2 * (logLik(fd) - logLik(fa)), 2), "\n")
print(round(cbind(条件ML = coef(cl), SE = sqrt(diag(vcov(cl))), GLMM加Dose = sd_[-(1:2), 1], SE = sd_[-(1:2), 2]), 4))
a$last <- ave(a$time, a$id, FUN = max)
dd <- subset(a, time < 4); dd$drop <- as.integer(dd$time == dd$last)
gd <- summary(glm(drop ~ y + trt + factor(time), family = binomial, data = dd))$coefficients
cat("下一期脱落对本期闭经的 logistic 回归：系数", round(gd["y", 1], 3), "（SE", round(gd["y", 2], 3), "），OR =", round(exp(gd["y", 1]), 2),
    "；脱落依赖已观测的响应，不是 MCAR\n")

cat("\n总用时", format(round(Sys.time() - t00, 1)), "\n")
