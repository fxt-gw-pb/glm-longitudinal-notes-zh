# 第 15–16 章 R 复算：15.4 节模拟（表 15.2）、癫痫 PQL/MQL/GEE（表 15.3–15.5）、闭经 PQL/MQL（表 15.6–15.7）、
# 第 16 章的衰减近似与心电图交叉试验（表 16.1–16.3 及抽样零、条件 ML 的敏感性分析）。
# 在 3_Fitzmaurice 目录下运行：taskpolicy -b Rscript code/ch1516_check.R > code/ch1516_check.out 2>&1
#
# PQL／MQL 自写，对应 SAS PROC GLIMMIX 的 METHOD=RSPL／RMPL（限制伪似然）：
#   每一步把工作响应 z 看作线性混合效应模型的响应，残差方差 = phi / w（w 是工作权重），phi 默认固定为 1；
#   方差成分用 REML（伪数据上的限制似然）估计，beta 用 GLS，b_i 用 BLUP。PQL 在当前 (beta, b_i) 处展开，MQL 在 (beta, 0) 处展开。
#   方差成分的标准误取伪 REML 对数似然的观测信息（数值 Hessian）。
suppressMessages({library(GLMMadaptive); library(MASS); library(numDeriv); library(geepack); library(survival)})
source("code/ch1213_alr.R")
dir.create("code/ch1516_data", showWarnings = FALSE)
TIGHT <- list(iter_EM = 0, tol1 = 1e-12, tol2 = 1e-12, tol3 = 1e-12, numeric_deriv = "cd")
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
tab <- function(est, se) data.frame(Estimate = round(est, 4), SE = round(se, 4), z = round(est / se, 2))

# ---------- 通用线性混合效应模型（逐个研究对象，适合小数据）----------
# theta：G 的下三角元素（按列）与可选的 log phi；返回 REML 对数似然及 GLS 估计
G_from <- function(th, q) { G <- matrix(0, q, q); G[lower.tri(G, TRUE)] <- th[seq_len(q * (q + 1) / 2)]; G[upper.tri(G)] <- t(G)[upper.tri(G)]; G }
lmm_reml <- function(th, dl, q, est_phi, out = FALSE) {
  G <- G_from(th, q); phi <- if (est_phi) th[length(th)] else 1
  if (phi <= 0 || any(eigen(G, symmetric = TRUE, only.values = TRUE)$values < -1e-10)) return(if (out) NULL else -1e10)
  p <- ncol(dl[[1]]$X); A <- matrix(0, p, p); u <- numeric(p); ld <- 0
  Vi <- vector("list", length(dl))
  for (k in seq_along(dl)) {
    d <- dl[[k]]; V <- d$Z %*% G %*% t(d$Z) + diag(phi / d$w, length(d$w))
    R <- chol(V); ld <- ld + 2 * sum(log(diag(R))); Vinv <- chol2inv(R); Vi[[k]] <- Vinv
    A <- A + t(d$X) %*% Vinv %*% d$X; u <- u + t(d$X) %*% Vinv %*% d$z
  }
  beta <- solve(A, u); rss <- 0
  for (k in seq_along(dl)) { r <- dl[[k]]$z - dl[[k]]$X %*% beta; rss <- rss + drop(t(r) %*% Vi[[k]] %*% r) }
  ll <- -0.5 * (ld + rss + determinant(A)$modulus)
  if (!out) return(ll)
  b <- lapply(seq_along(dl), function(k) drop(G %*% t(dl[[k]]$Z) %*% Vi[[k]] %*% (dl[[k]]$z - dl[[k]]$X %*% beta)))
  list(ll = ll, beta = drop(beta), A = A, b = b, G = G, phi = phi, Vi = Vi)
}
lmm_fit <- function(dl, q, est_phi, start) {
  o <- optim(start, function(t) -lmm_reml(t, dl, q, est_phi), method = "Nelder-Mead", control = list(maxit = 5000, reltol = 1e-14))
  o <- optim(o$par, function(t) -lmm_reml(t, dl, q, est_phi), method = "BFGS", control = list(maxit = 500, reltol = 1e-15))
  c(lmm_reml(o$par, dl, q, est_phi, out = TRUE), list(theta = o$par))
}
# 广义线性混合效应模型的 PQL／MQL（family: "poisson" 或 "binomial"，典则连接）
glmm_pl <- function(y, X, Z, id, offset = 0, family, method = c("PQL", "MQL"), est_phi = FALSE, tol = 1e-6, maxit = 200) {
  method <- match.arg(method); q <- ncol(Z); off <- rep_len(offset, length(y))
  inv <- if (family == "poisson") exp else plogis
  vf <- if (family == "poisson") function(m) m else function(m) m * (1 - m)
  beta <- coef(glm.fit(X, y, offset = off, family = if (family == "poisson") poisson() else binomial()))
  sp <- split(seq_along(y), id); bmat <- matrix(0, length(sp), q)
  th <- c(diag(q)[lower.tri(diag(q), TRUE)] * 0.3, if (est_phi) 1)
  for (it in seq_len(maxit)) {
    eta_fix <- drop(X %*% beta)
    zb <- numeric(length(y)); for (k in seq_along(sp)) zb[sp[[k]]] <- drop(Z[sp[[k]], , drop = FALSE] %*% bmat[k, ])
    lin <- if (method == "PQL") eta_fix + zb else eta_fix
    mu <- inv(off + lin); w <- vf(mu)
    z <- lin + (y - mu) / w
    dl <- lapply(sp, function(r) list(X = X[r, , drop = FALSE], Z = Z[r, , drop = FALSE], z = z[r], w = w[r]))
    f <- lmm_fit(dl, q, est_phi, th)
    dif <- max(abs(c(f$beta - beta, f$theta - th)))
    beta <- f$beta; th <- f$theta; bmat <- do.call(rbind, f$b)
    if (dif < tol) break
  }
  # 方差成分的标准误：伪 REML 的观测信息
  H <- hessian(function(t) lmm_reml(t, dl, q, est_phi), th)
  se_th <- sqrt(diag(solve(-H)))
  Vmod <- solve(f$A)
  # 经验（三明治）方差：伪数据上的 sum X_i' V_i^{-1} r_i r_i' V_i^{-1} X_i
  M <- Reduce(`+`, lapply(seq_along(dl), function(k) { u <- t(dl[[k]]$X) %*% f$Vi[[k]] %*% (dl[[k]]$z - dl[[k]]$X %*% beta); u %*% t(u) }))
  list(beta = setNames(beta, colnames(X)), se_model = sqrt(diag(Vmod)), se_emp = sqrt(diag(Vmod %*% M %*% Vmod)),
       theta = th, se_theta = se_th, iter = it, b = bmat)
}

# ---------- 只有随机截距的快速版本（向量化，供 N = 5000 的模拟和闭经数据用）----------
ri_reml <- function(lt, z, X, idx, w, out = FALSE) {
  t2 <- exp(lt); s <- rowsum(w, idx)[, 1]; cc <- t2 / (1 + t2 * s)
  Xw <- rowsum(X * w, idx); zw <- rowsum(w * z, idx)[, 1]
  A <- crossprod(X * w, X) - crossprod(Xw * sqrt(cc)); u <- crossprod(X, w * z)[, 1] - colSums(Xw * (cc * zw))
  beta <- solve(A, u); r <- z - drop(X %*% beta); rw <- rowsum(w * r, idx)[, 1]
  rss <- sum(w * r^2) - sum(cc * rw^2); ld <- -sum(log(w)) + sum(log1p(t2 * s))
  ll <- -0.5 * (ld + rss + determinant(A)$modulus)
  if (!out) return(ll)
  list(ll = ll, beta = beta, A = A, b = t2 * rw / (1 + t2 * s), cc = cc, Xw = Xw, r = r)
}
glmm_ri <- function(y, X, id, family = "binomial", method = "PQL", tol = 1e-6, maxit = 300) {
  idx <- as.integer(factor(id)); inv <- if (family == "poisson") exp else plogis
  vf <- if (family == "poisson") function(m) m else function(m) m * (1 - m)
  beta <- coef(glm.fit(X, y, family = if (family == "poisson") poisson() else binomial())); b <- numeric(max(idx)); lt <- log(0.5)
  for (it in seq_len(maxit)) {
    lin <- drop(X %*% beta) + if (method == "PQL") b[idx] else 0
    mu <- inv(lin); w <- vf(mu); z <- lin + (y - mu) / w
    lt_new <- optimize(function(l) -ri_reml(l, z, X, idx, w), c(-12, 5), tol = 1e-12)$minimum
    f <- ri_reml(lt_new, z, X, idx, w, out = TRUE)
    dif <- max(abs(c(f$beta - beta, lt_new - lt))); beta <- f$beta; b <- f$b; lt <- lt_new
    if (dif < tol) break
  }
  t2 <- exp(lt); h <- hessian(function(v) ri_reml(log(v), z, X, idx, w), t2)
  Vmod <- solve(f$A)
  U <- rowsum(X * (w * f$r), idx) - f$Xw * (f$cc * rowsum(w * f$r, idx)[, 1])
  list(beta = setNames(drop(beta), colnames(X)), se_model = sqrt(diag(Vmod)), se_emp = sqrt(diag(Vmod %*% crossprod(U) %*% Vmod)),
       s2 = t2, se_s2 = sqrt(1 / -h[1, 1]), iter = it)
}

cat("==== 1. 15.4 节的模拟（表 15.2）====\n")
mprob <- function(m, s2 = 1) integrate(function(b) expit(m + b) * dnorm(b, 0, sqrt(s2)), -Inf, Inf, rel.tol = 1e-12)$value
bm1 <- qlogis(mprob(1.5)); bm2 <- qlogis(mprob(-1.5)) - bm1
cat("边际模型的真值：beta1 =", round(bm1, 4), "，beta2 =", round(bm2, 4), "（原书 1.257、-2.514）；基线边际概率", round(mprob(1.5), 4),
    "（原书约 0.78）\n")
cat("衰减近似 (1 + 0.346)^(-1/2) * (1.5, -3) =", round(c(1.5, -3) / sqrt(1.346), 4), "\n")
cat("按原书取整的真值算表 15.2 的相对偏倚（%）：\n")
tb <- data.frame(n = c(4, 8, 16, 32, 64, 128),
                 PQL1 = c(1.310, 1.370, 1.415, 1.443, 1.470, 1.490), MQL1 = c(1.257, 1.267, 1.263, 1.255, 1.255, 1.263),
                 PQL2 = c(-2.619, -2.752, -2.844, -2.902, -2.939, -2.972), MQL2 = c(-2.513, -2.545, -2.539, -2.511, -2.510, -2.519),
                 PQLv = c(0.647, 0.780, 0.864, 0.947, 0.962, 0.971))
print(data.frame(n = tb$n, PQL1 = round(100 * abs(tb$PQL1 / 1.5 - 1), 1), MQL1 = round(100 * abs(tb$MQL1 / 1.257 - 1), 2),
                 PQL2 = round(100 * abs(tb$PQL2 / -3 - 1), 1), MQL2 = round(100 * abs(tb$MQL2 / -2.514 - 1), 2),
                 PQLv = round(100 * abs(tb$PQLv - 1), 1)))
cat("（原书 MQL1 一列：0.0、0.8、0.5、0.6、0.2、0.5；n = 32 与 n = 64 的估计都是 1.255，偏倚却写成 0.6% 与 0.2%）\n")
set.seed(20261203); sim <- NULL
for (n in c(4, 8, 16, 32, 64, 128)) {
  N <- 5000; id <- rep(seq_len(N), each = n); t <- rep(rep(0:1, each = n / 2), N)
  y <- rbinom(N * n, 1, plogis(1.5 - 3 * t + rnorm(N)[id])); X <- cbind(1, t)
  fp <- glmm_ri(y, X, id, "binomial", "PQL"); fm <- glmm_ri(y, X, id, "binomial", "MQL")
  sim <- rbind(sim, data.frame(n = n, PQL_b1 = fp$beta[1], PQL_b2 = fp$beta[2], PQL_s2 = fp$s2, MQL_b1 = fm$beta[1], MQL_b2 = fm$beta[2],
                               MQL_s2 = fm$s2, it_pql = fp$iter, it_mql = fm$iter))
}
rownames(sim) <- NULL
cat("\n自己的一次模拟（N = 5000；PQL／MQL 为 RSPL／RMPL，phi = 1）：\n"); print(round(sim, 3))
write.csv(sim, "code/ch1516_data/sim_table152.csv", row.names = FALSE)
cat("耗时", round(difftime(Sys.time(), t00, units = "mins"), 1), "分钟\n")

cat("\n==== 2. 抗癫痫药 progabide（表 15.3–15.5，去掉 49 号患者）====\n")
ep <- as.data.frame(ala2e::epilepsy)
el <- do.call(rbind, lapply(0:4, function(j) data.frame(id = ep$id, trt = ep$trt, j = j, y = ep[[paste0("y", j)]],
                                                       T = ifelse(j == 0, 8, 2), time = as.numeric(j > 0))))
el <- el[order(el$id, el$j), ]; el58 <- el[el$id != 49, ]
write.csv(el58, "code/ch1516_data/epilepsy58_long.csv", row.names = FALSE)
Xe <- cbind(Intercept = 1, Time = el58$time, Trt = el58$trt, TrtTime = el58$trt * el58$time); Ze <- cbind(1, el58$time)
show_pl <- function(f, emp = FALSE, labs = c("g11", "g12", "g22")) {
  print(tab(f$beta, if (emp) f$se_emp else f$se_model))
  print(data.frame(par = c(labs, if (length(f$theta) > length(labs)) "phi"), Estimate = round(f$theta, 4), SE = round(f$se_theta, 4)))
  cat("迭代", f$iter, "次\n")
}
p3 <- glmm_pl(el58$y, Xe, Ze, el58$id, log(el58$T), "poisson", "PQL")
cat("表 15.3（PQL，phi = 1，基于模型的 SE）：\n"); show_pl(p3)
cat("基于模型的 SE 与经验 SE 对照：", round(p3$se_emp, 4), "\n")
cat("安慰剂组率比变化 1 - e^0.0115 =", round(1 - exp(p3$beta[2]), 3), "；progabide 组 1 - e^(0.0115 - 0.3415) =",
    round(1 - exp(-0.33), 3), "\n")
p3f <- glmm_pl(el58$y, Xe, Ze, el58$id, log(el58$T), "poisson", "PQL", est_phi = TRUE)
cat("\nPQL，phi 一并估计（原书 phi = 1.94，beta4 = -0.303，SE 0.151）：\n"); show_pl(p3f)
m4 <- glmm_pl(el58$y, Xe, Ze, el58$id, log(el58$T), "poisson", "MQL")
cat("\n表 15.4（MQL，phi = 1，经验 SE）：\n"); show_pl(m4, emp = TRUE)
cat("beta4 比 PQL 小", round(100 * (1 - m4$beta[4] / p3$beta[4]), 1), "%（原书约 12%）；截距大",
    round(100 * (m4$beta[1] / p3$beta[1] - 1), 1), "%（原书约 35%）；按表值 1.3476/1.0869 =", round(1.3476 / 1.0869, 4), "\n")
g5 <- geeglm(y ~ time * trt + offset(log(T)), id = id, data = el58, family = poisson, corstr = "unstructured")
cat("\n表 15.5（GEE，非结构化工作协方差，经验 SE；geepack）：\n")
print(tab(coef(g5), sqrt(diag(vcov(g5)))))
# SAS PROC GENMOD 的非结构化工作相关：R_jk = sum_i e_ij e_ik / {(N - p) phi}，phi = sum e^2 / (n_总 - p)（e 为 Pearson 残差）；
# geepack 两处分母都不减 p。自写 Fisher 得分迭代 + 三明治。
gee_un_sas <- function(d, minus_p = TRUE) {
  ids <- unique(d$id); Nn <- length(ids); p <- 4; beta <- c(1, 0, 0, 0)
  Xof <- function(r) cbind(1, r$time, r$trt, r$trt * r$time)
  sub <- lapply(ids, function(k) d[d$id == k, ])
  for (it in 1:200) {
    E <- t(sapply(sub, function(r) { mu <- r$T * exp(drop(Xof(r) %*% beta)); (r$y - mu) / sqrt(mu) }))
    phi <- sum(E^2) / (length(E) - if (minus_p) p else 0)
    R <- crossprod(E) / (Nn - if (minus_p) p else 0) / phi; diag(R) <- 1
    A <- matrix(0, p, p); u <- numeric(p); M <- matrix(0, p, p)
    for (r in sub) {
      X <- Xof(r); mu <- r$T * exp(drop(X %*% beta)); D <- mu * X
      Vi <- solve(phi * diag(sqrt(mu)) %*% R %*% diag(sqrt(mu)))
      ui <- t(D) %*% Vi %*% (r$y - mu); A <- A + t(D) %*% Vi %*% D; u <- u + ui; M <- M + ui %*% t(ui)
    }
    dlt <- solve(A, u); beta <- beta + drop(dlt); if (max(abs(dlt)) < 1e-10) break
  }
  Ai <- solve(A); list(beta = setNames(beta, colnames(Xe)), se = sqrt(diag(Ai %*% M %*% Ai)), R = R, phi = phi)
}
g5s <- gee_un_sas(el58)
cat("表 15.5（按 SAS 的矩估计，分母减 p）：\n"); print(tab(g5s$beta, g5s$se))
cat("工作相关矩阵：\n"); print(round(g5s$R, 3))
g5n <- gee_un_sas(el58, FALSE); cat("分母不减 p（等于 geepack）：", round(g5n$beta, 4), "\n")
# 也用独立与可交换工作相关对照
for (cs in c("independence", "exchangeable")) {
  g <- geeglm(y ~ time * trt + offset(log(T)), id = id, data = el58, family = poisson, corstr = cs)
  cat(cs, "：", paste(round(coef(g), 4), collapse = "  "), "\n")
}
# 第 14 章的 ML（50 点自适应求积）作对照
f7 <- mixed_model(y ~ time * trt + offset(log(T)), random = ~ time | id, data = el58, family = poisson(),
                  control = c(list(nAGQ = 50), TIGHT))
cat("\n对照：表 14.7 的 ML 估计：", round(fixef(f7), 4), "；G =", round(f7$D[lower.tri(f7$D, TRUE)], 4), "\n")
ep_tab <- rbind(data.frame(method = "ML", par = c(names(fixef(f7)), "g11", "g12", "g22"), est = c(fixef(f7), f7$D[lower.tri(f7$D, TRUE)]),
                           se = c(sqrt(diag(vcov(f7)))[1:4], NA, NA, NA)),
                data.frame(method = "PQL", par = c(colnames(Xe), "g11", "g12", "g22"), est = c(p3$beta, p3$theta), se = c(p3$se_model, p3$se_theta)),
                data.frame(method = "MQL", par = c(colnames(Xe), "g11", "g12", "g22"), est = c(m4$beta, m4$theta), se = c(m4$se_emp, m4$se_theta)),
                data.frame(method = "GEE", par = colnames(Xe), est = g5s$beta, se = g5s$se))
write.csv(ep_tab, "code/ch1516_data/epilepsy_methods.csv", row.names = FALSE)
cat("耗时", round(difftime(Sys.time(), t00, units = "mins"), 1), "分钟\n")

cat("\n==== 3. 避孕试验：闭经（表 15.6–15.7）====\n")
a0 <- as.data.frame(ala2e::amenorrhea); a <- a0[!is.na(a0$y), ]; a <- a[order(a$id, a$time), ]
write.csv(a, "code/ch1516_data/amenorrhea_long.csv", row.names = FALSE)
Xa <- cbind(Intercept = 1, Time = a$time, Time2 = a$time^2, DoseTime = a$trt * a$time, DoseTime2 = a$trt * a$time^2)
p6 <- glmm_ri(a$y, Xa, a$id, "binomial", "PQL")
cat("表 15.6（PQL，phi = 1）：\n"); print(tab(p6$beta, p6$se_model)); cat("sigma_b^2 =", round(p6$s2, 4), "，SE", round(p6$se_s2, 4), "；迭代", p6$iter, "\n")
p6g <- glmm_pl(a$y, Xa, matrix(1, nrow(a), 1), a$id, 0, "binomial", "PQL")
cat("同一模型用逐个研究对象的通用版本核对：", round(p6g$beta, 4), round(p6g$theta, 4), round(p6g$se_theta, 4), "\n")
cat("低剂量 log odds 增量：", round(sapply(1:4, function(t) sum(p6$beta[2:3] * c(t, t^2))), 2), "\n")
cat("按原书表值：", round(sapply(1:4, function(t) 0.7735 * t - 0.0267 * t^2), 4), "；OR", round(exp(c(0.75, 1.44, 2.08, 2.67)), 2), "\n")
m7 <- glmm_ri(a$y, Xa, a$id, "binomial", "MQL")
cat("\n表 15.7（MQL，phi = 1，经验 SE）：\n"); print(tab(m7$beta, m7$se_emp)); cat("sigma_b^2 =", round(m7$s2, 4), "，SE", round(m7$se_s2, 4), "\n")
cat("MQL 基于模型的 SE：", round(m7$se_model, 4), "\n")
gA <- geeglm(y ~ time + I(time^2) + time:trt + I(time^2):trt, id = id, data = a, family = binomial, corstr = "exchangeable")
cat("对照：可交换 GEE：", round(coef(gA), 4), "\n")
fa <- mixed_model(y ~ time + I(time^2) + time:trt + I(time^2):trt, random = ~ 1 | id, data = a, family = binomial(),
                  control = c(list(nAGQ = 50), TIGHT))
cat("对照：表 14.2 的 ML：", round(fixef(fa), 4), "，sigma_b^2 =", round(fa$D[1, 1], 4), "；ML/PQL 方差之比", round(fa$D[1, 1] / p6$s2, 2), "\n")
am_tab <- rbind(data.frame(method = "ML", par = c(colnames(Xa), "s2"), est = c(fixef(fa), fa$D[1, 1])),
                data.frame(method = "PQL", par = c(colnames(Xa), "s2"), est = c(p6$beta, p6$s2)),
                data.frame(method = "MQL", par = c(colnames(Xa), "s2"), est = c(m7$beta, m7$s2)),
                data.frame(method = "GEE", par = colnames(Xa), est = coef(gA)))
write.csv(am_tab, "code/ch1516_data/amenorrhea_methods.csv", row.names = FALSE)
cat("耗时", round(difftime(Sys.time(), t00, units = "mins"), 1), "分钟\n")

cat("\n==== 4. 第 16 章：衰减近似 ====\n")
k2 <- (16 * sqrt(3) / (15 * pi))^2
cat("k^2 = (16 sqrt(3) / (15 pi))^2 =", round(k2, 4), "；sigma^2 = 3.5、9 时 beta*/beta =", round(sqrt(1 + k2 * c(3.5, 9)), 3), "\n")
cat("图 16.1（beta1 = -1.5，beta2 = 0.75，g11 = 4）：近似边际斜率", round(0.75 / sqrt(1 + k2 * 4), 4), "\n")
tt <- seq(-4, 8, by = 0.01); pm <- sapply(-1.5 + 0.75 * tt, mprob, s2 = 4)
cat("  边际 logit 在 t = 0、2、4 的数值斜率：", round(diff(qlogis(pm))[match(c(0, 2, 4), round(tt[-1], 2))] / 0.01, 4), "\n")

cat("\n==== 5. 心电图交叉试验（表 16.1–16.3）====\n")
cnt <- data.frame(seq = rep(1:2, each = 4), y1 = rep(c(1, 1, 0, 0), 2), y2 = rep(c(1, 0, 1, 0), 2), n = c(6, 0, 6, 22, 9, 4, 2, 18))
cat("S_i（异常次数）分布：", tapply(cnt$n, cnt$y1 + cnt$y2, sum), "；百分比", round(100 * tapply(cnt$n, cnt$y1 + cnt$y2, sum) / 67), "\n")
mk_long <- function(cnt, rep_w = 1) {
  rows <- cnt[rep(seq_len(nrow(cnt)), round(cnt$n * rep_w)), ]; rows$id <- seq_len(nrow(rows))
  d <- rbind(data.frame(id = rows$id, period = 0, y = rows$y1, trt = as.numeric(rows$seq == 2)),
             data.frame(id = rows$id, period = 1, y = rows$y2, trt = as.numeric(rows$seq == 1)))
  d[order(d$id, d$period), ]
}
ecg <- mk_long(cnt)
fit_alr <- function(d) alr_fit(d$y, cbind(Intercept = 1, Treatment = d$trt, Period = d$period), d$id, d$period + 1, function(j, k) 1, 1)
fa16 <- fit_alr(ecg)
cat("表 16.2（ALR，可交换对数比值比）：\n"); print(alr_tab(fa16))
cat("e^0.5689 =", round(exp(0.5689), 3), "，e^3.5617 =", round(exp(3.5617), 2), "\n")
# 随机截距 logistic：按 8 种模式加频数权重，100 点自适应 Gauss-Hermite 求积
pat <- do.call(rbind, lapply(seq_len(nrow(cnt)), function(r) data.frame(pid = r, period = 0:1, y = c(cnt$y1[r], cnt$y2[r]),
                                                                    trt = if (cnt$seq[r] == 1) c(0, 1) else c(1, 0))))
fit_g16 <- function(wts) {
  keep <- wts > 0
  mixed_model(y ~ trt + period, random = ~ 1 | pid, data = pat[pat$pid %in% which(keep), ], family = binomial(),
              weights = wts[keep], control = c(list(nAGQ = 100), TIGHT))
}
g16 <- fit_g16(cnt$n)
s16 <- summary(g16)$coef_table
cat("\n表 16.3（随机截距 logistic，100 点自适应求积）：\n"); print(tab(s16[, 1], s16[, 2]))
print(vc_tab(g16)); cat("logLik", round(as.numeric(logLik(g16)), 4), "\n")
cat("e^1.8631 =", round(exp(1.8631), 2), "；固定效应之比（表 16.3／表 16.2）", round(c(-4.0816, 1.8631, 1.0376) / c(-1.2433, 0.5689, 0.2951), 2),
    "；SE 之比", round(c(1.6710, 0.9269, 0.8189) / c(0.2999, 0.2335, 0.2319), 2), "\n")
cat("衰减近似：1.8631 / sqrt(1 + 0.346 * 24.43) =", round(1.8631 / sqrt(1 + k2 * 24.4345), 4), "（GEE 0.5689）\n")
# 抽样零加 1/4
cnt2 <- cnt; cnt2$n[2] <- 0.25
ecg4 <- mk_long(transform(cnt2, n = n * 4))
fa4 <- fit_alr(ecg4); se4 <- sqrt(diag(fa4$vcov)) * 2   # 数据复制 4 份后的三明治 SE 乘 2，等于频数权重 1/4 的结果
cat("\n抽样零加 1/4：边际模型 beta2 =", round(fa4$coef[2], 4), "（SE", round(se4[2], 4), "；原书 0.55，0.236）\n")
g4 <- fit_g16(cnt2$n); s4 <- summary(g4)$coef_table
cat("               混合效应模型 beta2 =", round(s4[2, 1], 4), "（SE", round(s4[2, 2], 4), "），g11 =", round(g4$D[1, 1], 3),
    "（原书 1.64，0.821，20.7）\n")
# 条件 ML：只有不一致配对有信息；序列 1 中 (0,1) 对 (1,0) 给出 beta2 + beta3，序列 2 中 (0,1) 对 (1,0) 给出 beta3 - beta2
cml <- function(n10a, n01a, n10b, n01b) {
  d1 <- log(n01a / n10a); d2 <- log(n01b / n10b)
  c(beta2 = (d1 - d2) / 2, se = sqrt(1 / n01a + 1 / n10a + 1 / n01b + 1 / n10b) / 2)
}
cm <- cml(0.25, 6, 4, 2)
cat("条件 ML（加 1/4 后）：beta2 =", round(cm[1], 4), "，SE", round(cm[2], 4), "（原书 1.94，1.109）\n")
# 用 clogit 核对（频数权重）
dd <- ecg4
cfit <- clogit(y ~ trt + period + strata(id), data = dd, method = "exact")
cat("clogit 核对（数据复制 4 份，SE 乘 2）：", round(coef(cfit)[1], 4), round(2 * sqrt(vcov(cfit)[1, 1]), 4), "\n")
hz <- (cm[1] - s4[2, 1]) / sqrt(cm[2]^2 - s4[2, 2]^2)
cat("Hausman 类检验 Z =", round(hz, 3), "，双侧 p =", round(2 * pnorm(-abs(hz)), 3), "；按原书取整的数",
    round((1.94 - 1.64) / sqrt(1.109^2 - 0.821^2), 3), "（原书 Z = 0.402，p > 0.65）\n")
# 各 S_i 组的经验 BLUP
eb <- ranef(g16); bl <- rep(NA, nrow(cnt)); bl[as.integer(rownames(eb))] <- eb[, 1]
cat("各模式的经验 BLUP：\n"); print(data.frame(cnt, blup = round(bl, 3)))
write.csv(data.frame(cnt, blup = bl), "code/ch1516_data/ecg_blup.csv", row.names = FALSE)
cat("\n总耗时", round(difftime(Sys.time(), t00, units = "mins"), 1), "分钟\n")
