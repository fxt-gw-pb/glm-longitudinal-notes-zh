# 交替 logistic 回归（ALR；Carey, Zeger & Diggle, 1993）：二分类纵向数据的 GEE，组内关联用两两对数比值比表示。
# SAS PROC GENMOD 的 REPEATED ... LOGOR= 选项用的就是这个算法。供 code/ch1213_check.R 调用。
#
# 均值模型   logit mu_ij = x_ij' beta
# 关联模型   log OR(Y_ij, Y_ik) = z_ijk' alpha            （j < k，按时点 waves 配对）
# beta 步：  sum_i D_i' V_i^{-1} (Y_i - mu_i) = 0，V_i 的协方差由 mu 与 OR 经 Plackett 公式得到联合概率
# alpha 步： 对每一对 (j, k)，zeta_ijk = Pr(Y_ij = 1 | Y_ik) 满足
#            logit zeta_ijk = y_ik * gamma_ijk + log{(mu_ij - nu_ijk) / (1 - mu_ij - mu_ik + nu_ijk)}，gamma_ijk = z_ijk' alpha。
#            估计方程 sum (d zeta / d alpha) (Y_ij - zeta_ijk) / {zeta (1 - zeta)} = 0。第二项（偏移量）通过 nu_ijk 也依赖 alpha，
#            求导时必须计入：d logit(zeta) / d gamma = y_ik - (1/p10 + 1/p00) * kappa，kappa = d nu / d gamma
#            = (1/p11 + 1/p10 + 1/p01 + 1/p00)^{-1}。这样 Y_ik = 0 的配对也有贡献，结果与配对方向 (j, k) 无关
#            （Kuk, 2004）。deriv = "offset-fixed" 是把偏移量当常数的错误写法，只留作对照。
# 标准误：  (beta, alpha) 两组估计方程合在一起的三明治估计量 I0^{-1} B I0^{-1}'。I0 是块下三角的拟 Fisher 信息
#            （beta 方程对 alpha 的导数取期望 0；Carey, Zeger & Diggle, 1993），按 (j, k) 与 (k, j) 两种配对方向各算一次取平均，
#            这样算出的标准误与 SAS PROC GENMOD（LOGOR=）的输出逐位一致。

plackett <- function(m1, m2, psi) {
  # 给定两个边际概率与比值比，返回 Pr(Y1 = 1, Y2 = 1)
  out <- m1 * m2
  k <- abs(psi - 1) > 1e-8
  a <- 1 + (m1[k] + m2[k]) * (psi[k] - 1)
  out[k] <- (a - sqrt(pmax(0, a^2 - 4 * psi[k] * (psi[k] - 1) * m1[k] * m2[k]))) / (2 * (psi[k] - 1))
  out
}

alr_prep <- function(y, X, id, wave, zfun, dir = "jk") {
  # 整理成按研究对象的列表；zfun(j, k) 返回第 j、k 时点那一对的关联设计向量
  ord <- order(id, wave)
  y <- y[ord]; X <- X[ord, , drop = FALSE]; id <- id[ord]; wave <- wave[ord]
  sp <- split(seq_along(y), id)
  lapply(sp, function(r) {
    w <- wave[r]; n <- length(r)
    pr <- if (n > 1) t(combn(n, 2)) else matrix(0L, 0, 2)
    if (dir == "kj") pr <- pr[, 2:1, drop = FALSE]
    Z <- if (nrow(pr)) do.call(rbind, lapply(seq_len(nrow(pr)), function(r) zfun(min(w[pr[r, ]]), max(w[pr[r, ]])))) else NULL
    list(y = y[r], X = X[r, , drop = FALSE], pr = pr, Z = Z)
  })
}

alr_ee <- function(beta, alpha, dat, deriv = "full") {
  # 每个研究对象对两组估计方程的贡献（行 = 研究对象），以及 beta、alpha 的 Fisher 信息近似
  p <- length(beta); q <- length(alpha)
  U <- matrix(0, length(dat), p + q); Ib <- matrix(0, p, p); Ia <- matrix(0, q, q); Iab <- matrix(0, q, p)
  for (i in seq_along(dat)) {
    s <- dat[[i]]; mu <- plogis(drop(s$X %*% beta)); n <- length(mu)
    D <- s$X * (mu * (1 - mu))
    V <- diag(mu * (1 - mu), n)
    if (nrow(s$pr)) {
      j <- s$pr[, 1]; k <- s$pr[, 2]
      psi <- exp(drop(s$Z %*% alpha))
      nu <- plackett(mu[j], mu[k], psi)
      V[cbind(j, k)] <- V[cbind(k, j)] <- nu - mu[j] * mu[k]
      p10 <- mu[j] - nu; p01 <- mu[k] - nu; p00 <- 1 - mu[j] - mu[k] + nu
      off <- log(p10 / p00)
      zeta <- plogis(s$y[k] * drop(s$Z %*% alpha) + off)
      kappa <- 1 / (1 / nu + 1 / p10 + 1 / p01 + 1 / p00)
      deta <- if (deriv == "full") s$y[k] - (1 / p10 + 1 / p00) * kappa else s$y[k]
      G <- s$Z * deta
      U[i, p + seq_len(q)] <- colSums(G * (s$y[j] - zeta))
      Ia <- Ia + crossprod(G * sqrt(zeta * (1 - zeta)))
      # d zeta / d beta，用于 I0 的左下块：先求 d nu / d mu（固定比值比），再链式到 beta
      dnj <- kappa * (1 / p10 + 1 / p00); dnk <- kappa * (1 / p01 + 1 / p00); yk <- s$y[k]
      dzj <- ifelse(yk == 1, dnj / mu[k], (1 - dnj) / (1 - mu[k]))
      dzk <- ifelse(yk == 1, (dnk - zeta) / mu[k], (zeta - dnk) / (1 - mu[k]))
      Iab <- Iab + crossprod(G, D[j, , drop = FALSE] * dzj + D[k, , drop = FALSE] * dzk)
    }
    Vi <- solve(V)
    U[i, seq_len(p)] <- drop(crossprod(D, Vi %*% (s$y - mu)))
    Ib <- Ib + crossprod(D, Vi %*% D)
  }
  list(U = U, Ib = Ib, Ia = Ia, Iab = Iab)
}

alr_fit <- function(y, X, id, wave, zfun, q, dir = "jk", deriv = "full", tol = 1e-8, maxit = 100) {
  stopifnot(!anyNA(y), !anyNA(X), !anyDuplicated(paste(id, wave)))
  dat <- alr_prep(y, X, id, wave, zfun, dir)
  beta <- coef(glm.fit(X, y, family = binomial())); alpha <- rep(0, q)
  for (it in seq_len(maxit)) {
    e <- alr_ee(beta, alpha, dat, deriv)
    db <- solve(e$Ib, colSums(e$U[, seq_along(beta), drop = FALSE]))
    beta <- beta + db
    e <- alr_ee(beta, alpha, dat, deriv)
    da <- solve(e$Ia, colSums(e$U[, length(beta) + seq_len(q), drop = FALSE]))
    alpha <- alpha + da
    if ((conv <- max(abs(c(db, da))) < tol)) break
  }
  if (!conv) warning("ALR 未收敛")
  # 三明治：I0 取两种配对方向的平均，B = sum U_i U_i'（完整导数下 U_i 与方向无关）
  th <- c(beta, alpha); p <- length(beta)
  I0 <- function(e) rbind(cbind(e$Ib, matrix(0, p, q)), cbind(e$Iab, e$Ia))
  e1 <- alr_ee(beta, alpha, dat, deriv)
  e2 <- alr_ee(beta, alpha, alr_prep(y, X, id, wave, zfun, if (dir == "kj") "jk" else "kj"), deriv)
  Ainv <- solve((I0(e1) + I0(e2)) / 2); Vs <- Ainv %*% crossprod(e1$U) %*% t(Ainv)
  names(th) <- c(colnames(X), paste0("alpha", seq_len(q)))
  dimnames(Vs) <- list(names(th), names(th))
  list(coef = th, vcov = Vs, iter = it, converged = conv, p = p)
}

alr_tab <- function(f) {
  se <- sqrt(diag(f$vcov))
  data.frame(Estimate = round(f$coef, 4), SE = round(se, 4), z = round(f$coef / se, 2))
}
