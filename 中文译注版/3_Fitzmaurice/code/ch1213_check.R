# 第 12–13 章 R 复算：Muscatine 肥胖、麻风杆菌计数、关节炎三个例子（表 13.1–13.12）。
# 在 3_Fitzmaurice 目录下运行：taskpolicy -b Rscript code/ch1213_check.R > code/ch1213_check.out 2>&1
# 注意：geepack 自带一个同名的 muscatine 数据集，这里一律写 ala2e::muscatine。
suppressMessages({library(geepack); library(MASS); library(sandwich)})
source("code/ch1213_alr.R")
dir.create("code/ch1213_data", showWarnings = FALSE)
ALR_DIR <- "jk"          # ALR 的配对方向；完整导数下结果与方向无关，见 ch1213_alr.R
wald <- function(b, V, L) { e <- L %*% b; drop(t(e) %*% solve(L %*% V %*% t(L)) %*% e) }
t00 <- Sys.time()

cat("==== 1. Muscatine 冠心病危险因素研究：肥胖（表 13.1–13.5）====\n")
m <- as.data.frame(lapply(as.data.frame(ala2e::muscatine), as.numeric))
cat("研究对象", length(unique(m$id)), "人；应有", nrow(m), "次观测，缺失", sum(is.na(m$y)), "次\n")
write.csv(m, "code/ch1213_data/muscatine.csv", row.names = FALSE)
cat("表 13.1（%）：\n")
t1 <- with(m, round(100 * tapply(y, list(paste(ifelse(gender == 1, "女", "男"), baseage - 1, "-", baseage + 1), occasion), mean, na.rm = TRUE), 1))
print(t1)
m <- m[!is.na(m$y), ]; m <- m[order(m$id, m$occasion), ]
m$Age <- m$age - 12
mbar <- with(as.data.frame(ala2e::muscatine), tapply(age - 12, id, mean)); m2bar <- with(as.data.frame(ala2e::muscatine), tapply((age - 12)^2, id, mean))
m$Abar <- mbar[as.character(m$id)]; m$A2bar <- m2bar[as.character(m$id)]
zUN <- function(j, k) c(j == 1 & k == 2, j == 1 & k == 3, j == 2 & k == 3) * 1
zTP <- function(j, k) c(k - j == 1, k - j == 2) * 1
zGF <- function(j, k) c(k - j == 1, k - j == 2, j == 2 & k == 3) * 1     # Toeplitz 加一项检验（原书 α3）
G <- m$gender; A <- m$Age
X2 <- cbind(Intercept = 1, Gender = G, Age = A, Age2 = A^2, GxAge = G * A, GxAge2 = G * A^2)
X3 <- X2[, 1:4]
X5 <- cbind(X3, Age3 = A^3)
fit <- function(X, z, q) { t0 <- Sys.time(); f <- alr_fit(m$y, X, m$id, m$occasion, z, q, dir = ALR_DIR)
  cat("  （ALR 迭代", f$iter, "次，", format(round(Sys.time() - t0, 1)), "）\n"); f }

cat("\n表 13.2（ALR，非结构化对数比值比）：\n"); f2 <- fit(X2, zUN, 3); print(alr_tab(f2))
cat("H0: 性别 × 年龄两项 = 0 的 Wald 统计量 W2 =", round(wald(f2$coef, f2$vcov, rbind(c(0,0,0,0,1,0,0,0,0), c(0,0,0,0,0,1,0,0,0))), 2), "（原书 0.91）\n")
og <- ordgee(factor(y, levels = 0:1, ordered = TRUE) ~ Gender + Age + Age2 + GxAge + GxAge2,
             id = m$id, waves = m$occasion, data = data.frame(y = m$y, X2[, -1]), corstr = "unstructured")
fx <- alr_fit(m$y, X2, m$id, m$occasion, zUN, 3, deriv = "offset-fixed")
cat("对照：α 方程把偏移量当常数（漏掉它对 α 的导数）时 α =", round(fx$coef[7:9], 4), "，标准误", round(sqrt(diag(fx$vcov))[7:9], 4), "\n")
cat("对照：geepack::ordgee（corstr = \"unstructured\"，Heagerty–Zeger 的另一套估计方程）的估计：\n"); print(round(cbind(rbind(summary(og)$mean[, 1:2], summary(og)$correlation[, 1:2])), 4))

cat("\n队列效应检验（横断面与纵向的年龄效应相等）：\n")
Xc <- cbind(Intercept = 1, Gender = G, Abar = m$Abar, A2bar = m$A2bar, GxAbar = G * m$Abar, GxA2bar = G * m$A2bar,
            dA = A - m$Abar, dA2 = A^2 - m$A2bar, GxdA = G * (A - m$Abar), GxdA2 = G * (A^2 - m$A2bar))
fc <- fit(Xc, zUN, 3)
Lc <- t(sapply(0:3, function(r) { l <- rep(0, 13); l[3 + r] <- 1; l[7 + r] <- -1; l }))
cat("W2 =", round(wald(fc$coef, fc$vcov, Lc), 2), "（4 df；原书 2.06）\n")

cat("\n表 13.3（去掉性别 × 年龄）：\n"); f3 <- fit(X3, zUN, 3); print(alr_tab(f3))
pr <- function(f, g, a) plogis(drop(cbind(1, g, a - 12, (a - 12)^2) %*% f$coef[1:4]))
cat("男孩 6、10、14、18 岁的估计肥胖概率：", round(pr(f3, 0, c(6, 10, 14, 18)), 2), "（原书 0.12 0.20 0.23 0.18）\n")
cat("女孩：", round(pr(f3, 1, c(6, 10, 14, 18)), 2), "（原书 0.13 0.22 0.26 0.20）\n")

cat("\n表 13.4（Toeplitz 对数比值比）：\n"); f4 <- fit(X3, zTP, 2); print(alr_tab(f4))
fg <- fit(X3, zGF, 3); cat("Toeplitz 拟合优度：α3 的 Wald Z =", round(fg$coef[7] / sqrt(fg$vcov[7, 7]), 2), "（原书 −0.99）\n")

cat("\n表 13.5（加年龄三次项）：\n"); f5 <- fit(X5, zUN, 3); print(alr_tab(f5))
X5g <- cbind(X5, GxAge = G * A, GxAge2 = G * A^2, GxAge3 = G * A^3)
f5g <- fit(X5g, zUN, 3)
cat("三次模型中性别交互（3 df）的 Wald 统计量 =", round(wald(f5g$coef, f5g$vcov, cbind(matrix(0, 3, 5), diag(3), matrix(0, 3, 3))), 2), "（原书 0.82）\n")
ages <- seq(6, 18, by = 0.1)
p5 <- function(g) plogis(drop(cbind(1, g, ages - 12, (ages - 12)^2, (ages - 12)^3) %*% f5$coef[1:5]))
write.csv(data.frame(age = ages, boys_q = pr(f3, 0, ages), girls_q = pr(f3, 1, ages), boys_c = p5(0), girls_c = p5(1)),
          "code/ch1213_data/muscatine_prob.csv", row.names = FALSE)
write.csv(data.frame(model = c("t13.2", "t13.3", "t13.4", "t13.5"),
                     a1 = c(f2$coef[7], f3$coef[5], f4$coef[5], f5$coef[6])), "code/ch1213_data/muscatine_alpha.csv", row.names = FALSE)

cat("\n==== 2. 麻风杆菌计数（表 13.6–13.11）====\n")
w <- as.data.frame(ala2e::leprosy); w$id <- seq_len(nrow(w)); w$drug <- as.character(w$drug)
cat("表 13.6（均值与方差）：\n"); print(aggregate(cbind(y1, y2) ~ drug, w, function(v) sprintf("%.1f (%.1f)", mean(v), var(v))))
L2 <- rbind(data.frame(id = w$id, drug = w$drug, time = 0, y = w$y1), data.frame(id = w$id, drug = w$drug, time = 1, y = w$y2))
L2 <- L2[order(L2$id, L2$time), ]
# 两个时点、可交换（即非结构化）工作相关的 Poisson GEE；phi 与 alpha 用 SAS PROC GENMOD 的矩估计（分母减去参数个数 p）
gee_pois2 <- function(X, y, id, tol = 1e-10) {
  b <- coef(glm.fit(X, y, family = poisson())); p <- ncol(X); ids <- unique(id); N <- length(y); K <- length(ids)
  for (it in 1:200) {
    mu <- exp(drop(X %*% b)); r <- (y - mu) / sqrt(mu)
    phi <- sum(r^2) / (N - p)
    rr <- sapply(ids, function(i) prod(r[id == i])); alpha <- sum(rr) / ((K - p) * phi)
    H <- matrix(0, p, p); U <- rep(0, p); M <- matrix(0, p, p)
    for (i in ids) { k <- id == i; Xi <- X[k, , drop = FALSE]; mi <- mu[k]
      Ai <- diag(sqrt(mi)); Vi <- Ai %*% matrix(c(1, alpha, alpha, 1), 2) %*% Ai
      Di <- Xi * mi; Wi <- solve(Vi)
      H <- H + t(Di) %*% Wi %*% Di; ui <- t(Di) %*% Wi %*% (y[k] - mi); U <- U + ui; M <- M + ui %*% t(ui) }
    step <- solve(H, U); b <- b + drop(step); if (max(abs(step)) < tol) break
  }
  Hi <- solve(H)
  list(coef = b, phi = phi, alpha = alpha, V.san = Hi %*% M %*% Hi, V.mod1 = Hi, V.modphi = phi * Hi)
}
tab <- function(b, V) data.frame(Estimate = round(b, 4), SE = round(sqrt(diag(V)), 4), z = round(b / sqrt(diag(V)), 2))
Xa <- cbind(Intercept = 1, Time = L2$time, TimexTrt1 = L2$time * (L2$drug == "Drug A"), TimexTrt2 = L2$time * (L2$drug == "Drug B"))
la <- gee_pois2(Xa, L2$y, L2$id)
cat("表 13.8（三明治标准误）：\n"); print(tab(la$coef, la$V.san))
cat("phi =", round(la$phi, 2), "（原书 3.45）；alpha =", round(la$alpha, 3), "（原书 0.797）\n")
cat("H0: 两种抗生素的效应都为 0：W2 =", round(wald(la$coef, la$V.san, rbind(c(0,0,1,0), c(0,0,0,1))), 2), "（原书 6.99）\n")
zAB <- (la$coef[3] - la$coef[4]) / sqrt(la$V.san[3,3] + la$V.san[4,4] - 2 * la$V.san[3,4])
cat("药物 A 与 B 相同：z =", round(zAB, 2), "，p =", round(2 * pnorm(-abs(zAB)), 2), "（原书 p > 0.7）\n")
Xb <- cbind(Intercept = 1, Time = L2$time, TimexTrt = L2$time * (L2$drug != "Drug C"))
lb <- gee_pois2(Xb, L2$y, L2$id)
cat("表 13.9（三明治标准误）：\n"); print(tab(lb$coef, lb$V.san)); cat("phi =", round(lb$phi, 2), "（原书 3.41）\n")
cat("表 13.10（基于模型、phi 固定为 1）：\n"); print(tab(lb$coef, lb$V.mod1))
cat("表 13.11（基于模型、phi 估计）：\n"); print(tab(lb$coef, lb$V.modphi))
cat("两者之比 sqrt(phi) =", round(sqrt(lb$phi), 3), "（原书 1.845）\n")
gp <- geeglm(y ~ time + time:I(drug != "Drug C"), id = id, data = L2, family = poisson, corstr = "exchangeable")
cat("对照：geepack::geeglm 的估计", round(coef(gp), 4), "，phi", round(summary(gp)$dispersion$Estimate, 2),
    "，alpha", round(summary(gp)$corr$Estimate, 3), "（geepack 的矩估计分母不减 p）\n")

cat("\n==== 3. 关节炎临床试验（表 13.12）====\n")
a <- as.data.frame(ala2e::arthritis)
al <- reshape(a, varying = paste0("y", 1:4), v.names = "y", timevar = "occ", times = 1:4, idvar = "id", direction = "long")
al$sm <- sqrt(c(0, 2, 4, 6)[al$occ]); al <- al[!is.na(al$y), ]; al <- al[order(al$id, al$occ), ]
cat("基线", sum(al$occ == 1), "人，第 6 个月", sum(al$occ == 4), "人（原书 303、294）\n")
al$yf <- factor(al$y, levels = 1:5, ordered = TRUE)
write.csv(al[, c("id", "trt", "occ", "y")], "code/ch1213_data/arthritis_long.csv", row.names = FALSE)
po <- polr(yf ~ trt + sm + trt:sm, data = al, Hess = TRUE)
# 工作独立的有序 GEE：每个时点把 Y 化成 K - 1 = 4 个累积指示变量 1{Y <= k}，同一时点内它们的协方差由多项分布确定，
# 不同时点之间当作独立。点估计就是比例优势模型的极大似然估计（polr）；三明治的“面包”用期望信息 sum D' V^{-1} D。
# 原书参数化 logit Pr(Y <= k) = alpha_k + beta' x，所以 beta = -coef(polr)。
est <- c(po$zeta, -coef(po)); Xa <- cbind(al$trt, al$sm, al$trt * al$sm); K <- 4; pa <- ncol(Xa)
Ba <- matrix(0, K + pa, K + pa); Ua <- matrix(0, length(unique(al$id)), K + pa); ida <- match(al$id, unique(al$id))
for (r in seq_len(nrow(al))) {
  Fk <- plogis(est[1:K] + sum(Xa[r, ] * est[K + 1:pa])); fk <- Fk * (1 - Fk)
  D <- cbind(diag(fk), fk %o% Xa[r, ]); Vi <- solve(outer(Fk, Fk, pmin) - Fk %o% Fk)
  Ba <- Ba + t(D) %*% Vi %*% D; Ua[ida[r], ] <- Ua[ida[r], ] + drop(t(D) %*% Vi %*% (as.numeric(al$y[r] <= 1:K) - Fk))
}
se <- sqrt(diag(solve(Ba) %*% crossprod(Ua) %*% solve(Ba)))
cat("表 13.12（工作独立的有序 GEE；三明治标准误）：\n")
print(data.frame(Estimate = round(est, 4), SE = round(se, 4), z = round(est / se, 2)))
se_cl <- sqrt(diag(vcovCL(po, cluster = al$id, type = "HC0")))[c(4:7, 1:3)]
cat("对照：面包改用观测信息（sandwich::vcovCL）时标准误为", round(se_cl, 4), "\n")
cat("第 6 个月相对基线的比值倍数：安慰剂", round(exp(-coef(po)[2] * sqrt(6)), 2), "（原书 1.84）；金诺芬",
    round(exp(-(coef(po)[2] + coef(po)[3]) * sqrt(6)), 2), "（原书 3.27）；第 6 个月两组之比",
    round(exp(-coef(po)[3] * sqrt(6)), 2), "（原书 1.78）\n")
og2 <- ordgee(yf ~ trt + sm + trt:sm, id = al$id, waves = al$occ, data = al, corstr = "independence", rev = TRUE)
cat("对照：geepack::ordgee（independence）给出", round(summary(og2)$mean[, 1], 4), "，与 polr 不同，不采用\n")
cat("\n用时", format(round(Sys.time() - t00, 1)), "\n")
