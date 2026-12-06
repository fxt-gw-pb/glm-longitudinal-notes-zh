# 第 5 章复算：TLC 试验的响应剖面分析（表 5.3–5.9，5.5 节的单自由度检验）
# 数据：R 包 ala2e 的 tlc。模型：周次作分类变量，非结构化协方差，REML（对应原书 SAS PROC MIXED）
# S01 试跑时写了表 5.3、5.5 部分；S16 扩充。
library(ala2e); library(nlme)
data(tlc)
long <- reshape(tlc, direction = "long", varying = c("y0", "y1", "y4", "y6"),
                v.names = "y", timevar = "week", times = c(0, 1, 4, 6), idvar = "id")
long <- long[order(long$id, long$week), ]
long$week <- factor(long$week)
long$group <- factor(ifelse(long$trt == "Succimer", "S", "P"), levels = c("P", "S"))
long$occ <- as.integer(long$week)
un <- function(f, d) gls(f, data = d, correlation = corSymm(form = ~ occ | id),
                         weights = varIdent(form = ~ 1 | week), method = "REML")
wald <- function(fit, L) {            # 多元 Wald 统计量 (Lb)'(LVL')^{-1}(Lb)
  b <- coef(fit); V <- vcov(fit); Lb <- L %*% b
  c(W = drop(t(Lb) %*% solve(L %*% V %*% t(L)) %*% Lb), df = nrow(L))
}

cat("== 表 5.6：各组均值（标准差，除数 N-1），保留 4 位\n")
for (g in c("Succimer", "Placebo")) {
  d <- tlc[tlc$trt == g, c("y0", "y1", "y4", "y6")]
  cat(g, ": mean", sprintf("%.4f", colMeans(d)), "| sd", sprintf("%.4f", apply(d, 2, sd)), "\n")
}

# ---- 表 5.5：参照 = 安慰剂、第 0 周 ----
fit <- un(y ~ group * week, long)
est <- summary(fit)$tTable[, c("Value", "Std.Error", "t-value")]
book <- c(26.272, 0.268, -1.612, -2.202, -2.626, -11.406, -8.824, -3.152)
book_se <- c(0.710, 1.005, 0.792, 0.815, 0.889, 1.120, 1.153, 1.257)
cat("\n== 表 5.5\n")
print(data.frame(R_est = round(est[, 1], 3), book_est = book, R_se = round(est[, 2], 3), book_se = book_se, R_Z = round(est[, 3], 2)))
cat("\n== 表 5.3：估计的协方差矩阵\n"); print(round(getVarCov(fit), 1))
cat("相关矩阵\n"); print(round(cov2cor(getVarCov(fit)), 2))
cat("-2 REML 对数似然", round(-2 * fit$logLik, 1), "\n")

# ---- 表 5.4：SAS 第 3 型 Wald 检验（在 8 个格子均值上构造对比，与参数化无关）----
cm <- un(y ~ 0 + group:week, long)          # 系数顺序：P0 S0 P1 S1 P4 S4 P6 S6
nm <- names(coef(cm)); cat("\n格子均值顺序：", nm, "\n")
idx <- function(g, w) which(nm == paste0("group", g, ":week", w))
row <- function(pairs) { r <- numeric(8); for (p in pairs) r[idx(p[[1]], p[[2]])] <- r[idx(p[[1]], p[[2]])] + p[[3]]; r }
W <- c(0, 1, 4, 6)
L_group <- rbind(Reduce(`+`, lapply(W, function(w) row(list(list("S", w, 1/4), list("P", w, -1/4))))))
L_week <- do.call(rbind, lapply(W[-1], function(w) row(list(list("S", w, 1/2), list("P", w, 1/2), list("S", 0, -1/2), list("P", 0, -1/2)))))
L_int <- do.call(rbind, lapply(W[-1], function(w) row(list(list("S", w, 1), list("P", w, -1), list("S", 0, -1), list("P", 0, 1)))))
cat("== 表 5.4（原书 25.43、184.48、107.79）\n")
print(round(rbind(Group = wald(cm, L_group), Week = wald(cm, L_week), GroupxWeek = wald(cm, L_int)), 2))
# 似然比检验 G^2（原书 74.2）：固定效应不同的嵌套模型必须用 ML 拟合比较
unm <- function(f, m) gls(f, data = long, correlation = corSymm(form = ~ occ | id),
                          weights = varIdent(form = ~ 1 | week), method = m)
lr <- function(m) round(2 * (unm(y ~ group * week, m)$logLik - unm(y ~ group + week, m)$logLik), 2)
cat("交互作用的似然比检验 G^2 =", lr("ML"), "（ML）；若错用 REML 对数似然相减得", lr("REML"), "\n")

# ---- 5.5 节：单自由度检验 ----
L1 <- row(list(list("S", 0, -1), list("S", 1, 1/3), list("S", 4, 1/3), list("S", 6, 1/3),
               list("P", 0, 1), list("P", 1, -1/3), list("P", 4, -1/3), list("P", 6, -1/3)))
L2 <- row(list(list("S", 0, -5.5), list("S", 1, 2), list("S", 4, 2.5), list("S", 6, 1),
               list("P", 0, 5.5), list("P", 1, -2), list("P", 4, -2.5), list("P", 6, -1)))
one <- function(L) { e <- sum(L * coef(cm)); se <- sqrt(drop(t(L) %*% vcov(cm) %*% L)); c(est = e, se = se, Z = e / se, W2 = (e / se)^2) }
cat("\n== 5.5 节：均值减基线（原书 L'b = 7.73，Z = 8.21，W2 = 67.4；符号取安慰剂减 succimer）\n"); print(round(-one(L1) * c(1, -1, 1, -1), 3))
cat("== 5.5 节：AUC 减基线（原书 47.8，Z = 8.97，W2 = 80.5）\n"); print(round(-one(L2) * c(1, -1, 1, -1), 3))
pm <- function(g, w) coef(cm)[idx(g, w)]
for (g in c("S", "P")) cat(g, ": 均值减基线", round(mean(c(pm(g, 1), pm(g, 4), pm(g, 6))) - pm(g, 0), 2),
                           " AUC 减基线", round(-5.5 * pm(g, 0) + 2 * pm(g, 1) + 2.5 * pm(g, 4) + pm(g, 6), 2), "\n")
s5 <- unlist(tlc[5, c("y0", "y1", "y4", "y6")])
cat("图 5.3 的儿童（数据集第 5 行）：", s5, " 均值减基线", round(mean(s5[2:4]) - s5[1], 2),
    " AUC 减基线", round(sum(c(-5.5, 2, 2.5, 1) * s5), 2), "\n")

# ---- 表 5.7：假定基线时两组均值相等（去掉组别主效应）----
long$S1 <- as.numeric(long$group == "S" & long$week == "1")
long$S4 <- as.numeric(long$group == "S" & long$week == "4")
long$S6 <- as.numeric(long$group == "S" & long$week == "6")
f57 <- un(y ~ week + S1 + S4 + S6, long)
cat("\n== 表 5.7（原书 26.406 0.500；-1.645 0.782；-2.231 0.807；-2.642 0.887；-11.341 1.093；-8.765 1.131；-3.120 1.251）\n")
print(round(summary(f57)$tTable[, 1:3], 3))
cat("交互作用 3 自由度 Wald（原书 111.96）：", round(wald(f57, cbind(matrix(0, 3, 4), diag(3)))[1], 2), "\n")

# ---- 表 5.8：变化量（第 1、4、6 周减基线）----
ch <- long[long$week != "0", ]
ch$base <- rep(tlc$y0[order(tlc$id)], each = 3)
ch$d <- ch$y - ch$base
ch$week <- droplevels(ch$week); ch$occ <- as.integer(ch$week)
f58 <- un(d ~ group * week, ch)
cat("\n== 表 5.8（原书 -1.612 0.792；-11.406 1.120；-0.590 0.643；-1.014 0.934；2.582 0.909；8.254 1.321）\n")
print(round(summary(f58)$tTable[, 1:3], 3))

# ---- 表 5.9：变化量 + 中心化基线（26.406）作协变量 ----
ch$cb <- ch$base - mean(tlc$y0)
cat("基线总均值", round(mean(tlc$y0), 3), "\n")
f59 <- un(d ~ cb + group * week, ch)
cat("== 表 5.9（原书 -1.638 0.777；-0.196 0.094；-11.354 1.099；-0.590 0.643；-1.014 0.934；2.582 0.909；8.254 1.321）\n")
print(round(summary(f59)$tTable[, 1:3], 3))
f59y <- un(y ~ cb + group * week, ch)
cat("同一模型以第 1、4、6 周血铅本身为响应（与上式只差基线系数加 1）：\n"); print(round(summary(f59y)$tTable[, 1:3], 3))
jt <- function(fit) { nm <- names(coef(fit)); L <- t(sapply(c("groupS", "groupS:week4", "groupS:week6"), function(k) as.numeric(nm == k))); round(wald(fit, L), 2) }
cat("组别主效应与组别×周的 3 自由度联合 Wald 检验：表 5.8", jt(f58)[1], "（原书 107.79）；表 5.9", jt(f59)[1], "（原书 111.13）\n")

# ---- 补充图数据：四种分析给出的第 1、4、6 周组间差（succimer 减安慰剂）及标准误 ----
lc <- function(fit, w) { e <- sum(w * coef(fit)); c(est = e, se = sqrt(drop(t(w) %*% vcov(fit) %*% w))) }
v <- function(fit, terms) { w <- setNames(numeric(length(coef(fit))), names(coef(fit))); w[terms] <- 1; w }
out <- rbind(
  cbind(analysis = "响应剖面（表 5.5）", week = c(1, 4, 6), rbind(lc(fit, v(fit, c("groupS:week1"))), lc(fit, v(fit, c("groupS:week4"))), lc(fit, v(fit, c("groupS:week6"))))),
  cbind(analysis = "基线均值相等（表 5.7）", week = c(1, 4, 6), rbind(lc(f57, v(f57, "S1")), lc(f57, v(f57, "S4")), lc(f57, v(f57, "S6")))),
  cbind(analysis = "变化量（表 5.8）", week = c(1, 4, 6), rbind(lc(f58, v(f58, "groupS")), lc(f58, v(f58, c("groupS", "groupS:week4"))), lc(f58, v(f58, c("groupS", "groupS:week6"))))),
  cbind(analysis = "协方差分析（表 5.9）", week = c(1, 4, 6), rbind(lc(f59, v(f59, "groupS")), lc(f59, v(f59, c("groupS", "groupS:week4"))), lc(f59, v(f59, c("groupS", "groupS:week6"))))))
write.csv(out, "ch45_data/group_effects.csv", row.names = FALSE)
cat("\n== 四种分析的组间差（succimer 减安慰剂）\n"); print(out)
write.csv(data.frame(cell = names(coef(cm)), mean = round(coef(cm), 3)), "ch45_data/cell_means.csv", row.names = FALSE)
