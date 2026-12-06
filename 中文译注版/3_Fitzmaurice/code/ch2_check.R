# Fitzmaurice, Laird & Ware (2011) 第 2 章：复算表 2.2、2.3 与 2.5 节的方差计算（数据：R 包 ala2e）
suppressMessages(library(ala2e))
data(tlc, package = "ala2e")
Y <- c("y0", "y1", "y4", "y6")
for (g in levels(tlc$trt)) {
  d <- as.matrix(tlc[tlc$trt == g, Y])
  cat("====", g, " n =", nrow(d), "\n均值：\n"); print(round(colMeans(d), 2))
  cat("协方差矩阵（表 2.2 为安慰剂组）：\n"); print(round(cov(d), 1))
  cat("相关矩阵（表 2.3 为安慰剂组）：\n"); print(round(cor(d), 2))
}
## 2.5 节末：基线到第 1 周的平均变化 δ 的方差（原书数字 25.2、58.9、15.5，N = 50）
for (g in levels(tlc$trt)) {
  d <- as.matrix(tlc[tlc$trt == g, Y]); S <- cov(d); N <- nrow(d)
  delta <- mean(d[, "y1"] - d[, "y0"])
  cat(g, ": δ̂ =", round(delta, 2),
      " Var(δ̂) =", round((S[1, 1] + S[2, 2] - 2 * S[1, 2]) / N, 3),
      " 忽略相关 =", round((S[1, 1] + S[2, 2]) / N, 3),
      " (σ11, σ22, σ12 =", round(c(S[1, 1], S[2, 2], S[1, 2]), 1), ")\n")
}
cat("原书算式：", round((25.2 + 58.9 - 2 * 15.5) / 50, 3), round((25.2 + 58.9) / 50, 3), "\n")
## lead（习题用的 succimer 组 50 名儿童）与 tlc 的 succimer 组是否同一批数据
data(lead, package = "ala2e")
s <- as.matrix(tlc[tlc$trt == "Succimer", Y]); l <- as.matrix(lead[, -1])
cat("lead 与 tlc succimer 组一致：", isTRUE(all.equal(unname(s), unname(l))), "\n")
