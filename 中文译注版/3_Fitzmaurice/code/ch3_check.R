# Fitzmaurice, Laird & Ware (2011) 第 3 章：复算 3.2 节示例与 3.3 节各图背后的数字（数据：R 包 ala2e）
suppressMessages(library(ala2e))
data(tlc, package = "ala2e"); data(fev1, package = "ala2e")
Y <- c("y0", "y1", "y4", "y6"); tt <- c(0, 1, 4, 6)

## 3.2 节示例：原书 ID = 79（安慰剂）与 ID = 8（succimer），对应 ala2e 中的 id 1、2（表 1.1 的前两行）
for (k in 1:2) {
  r <- tlc[tlc$id == k, ]
  X <- cbind(1, tt, tt * (r$trt == "Succimer"))
  cat("ala2e id", k, "(", as.character(r$trt), ") Y_i =", unlist(r[Y]), "\n"); print(unname(X))
}

## 图 3.5：两组各时点的平均血铅水平
cat("\n图 3.5 各组均值：\n")
print(round(t(sapply(split(tlc[Y], tlc$trt), colMeans)), 1))

## 图 3.2–3.4：succimer 组 50 名儿童
s <- tlc[tlc$trt == "Succimer", ]
cat("\nsuccimer 组 n =", nrow(s), "\n各时点血铅 > 10 的人数（图 3.3）：\n")
print(colSums(s[Y] > 10))
cat("各时点最小值、最大值：\n"); print(sapply(s[Y], range))
o <- s[which.max(s$y6), ]
cat("第 6 周最大值（图 3.4 的可疑离群值）：", unlist(o[Y]), " ala2e id =", o$id, "\n")

## 图 3.6–3.8：Topeka 女孩肺功能数据
cat("\nfev1：观测数", nrow(fev1), "；女孩人数", length(unique(fev1$id)), "\n")
ni <- table(fev1$id)
cat("每名女孩的观测次数：最少", min(ni), "最多", max(ni), "\n")
print(table(ni))
cat("年龄范围：", round(range(fev1$age), 2), "；不同年龄取值个数：", length(unique(round(fev1$age, 2))), "\n")
cat("入组年龄（baseage）分布：\n"); print(round(quantile(tapply(fev1$baseage, fev1$id, `[`, 1)), 2))
## 原书纵轴为 log(FEV1/height)；ala2e 给出 logfev1（log FEV1）与 ht（身高，米）
lr <- fev1$logfev1 - log(fev1$ht)
cat("log(FEV1/height) 范围：", round(range(lr), 3), "\n")
lw <- lowess(fev1$age, lr)
cat("lowess（默认 f = 2/3）在 7、10、14、18 岁的值：",
    round(approx(lw$x, lw$y, xout = c(7, 10, 14, 18))$y, 3), "\n")

## 导出补充图要用的汇总数据
dir.create("ch3_data", showWarnings = FALSE)
write.csv(tlc, "ch3_data/tlc.csv", row.names = FALSE)
write.csv(transform(fev1, lr = lr), "ch3_data/fev1.csv", row.names = FALSE)
