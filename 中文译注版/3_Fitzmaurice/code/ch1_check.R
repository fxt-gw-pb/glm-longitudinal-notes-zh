# Fitzmaurice, Laird & Ware (2011) 第 1 章：复算表 1.1–1.5（数据：R 包 ala2e）
suppressMessages(library(ala2e))

## 表 1.1、1.2：TLC 试验血铅（tlc：100 名儿童，y0/y1/y4/y6 = 基线、第 1/4/6 周）
data(tlc, package = "ala2e")
cat("== 表 1.1（10 名儿童）\n")
print(tlc[match(c(79, 8, 44, 11, 69, 29, 46, 13, 74, 53), tlc$id), ])
cat("== 表 1.2 各组均值与标准差\n")
for (g in levels(tlc$trt)) {
  d <- tlc[tlc$trt == g, c("y0", "y1", "y4", "y6")]
  cat(g, " n =", nrow(d), "\n")
  print(round(rbind(mean = colMeans(d), sd = apply(d, 2, sd)), 2))
}

## 表 1.3：Muscatine 研究，入组时 7–9 岁（baseage == 8）的肥胖状态模式
data(muscatine, package = "ala2e")
m <- muscatine[muscatine$baseage == 8, ]
cat("== 表 1.3 baseage==8 的儿童数：", length(unique(m$id)), "\n")
w <- reshape(m[, c("id", "gender", "occasion", "y")], idvar = c("id", "gender"),
             timevar = "occasion", direction = "wide")
pat <- apply(w[, c("y.1", "y.2", "y.3")], 1, function(v) paste(ifelse(is.na(v), "*", v), collapse = ""))
tab <- table(gender = w$gender, pattern = pat)
print(t(tab))
cat("各性别总人数：\n"); print(table(w$gender))

## 表 1.4：抗癫痫药试验，每周发作率（基线 8 周、之后每 2 周）
data(epilepsy, package = "ala2e")
e <- epilepsy
r <- cbind(base = e$y0 / 8, w2 = e$y1 / 2, w4 = e$y2 / 2, w6 = e$y3 / 2, w8 = e$y4 / 2)
for (g in 1:0) {
  d <- r[e$trt == g, ]
  cat(ifelse(g == 1, "Progabide", "Placebo"), " n =", nrow(d), "\n")
  print(round(rbind(mean = colMeans(d), sd = apply(d, 2, sd)), 2))
}

## 表 1.5：Connecticut 儿童调查（ccs 只含健康、单亲、父母/教师报告的外化问题）
data(ccs, package = "ala2e")
f <- function(x) { t <- table(x); print(cbind(count = t, pct = round(100 * prop.table(t)))) }
cat("== 父母报告外化问题\n"); f(ccs$pextern)
cat("== 教师报告外化问题（非缺失 N =", sum(!is.na(ccs$textern)), "）\n"); f(ccs$textern)
cat("== 单亲\n"); f(ccs$single)
cat("== 健康\n"); f(ccs$health)

## 表 1.1 的 10 名儿童与数据集的对应（数据集重新编号为 1–100）
book11 <- rbind(c(30.8, 26.9, 25.8, 23.8), c(26.5, 14.8, 19.5, 21.0), c(25.8, 23.0, 19.1, 23.2),
                c(24.7, 24.5, 22.0, 22.5), c(20.4, 2.8, 3.2, 9.4), c(20.4, 5.4, 4.5, 11.9),
                c(28.6, 20.8, 19.2, 18.4), c(33.7, 31.6, 28.5, 25.1), c(19.7, 14.9, 15.3, 14.7),
                c(31.1, 31.2, 29.2, 30.1))
grp11 <- c("P", "S", "S", "P", "S", "S", "P", "P", "P", "P")
hit <- apply(book11, 1, function(r) which(apply(as.matrix(tlc[, 3:6]), 1, function(x) all(abs(x - r) < 0.05))))
cat("表 1.1 各行在 tlc 中的 id：", tlc$id[hit], "\n组别一致：",
    all(substr(as.character(tlc$trt[hit]), 1, 1) == grp11), "\n")
