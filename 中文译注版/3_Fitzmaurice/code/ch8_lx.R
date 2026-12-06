# 表 8.2 模型的纵向效应与横断面效应及 95% CI，供补充图 ch8-long-cross 使用
suppressMessages(library(nlme))
f <- readRDS("code/ch8_data/fev1_fits.rds")
m <- if (is.list(f) && !inherits(f, "lme")) f[[1]] else f
b <- fixef(m); V <- vcov(m)
est <- function(w) { e <- sum(w * b); s <- sqrt(drop(t(w) %*% V %*% w)); c(e, s) }
w0 <- setNames(rep(0, length(b)), names(b))
rows <- list(
  c("年龄", "纵向", est(replace(w0, "age", 1))),
  c("年龄", "横断面", est(replace(w0, c("age", "baseage"), 1))),
  c("log(身高)", "纵向", est(replace(w0, "loght", 1))),
  c("log(身高)", "横断面", est(replace(w0, c("loght", "logbht"), 1))))
out <- do.call(rbind, lapply(rows, function(r) data.frame(var = r[1], type = r[2], est = as.numeric(r[3]), se = as.numeric(r[4]))))
print(names(f)); print(out, digits = 4)
write.csv(out, "code/ch8_data/fev1_longcross.csv", row.names = FALSE)
