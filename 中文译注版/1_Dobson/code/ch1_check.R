# 第 1 章复算：1.6.4 节热带气旋例子（表 1.2、表 1.3、图 1.2）
# 数据：R 包 dobson 的 cyclones（Dobson & Barnett 第 4 版）
library(dobson)
y <- cyclones$number
stopifnot(length(y) == 13, sum(y) == 72)

cat("theta_hat = ybar =", sum(y), "/", length(y), "=", round(mean(y), 3), "\n")   # 书：5.538

lstar <- function(theta) sum(y * log(theta) - theta)   # l* = sum(y_i log θ - θ)

# 表 1.3：书中列出的 θ(k) 及 l*
book <- data.frame(
  k = 1:10,
  theta = c(5, 6, 5.5, 5.75, 5.625, 5.5625, 5.5313, 5.5469, 5.5391, 5.5352),
  lstar_book = c(50.878, 51.007, 51.242, 51.192, 51.235, 51.243,
                 51.24354, 51.24352, 51.24360, 51.24359)
)
book$lstar_R <- sapply(book$theta, lstar)
book$diff <- round(book$lstar_R - book$lstar_book, 5)
print(book, digits = 7)

# 二分法本身：每一步取当前最好的两个点的中点
th <- c(5, 6)
for (k in 3:10) {
  best2 <- th[order(-sapply(th, lstar))][1:2]
  th <- c(th, mean(best2))
}
cat("bisection sequence:", format(th, digits = 6), "\n")

# 图 1.2：l* 在 θ = 3, ..., 8 上的范围（书中纵轴 35–55）
cat("l* at theta = 3, 5.538, 8:", round(sapply(c(3, mean(y), 8), lstar), 3), "\n")
