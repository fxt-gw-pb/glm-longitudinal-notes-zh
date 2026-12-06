# 第 3 章复算：书中各分布例题印出的 R 代码（原样运行）与正文给出的数值
cat("binom :", dbinom(2, size = 10, prob = .25), "\n")
cat("geom  :", dgeom(2, prob = 1/6), "\n")
cat("nbinom:", sum(dnbinom(0:2, size = 10, prob = .9)), "\n")
cat("hyper :", dhyper(4, m = 4, n = 48, k = 10), "\n")
cat("pois  :", sum(dpois(0:3, lambda = 5)), "\n")
cat("exp   :", pexp(10, rate = 1/6), "\n")
cat("gamma :", pgamma(3, shape = 5, rate = 2), "\n")
cat("norm  :", pnorm(15.5, mean = 15, sd = 0.5, lower.tail = FALSE), "\n")
cat("beta  :", pbeta(0.8, shape1 = 4/3, shape2 = 2, lower.tail = FALSE), "\n")

# 例 8 的积分：原书写 2^4，按式 (3.9) 应为 2^5；0.715 对应 2^5
integrate(function(y) 2^5 / gamma(5) * y^4 * exp(-2 * y), 0, 3)$value   # 0.7149
integrate(function(y) 2^4 / gamma(5) * y^4 * exp(-2 * y), 0, 3)$value   # 0.3575
pgamma(3, shape = 5, rate = 2)                                         # 0.7149
