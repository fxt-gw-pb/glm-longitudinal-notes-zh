# 第 11 章补充：犯规差是本场此前响应的累积和，它会不会让斜率估计有偏？
# 按真实的每场犯规数模拟 340 场比赛：比赛随机截距 u_i ~ N(0, s2)，真斜率 beta，
# 逐次生成 Y_ij，foul.diff 按“此前主队犯规数 − 客队犯规数”累加；再用书中的方法估计斜率。
# 运行：cd 2_Roback/code && taskpolicy -b Rscript ch11_sim.R > ch11_sim.out 2>&1（单核约 2–3 分钟）
suppressPackageStartupMessages(library(lme4))
refdata <- read.csv("../../src/2_Roback/_repo/data/basketball0910.csv")
nper <- as.vector(table(refdata$game))
sim1 <- function(beta, s2, a0 = -0.15) {
  d <- do.call(rbind, lapply(seq_along(nper), function(i) {
    u <- rnorm(1, 0, sqrt(s2)); fd <- 0; y <- integer(nper[i]); f <- integer(nper[i])
    for (j in seq_len(nper[i])) {
      f[j] <- fd; y[j] <- rbinom(1, 1, plogis(a0 + u + beta * fd)); fd <- fd + 2 * y[j] - 1
    }
    data.frame(game = i, y = y, fd = f)
  }))
  d$fd.mean <- ave(d$fd, d$game); d$fd.w <- d$fd - d$fd.mean
  c(glm = unname(coef(glm(y ~ fd, binomial, d))[2]),
    glmer = unname(fixef(suppressMessages(glmer(y ~ fd + (1 | game), d, binomial)))[2]),
    within = unname(coef(glm(y ~ fd.w + fd.mean, binomial, d))[2]),
    between = unname(coef(glm(y ~ fd.w + fd.mean, binomial, d))[3]))
}
set.seed(2026)
R <- 40
res <- list()
for (sc in list(c(0, 0.17), c(0, 0), c(-0.13, 0.17), c(-0.285, 0.17))) {
  m <- t(replicate(R, sim1(sc[1], sc[2])))
  res[[length(res) + 1]] <- data.frame(beta = sc[1], s2 = sc[2], m)
  cat(sprintf("真斜率 %.3f，比赛方差 %.2f：", sc[1], sc[2]))
  cat(paste(sprintf("%s 均值 %.3f（SD %.3f）", colnames(m), colMeans(m), apply(m, 2, sd)), collapse = "；"), "\n")
}
dir.create("ch11_data", showWarnings = FALSE)
write.csv(do.call(rbind, res), "ch11_data/sim.csv", row.names = FALSE)
