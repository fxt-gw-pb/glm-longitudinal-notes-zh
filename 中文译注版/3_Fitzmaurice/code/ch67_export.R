# 第 6–7 章补充图的数据导出（输出到 code/ch67_data/）。在 3_Fitzmaurice/code 下运行。
library(ala2e); library(nlme)
dir.create("ch67_data", showWarnings = FALSE)
un <- function(f, d, method = "REML")
  gls(f, data = d, correlation = corSymm(form = ~ occ | id),
      weights = varIdent(form = ~ 1 | focc), method = method,
      control = glsControl(maxIter = 200, msMaxIter = 200))

## ---- TLC：三种均值模型的拟合曲线（REML，非结构化协方差）----
data(tlc)
long <- reshape(tlc, direction = "long", varying = c("y0", "y1", "y4", "y6"),
                v.names = "y", timevar = "week", times = c(0, 1, 4, 6), idvar = "id")
long <- long[order(long$id, long$week), ]
long$occ <- match(long$week, c(0, 1, 4, 6)); long$focc <- factor(long$occ)
long$grp <- as.integer(long$trt == "Succimer"); long$wk1 <- pmax(long$week - 1, 0); long$week2 <- long$week^2
fits <- list(linear = un(y ~ week + grp:week, long),
             quadratic = un(y ~ week + week2 + grp:week + grp:week2, long),
             spline = un(y ~ week + wk1 + grp:week + grp:wk1, long))
grid <- expand.grid(week = seq(0, 6, by = 0.05), grp = 0:1)
grid$wk1 <- pmax(grid$week - 1, 0); grid$week2 <- grid$week^2
for (m in names(fits)) grid[[m]] <- predict(fits[[m]], newdata = grid)
write.csv(grid, "ch67_data/tlc_fits.csv", row.names = FALSE)
obs <- aggregate(y ~ grp + week, long, mean); write.csv(obs, "ch67_data/tlc_obs.csv", row.names = FALSE)
# 各模型（ML）的 -2 对数似然，供图注
ml <- sapply(list(linear = y ~ week + grp:week, quadratic = y ~ week + week2 + grp:week + grp:week2,
                  spline = y ~ week + wk1 + grp:week + grp:wk1),
             function(f) -2 * as.numeric(logLik(un(f, long, "ML"))))
write.csv(data.frame(model = names(ml), m2ML = ml), "ch67_data/tlc_m2ml.csv", row.names = FALSE)
# 方差：线性趋势模型 vs 响应剖面模型（第 5 章）；另存线性模型下各组各周的平均残差
long$wf <- factor(long$week)
prof <- un(y ~ factor(grp) * wf, long)
write.csv(data.frame(week = c(0, 1, 4, 6), linear = diag(getVarCov(fits$linear)),
                     spline = diag(getVarCov(fits$spline)), profile = diag(getVarCov(prof))),
          "ch67_data/tlc_var.csv", row.names = FALSE)
long$res_lin <- long$y - fitted(fits$linear)
write.csv(aggregate(res_lin ~ grp + week, long, mean), "ch67_data/tlc_meanres.csv", row.names = FALSE)

## ---- FEV1：观测均值、各时点人数、线性与二次趋势拟合 ----
data(smoking)
s <- smoking; s$occ <- match(s$time, c(0, 3, 6, 9, 12, 15, 19)); s$focc <- factor(s$occ)
s$time2 <- s$time^2
lin <- un(fev1 ~ smoker * time, s); quad <- un(fev1 ~ smoker * (time + time2), s)
g <- expand.grid(time = seq(0, 19, by = 0.1), smoker = 0:1); g$time2 <- g$time^2
g$linear <- predict(lin, newdata = g); g$quadratic <- predict(quad, newdata = g)
write.csv(g, "ch67_data/fev1_fits.csv", row.names = FALSE)
o <- aggregate(fev1 ~ smoker + time, s, function(v) c(mean = mean(v), n = length(v)))
o <- data.frame(smoker = o$smoker, time = o$time, mean = o$fev1[, "mean"], n = o$fev1[, "n"])
write.csv(o, "ch67_data/fev1_obs.csv", row.names = FALSE)
write.csv(data.frame(nobs = as.integer(table(s$id))), "ch67_data/fev1_nobs.csv", row.names = FALSE)

## ---- 运动疗法：长格式数据（第 0、4、6、8、12 天）----
data(exercise)
days <- c(0, 4, 6, 8, 12)
ex <- reshape(exercise[, c("id", "group", paste0("y", days))], direction = "long",
              varying = paste0("y", days), v.names = "y", timevar = "day", times = days, idvar = "id")
write.csv(ex[order(ex$id, ex$day), ], "ch67_data/exercise_long.csv", row.names = FALSE)

## ---- 边界上的似然比检验：H0 下（无相关）模拟 REML LRT 的分布 ----
# 设计照运动疗法试验：37 人、5 个时点、饱和均值（这里取一组）；H0：sigma_b^2 = 0（复合对称的 rho = 0）。
# 备择模型：随机截距（等价于 rho >= 0 的复合对称），用 lme 拟合，方差成分自然受限于 >= 0。
set.seed(2026)
B <- 1000; N <- 37; nt <- 5
G2 <- numeric(B)
for (b in 1:B) {
  d <- data.frame(id = rep(1:N, each = nt), t = factor(rep(1:nt, N)), y = rnorm(N * nt, 0, sqrt(11.87)))
  f0 <- gls(y ~ t, d, method = "REML")
  f1 <- lme(y ~ t, random = ~ 1 | id, data = d, method = "REML")
  G2[b] <- max(0, 2 * (as.numeric(logLik(f1)) - as.numeric(logLik(f0))))
}
write.csv(data.frame(G2 = G2), "ch67_data/boundary_sim.csv", row.names = FALSE)
cat("边界模拟：G2 < 1e-6 的比例", mean(G2 < 1e-6), "；超过 3.84 的比例", mean(G2 > 3.84),
    "；超过 2.71 的比例", mean(G2 > 2.71), "\n")

## ---- FEV1 原始长格式（供补充图算各时点标准误）----
write.csv(smoking, "ch67_data/fev1_long.csv", row.names = FALSE)
