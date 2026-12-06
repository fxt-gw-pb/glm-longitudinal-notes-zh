# 第 2 章复算：性别是否“家族遗传”的几个似然模型（假想数据与 NLSY 数据）
# 数据：书中表 2.1（30 个假想家庭）与表 2.4（NLSY 一至三孩家庭的性别构成及家庭数）

# ---- 把“家庭构成 + 家庭数”展开成逐个孩子的记录 ----
expand_kids <- function(comp, nfam) {
  out <- list()
  for (k in seq_along(comp)) {
    s <- strsplit(comp[k], "")[[1]]
    nb <- cumsum(c(0, s == "B"))[seq_along(s)]   # 该孩子出生前的男孩数
    ng <- cumsum(c(0, s == "G"))[seq_along(s)]   # 该孩子出生前的女孩数
    out[[k]] <- data.frame(
      comp = comp[k], w = nfam[k], sex = s,
      state = ifelse(nb == ng, "N", ifelse(nb > ng, "Bbias", "Gbias")),
      first_boy  = s == "B" & nb == 0,           # 家中第一个男孩
      first_girl = s == "G" & ng == 0,           # 家中第一个女孩
      last = seq_along(s) == length(s))          # 之后停止生育
  }
  do.call(rbind, out)
}
binll <- function(x, n) { p <- x / n; x * log(p) + (n - x) * log(1 - p) }  # 二项对数似然在 MLE 处的值

# ---- 2.4–2.5 假想数据（表 2.1） ----
h <- expand_kids(c("B","G","BB","BG","GB","GGB","GBB"), c(6,7,5,4,5,1,2))
cat("假想数据：孩子数", sum(h$w), " 男孩数", sum(h$w[h$sex == "B"]), "\n")
# 书中打印的格点搜索代码（原样）
Lik.f <- function(nBoys,nGirls,nGrid){
    pb <- seq(0, 1, length = nGrid)
    lik <- pb^{nBoys} * (1 - pb)^{nGirls}
    max(lik)
    pb[lik==max(lik)]
  }
print(Lik.f(nBoys = 30, nGirls = 20, nGrid = 50))
print(Lik.f(nBoys = 30, nGirls = 20, nGrid = 1000))
oLik.f <- function(pb){ return(30*log(pb) + 20*log(1-pb)) }
print(optimize(oLik.f, interval=c(0,1), maximum=TRUE))
cat("Sex Conditional（假想）：\n")
print(with(h, tapply(w * (sex == "B"), state, sum)))   # 各状态下的男孩数
print(with(h, tapply(w, state, sum)))                  # 各状态下的孩子数

# ---- 2.6 NLSY 数据（表 2.4） ----
comp <- c("B","G","BB","BG","GB","GG","BBB","BBG","BGG","BGB","GBB","GGB","GBG","GGG")
nfam <- c(930,951,582,666,666,530,186,177,173,148,151,125,182,159)
d <- expand_kids(comp, nfam)
nB <- sum(d$w[d$sex == "B"]); nC <- sum(d$w)
cat("\nNLSY：家庭", sum(nfam), " 孩子", nC, " 男孩", nB, " 男孩比例", round(nB / nC, 4), "\n")

ll_unc <- binll(nB, nC)
cat("Sex Unconditional：p_B =", round(nB / nC, 4), " 最大对数似然 =", round(ll_unc, 3), "\n")
cat("  用四舍五入后的 0.5075 代入：", round(5416*log(.5075) + 5256*log(1-.5075), 3), "\n")

b <- with(d, tapply(w * (sex == "B"), state, sum)); n <- with(d, tapply(w, state, sum))
print(rbind(boys = b, girls = n - b, children = n, p_hat = round(b / n, 4)))
ll_cond <- sum(binll(b, n))
cat("Sex Conditional：最大对数似然 =", round(ll_cond, 3), "\n")
cat("  用四舍五入后的 MLE 代入：", round(3161*log(.5033)+3119*log(1-.5033)+1131*log(.4928)+1164*log(1-.4928)+
                                    1124*log(.5360)+973*log(1-.5360), 3), "\n")
lrt <- 2 * (ll_cond - ll_unc)
cat("LRT =", round(lrt, 3), " df = 2  p =", signif(pchisq(lrt, 2, lower.tail = FALSE), 3), "\n")

# ---- 2.7 停止规则模型（表 2.11、表 2.12） ----
stop_tab <- function(flag) {
  tot <- c(sum(d$w[flag]), sum(d$w[!flag]))
  st  <- c(sum(d$w[flag & d$last]), sum(d$w[!flag & d$last]))
  data.frame(total = tot, prop_all = round(100 * tot / nC, 1), n_stop = st,
             prop_stop = round(100 * st / tot, 1), row.names = c("first", "not first"))
}
cat("\n表 2.11（男孩）：\n"); print(sb <- stop_tab(d$first_boy))
cat("表 2.11（女孩）：\n"); print(sg <- stop_tab(d$first_girl))
ll_wait <- function(s) ll_unc + binll(s$n_stop[1], s$total[1]) + binll(s$n_stop[2], s$total[2])
for (nm in c("boy", "girl")) {
  s <- if (nm == "boy") sb else sg; ll <- ll_wait(s)
  cat(sprintf("Waiting for a %s：maxLL = %.2f；p=3：AIC = %.2f，BIC(n=孩子数 %d) = %.2f，BIC(n=家庭数 %d) = %.2f；按 p=1 算：AIC = %.2f，BIC = %.2f\n",
              nm, ll, -2*ll + 6, nC, -2*ll + 3*log(nC), sum(nfam), -2*ll + 3*log(sum(nfam)),
              -2*ll + 2, -2*ll + log(nC)))
}

# ---- 表 2.4–2.6：按家庭规模汇总 ----
d$size <- nchar(d$comp)
for (k in 1:3) {
  s <- d[d$size == k, ]; nb <- sum(s$w[s$sex == "B"]); ng <- sum(s$w[s$sex == "G"])
  fams <- sum(nfam[nchar(comp) == k])
  same <- sum(nfam[nchar(comp) == k & (comp == strrep("B", k) | comp == strrep("G", k))])
  oneboylast <- sum(nfam[nchar(comp) == k & comp == paste0(strrep("G", k - 1), "B")])
  cat(sprintf("%d 孩家庭：家庭 %d，男:女 = %.1f:100，p_B = %.4f；全同性别 %d（%.1f%%）；唯一男孩在最后 %d（%.1f%%）\n",
              k, fams, 100 * nb / ng, nb / (nb + ng), same, 100 * same / fams, oneboylast, 100 * oneboylast / fams))
}
# ---- 表 2.9 底部：两个模型的对数似然、AIC、BIC ----
for (m in list(list("Sex Unconditional", ll_unc, 1), list("Sex Conditional", ll_cond, 3))) {
  cat(sprintf("%s：maxLL = %.3f，AIC = %.2f，BIC(n=孩子数) = %.2f，BIC(n=家庭数) = %.2f\n", m[[1]], m[[2]],
              -2 * m[[2]] + 2 * m[[3]], -2 * m[[2]] + m[[3]] * log(nC), -2 * m[[2]] + m[[3]] * log(sum(nfam))))
}
