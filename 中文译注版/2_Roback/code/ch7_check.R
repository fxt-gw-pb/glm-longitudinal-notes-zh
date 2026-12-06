# Roback 第 7 章复算：母鼠与仔鼠模拟（情景 1、2）和树木生长数据
# 运行：cd src/2_Roback/_repo && Rscript ../../../2_Roback/code/ch7_check.R
suppressPackageStartupMessages({library(tidyverse); library(lme4); library(MASS)})
ci <- function(fit) {
  b <- coef(fit); ci <- suppressMessages(confint(fit))
  list(beta = round(b, 3), odds = round(exp(b), 3), ci_odds = round(exp(ci), 3),
       ci_p = round(exp(ci) / (1 + exp(ci)), 3), phi = round(summary(fit)$dispersion, 3))
}

cat("==== 情景 1（set.seed(2)）====\n")
set.seed(2)
pi_1a <- rep(0.5, 24); count_1a <- rbinom(24, 10, pi_1a)
pi_1b <- rbeta(24, .5, .5); count_1b <- rbinom(24, 10, pi_1b)
cat("1a 均值、SD:", round(mean(count_1a), 2), round(sd(count_1a), 2),
    "  1b 均值、SD:", round(mean(count_1b), 2), round(sd(count_1b), 2), "\n")
s1 <- tibble(phat_1a = count_1a / 10, phat_1b = count_1b / 10)
for (m in list(c("phat_1a", "binomial"), c("phat_1a", "quasibinomial"),
               c("phat_1b", "binomial"), c("phat_1b", "quasibinomial"))) {
  f <- glm(as.formula(paste(m[1], "~ 1")), family = m[2], weights = rep(10, 24), data = s1)
  cat("--", m, "\n"); str(ci(f))
}

cat("\n==== 情景 2（set.seed(1)）====\n")
set.seed(1)
dose <- c(rep(0,6), rep(1,6), rep(2,6), rep(3,6))
pi_2a <- exp(-2+4/3*dose)/(1+exp(-2+4/3*dose)); count_2a <- rbinom(24, 10, pi_2a)
b <- 2; a <- b*pi_2a/(1-pi_2a); pi_2b <- rbeta(24, a, b); count_2b <- rbinom(24, 10, pi_2b)
s2 <- tibble(dose, pi_2a, count_2a, pi_2b, count_2b)
cat("表 7.2:\n")
print(as.data.frame(s2 %>% group_by(dose) %>%
  summarise(across(c(pi_2a, count_2a, pi_2b, count_2b), list(m = mean, s = sd))) %>%
  mutate(across(-dose, ~ round(.x, 3)))))
cat("2a 总均值、SD:", round(mean(count_2a), 2), round(sd(count_2a), 2),
    "  2b 总均值、SD:", round(mean(count_2b), 2), round(sd(count_2b), 2), "\n")
s2 <- s2 %>% mutate(phat_2a = count_2a / 10, phat_2b = count_2b / 10)
for (m in list(c("phat_2a", "binomial"), c("phat_2a", "quasibinomial"),
               c("phat_2b", "binomial"), c("phat_2b", "quasibinomial"))) {
  f <- glm(as.formula(paste(m[1], "~ dose")), family = m[2], weights = rep(10, 24), data = s2)
  cat("--", m, "\n"); str(ci(f))
}

cat("\n==== 树木生长 ====\n")
tt <- read_csv("data/treetube.csv", show_col_types = FALSE) %>%
  filter(YEAR == 1990 | YEAR == 1991) %>%
  spread(key = YEAR, value = HEIGHT) %>%
  mutate(growth_yr1 = `1991` - `1990`) %>% filter(!is.na(growth_yr1)) %>%
  rename(tubes = TUBEX, id = ID, transect = TRANSECT, species = SPECIES,
         height91 = `1991`, height90 = `1990`) %>%
  dplyr::select(id, transect, species, tubes, height91, height90, growth_yr1)
cat("树数:", nrow(tt), " 样带数:", n_distinct(tt$transect),
    " 有护树管的样带:", n_distinct(tt$transect[tt$tubes == 1]), "\n")
print(as.data.frame(tt[137:146, ]))
lin <- lm(growth_yr1 ~ tubes, data = tt); print(coef(summary(lin)))
cat("R2 =", summary(lin)$r.squared, " sigma =", summary(lin)$sigma, "\n")
ml <- lmer(growth_yr1 ~ tubes + (1|transect), data = tt)
print(coef(summary(ml))); print(VarCorr(ml), comp = c("Variance", "Std.Dev."))
vc <- as.data.frame(VarCorr(ml))$vcov
cat("组内相关 ICC =", round(vc[1] / sum(vc), 4), "\n")
cat("每个样带的树数:\n"); print(summary(as.vector(table(tt$transect))))
