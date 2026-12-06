# Dobson & Barnett 第 4 版第 3 章：复算表 3.2 的死亡率
# 运行：Rscript code/ch3_check.R
library(dobson)
data(mortality)
rate <- mortality$deaths / mortality$population * 1e5
print(data.frame(mortality, rate = round(rate, 1)))
# 书中：5.6 30.2 31.1 91.7 231.8 394.0 504.4 654.4
