# 补充图的统一画法：Okabe-Ito 配色、矢量 PDF、中文标注（cairo_pdf + 系统中文字体）
OI <- c(blue = "#0072B2", orange = "#E69F00", green = "#009E73", vermilion = "#D55E00",
        sky = "#56B4E9", purple = "#CC79A7", yellow = "#F0E442", black = "#000000")
GREY <- "grey55"
SUPFONT <- "PingFang SC"
sup_pdf <- function(file, width = 6, height = 3.6) {
  grDevices::cairo_pdf(file, width = width, height = height, family = SUPFONT)
  par(mar = c(4, 4.2, 1.2, 1), mgp = c(2.4, 0.7, 0), las = 1, cex = 0.95,
      bty = "l", tcl = -0.3, family = SUPFONT)
}
