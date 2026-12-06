# 翻译与排版规则（STYLE）

适用于三卷全部译稿。目标读者：统计基础薄弱的初学者。正文要**像原书本身用中文写成**：忠实、通顺、不带翻译腔，也不带“AI 腔”。

## 1. 忠实

- 逐段翻译。原书一段 → 译文一段，段落顺序不变；不合并、不拆分、不省略任何句子、脚注、表注、图注。
- 不增加原书没有的句子：不加“值得注意的是”“综上所述”“换句话说”“不难看出”“让我们”之类的过渡或总结；不解释原书没解释的东西。
- 不改写例子、数据、数字。数字照抄原书（小数位数、科学记数法都照原样）；只是正文和公式里省略前导零的小数补上 0（.60 写作 0.60），代码和软件输出一字不改。原书明显的印刷错误照原样译出，并加注释 `% @check: 原书此处疑为……`，由 Claude 核实后统一处理。
- 语气照原书：原书说 we 就译“我们”；原书用祈使句（Show that…）就译“证明……”。
- 句子可以按中文习惯调整语序，长句可以断开，但意思不能增减。

## 2. 术语与人名

- 术语一律按 `common/glossary.yaml` 的 `zh`；`avoid` 里的译名不要用。
- 原书**加粗**的术语（通常是首次定义处），写成 `\term{中文}{English}`，输出为“**中文**（English）”。其余地方只写中文。同一术语在一章内只在第一次出现时附英文。
- 原书斜体强调译为 `\emph{…}`。
- 人名、分布名中的人名、软件名、数据集名、变量名保留英文：Nelder 和 Wedderburn（1972）、Poisson 分布、Wald 统计量、R、Stata。文献引用写成“作者（年份）”，三位以上作者写“Aitkin 等（2005）”，不写 et al.。
- 缩写（GLM、MLE、GEE、REML 等）照原书使用；首次出现时如原书给了全称，按 `\term` 处理。

## 3. 标点与排版

- 中文用全角标点（，。：；？！“”（））；公式、数字、英文单词与中文之间加一个半角空格（行内公式 `$…$` 两侧也加空格，但紧挨中文标点时不加）。
- 引号用“”；书名、软件名不加书名号。
- 列表、编号照原书。

## 4. 结构与编号（LaTeX）

- 每个切片输出一个 `.tex` 片段，不含导言区、不含 `\begin{document}`。
- 章：`\section{章名}`（入口文件会先 `\setcounter{section}{N-1}`，章号自动显示“第 N 章”）。节：`\subsection{…}`（显示 N.1）。小节：`\subsubsection{…}`（显示 N.1.1）。原书没编号的小标题用 `\paragraph{…}`。
- **方程编号**：原书有编号的方程一律用 `\begin{equation} … \tag{1.4} \end{equation}`，多行用 `align` 并对有编号的行写 `\tag{…}`、无编号的行写 `\notag`。原书无编号的陈列公式用 `\[ … \]` 或 `align*`。正文引用写纯文本“式 (1.4)”“方程 (2.9)”，不用 `\ref`。
- **记号**照原书，不统一改写：原书向量用粗体就用 `\mathbf{y}` / `\boldsymbol{\beta}`；转置写 `^{\mathrm{T}}`（原书若用 T）；`\log`、`\exp`、`\mathrm{E}`、`\mathrm{var}` 照原书大小写与字体。帽子：原书 $\widehat{\theta}$ 用 `\widehat`，$\hat\theta$ 用 `\hat`。
- **图**：
  ```latex
  \begin{figure}[htbp]
    \centering
    \origfig{fig1-1.pdf}   % book: Figure 1.1
    \caption{译出的图注}
  \end{figure}
  ```
  文件名按 `fig<章>-<号>.pdf`，由 Claude 裁剪。图中的英文标注不改；若图注需要说明图中的英文标签，照原书图注翻译即可，不另加说明。
- **表**：重排为三线表（`booktabs`：`\toprule`、`\midrule`、`\bottomrule`），表题用 `\caption{…}` 放表格上方，后面加注释 `% book: Table 1.2`。表头译成中文，数字照抄；原书表注放在表下 `\par\footnotesize 注：……`。很长的表用 `longtable`。
- **图表编号**由 LaTeX 自动生成，因此原书的每一张图、每一张表都必须出现，且顺序与原书一致。
- **代码与软件输出**：书中的 R、Stata 代码和输出原样放进 `\begin{RCode}[R] … \end{RCode}`（必须写上 `[R]`：首行以 `#` 开头时，省略可选参数会导致编译错误）（Stata 用 `\begin{verbatim}…\end{verbatim}`；原书代码块带标题时，Stata 也放进 `\begin{RCode}[Stata 代码（…）]`，只借用代码框和标题样式，与 R 代码块一致），一个字符都不改；只把代码里的英文注释翻成中文。
- **习题**：照译题干，不写答案。
  ```latex
  \subsection{习题}
  \begin{enumerate}[label=\textbf{1.\arabic*}, leftmargin=*]
    \item ……
  \end{enumerate}
  ```
  小问 (a)(b)(c) 用嵌套 `enumerate`，`label=(\alph*)`。

## 5. 给 Claude 的标记（注释，不显示）

- `% @check: ……` 拿不准的译法、疑似原书错误、看不清的符号。
- `% @newterm: English -> 建议译名` 术语表里没有的术语。
- `% @sup: ……` 你认为初学者在这里需要补充解释的位置和原因（只写一句，不写补充内容本身）。
- `% book: Figure 1.1` / `% book: Table 1.2` 标出原书图表号。

## 6. 补充框（只由 Claude 写）

四类，均可用开关整体隐藏（纯译本）：
- `\begin{supderiv}[补充推导] … \end{supderiv}`：补上原书跳过的代数步骤。
- `\begin{supnote}[补充理解] … \end{supnote}`：术语、记号、概念的简短提示。
- `\begin{rcheck}[R 复算] … \end{rcheck}`：用 R 复算原书数字的结果与差异说明。
- `\begin{supfig}{标题} \supgraphic[宽度]{文件名.pdf} 说明 \end{supfig}`：补充图（用户 2026-12-02 要求多用图）。统计示意图用 Python matplotlib + `scripts/sci_palette.py` 画（本机 R 的 cairo 设备不可用），脚本放 `<卷>/code/supfig_ch<N>.py`，输出 `figures/sup/ch<N>-<名>.pdf/.png`；概念图（模型关系、分布关系、概率树）用 TikZ 写成 `figures/sup/*.tex`，在框里 `\input`。

补充图的原则：用原书自己的例子和参数（如本章数据、例题的 $\lambda$）；不重复原书已有的图；不替习题给出答案；Okabe-Ito 配色，不用北大红；图中文字用中文，避免 Unicode 减号（FandolHei 缺字）；说明文字两三句，讲清“看图看什么”。术语与正文、术语表一致（如“原假设”“P 值”“网格搜索”）。每章通常 3–6 张补充图。

上限：补充框每节通常 0–1 个（补充图另计）；每章补充文字不超过正文的 15%（理论章不超过 20%）。补充框里的公式不编号（用 `\[ \]`），图不进正文编号。

原书错误：用 R 或源文件确认后，在正文直接改正，在书末“与原书的差异说明”表中登记，并在附近的 rcheck 或 supnote 里说明；原书图里的错误（图例等）无法改动，只登记和说明。
