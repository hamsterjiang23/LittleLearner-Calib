# v8.13 复核（2026-12-26）

[匿名 PDF](main.pdf) · [匿名 LaTeX 工程](../LittleLearner_Calib_ACL_Overleaf_v8.13.zip) · [本版逐行核对](../experiment_result/stages/v813_numeric_audit.csv) · [v8.12 差异与来源代码](numeric_audit_v8.12.md)

**修订结果**　上版超出舍入范围的 11 项均已更正。另行统一了样本范围、检验中心和图示。26 张实验表共 348 行、2,706 个数值与仓库记录在显示末位半单位内相符。与上版相比，表 18 增加 9 个题数，表 20B 的 1 个合并斜率移至 E.6。5B 配对 Con@8 与平均 P(True)@8 仍为 0.853 和 0.449。 `[verified: v812_numeric_audit.csv、v813_numeric_audit.csv、表 5、表 6、附录 E.6]`

| 位置 | 本版处理 |
|---|---|
| 正文 RQ1、图 2 | 由未舍入的 Avg@16 重算，小学最大差距和 5B 超纲差距分别为 4.0、19.6 个百分点。图 2 标出负平均熵的指数，图注明确八年级比较的是平均 P(True) 与贪心准确率。 `[verified: M 的 exp1_coverage.csv、表 13B、式（4）、fig/fig_overview.pdf]` |
| 表 14B、表 6 | 贪心口径下 0.6B Base 的跨年级差分为 −0.025，p = 0.166。表 14B 用全部双边解析题，0.6B 和 5B 各有 142、507 题，5B 的评分者占比为 98.2%，D = +1.45。表 6 的 100.1% 对应 139 道分歧题。 `[verified: Dev、B 的 exp1_paired.csv 与 exp3_decomposition.csv、D]` |
| 正文 RQ2、表 16、E.4 | 同格式候选的中心化 p 值按三个 GRPO 规模和 5B Base 依次为 0.145、0.443、0.525、0.278。表 16A 从各自未舍入的均值直接取 +1.32、+0.37、+8.92、−2.84。5B 分歧题的评分者项仍为 −2.85。 `[verified: D 的 same_style 和 dc_same_format、P 的 decomp_subsets]` |
| 表 14A、18、19A、20、23B | 区分超纲错题、全部超纲题和全部八年级题。表 18 以题数替代行为标签，5B Unf 的八年级 CoT 胜率为 33/52，即 63.5%。Qwen Instruct 的 0.957 为八年级 AUROC，+0.878 为六至八年级 64 道有效题的合并斜率。LL-1.3B 的原始 ECE 为 0.615。 `[verified: MCQ、CoT、M、SciQA、Qwen 的 exp2_split_iv.csv、P 的 scienceqa_temp_scaling]` |
| 表 8、26、29、图 9c | 冻结基线重跑的准确率与原贪心标签分开报告。Unf-1.3B 的 FQ-Epistemic 在 316 道原答错题中拒答 1 次，TA 为 0.3%，选择性 +0.003，AUROC 为 0.511。图 9c 的 Unf-5B 对照改用同提示的 140/200。绘图代码同步修改，刷新数据图时保留已有的图 2。 `[verified: S 的 main512、paper_audit、arditi_causal_refusal_tests、audit/synthesize.py、scripts/synthesize_paper.py]` |
| D.1、E.1、E.8、F.1 | 写明 0.6B Base 开发集和 Qwen 数学的 2,000 次重采样。3,072 按评分者和题目计数。34 按评估配置计数，同一配置合并开发集和正式评估。两个 400 题训练集共享 200 道小学题，并集与 512 题正式集无交集。 `[verified: 各 report/summary.json、build_mitigation_splits、E.8 十项合计]` |

**证据范围**　仅用仓库既有记录。移除缺少明细的 16 个采样位置的 Trace+1 范围、OLMo 共同 36 题的 Con@8 以及平局计分变化上限。正文与 E.7 改报同一次首样本比较，表 22 分列 38 道分歧题与单次评分有效的 36 题。缺少三规模完整生成及交叉评分日志，无法从逐题输出独立重建全部 AUROC、置换检验和区间。 `[verified: numeric_audit_v8.12.md 的复算范围、H、S 的 paper_audit.check_position、O 的 phase2_math]`

**复算与测试**　9 组数学汇总的 CSV 和 JSON 共 9,656 行一致。重查 1,615 行验答统计和有效 p 值的 BH 校正，复算 4 组共 2,400 条追问记录、11 个检查点的中性提示标志、图 8 的 9 组配对增益，并核对图 9c 在内的主要绘图数据。60 项 pytest 测试、Ruff 检查、格式检查及 basedpyright 均通过。 `[verified: checked_verification、compute_fq_metrics、v83_replay.json、S、uv run 本机检查]`

**交付核对**　正文 8 页，全文 28 页，表 1 和第 56 行贡献引导句仍在首页。第 26、28 页两栏底部位置与 v8.12 一致。独立解压 36 个文件后用 latexmk 编译，文字与 144 dpi 逐页渲染均和本地 PDF 一致。两次编译各有 83 条 Underfull 提示，无 Overfull、未解析引用或 BibTeX 警告。9 组公式、11 幅图、30 张表、28 个目录项、483 个内部链接及 46 个文献标识均通过目标检查。未在线编译或投稿。 `[verified: main.log、main.blg、main.aux、main.toc、pdftotext、PyMuPDF、pdfinfo、pdffonts]`

**SHA-256**　PDF `b60db70e58f2bea11ce7f681d8ba032de68fc67444a4d95065e5e36f0d36d2db`，ZIP `dc3e7c54d575ad36d0e4ee8d90ebefc5a1cef1e14e2fd6988aa61e4efc286050`。 `[verified: shasum -a 256]`

以下 v8.12 对应历史提交 `9b3fee6`。 `[verified: git log]`

# v8.12 复核（2026-12-26）

[匿名稿](https://github.com/hamsterjiang23/LittleLearner-Calib/blob/9b3fee6af48b3799798e8b3badd2a76fecf4c9c4/paper/main.pdf) · [Overleaf 工程](../LittleLearner_Calib_ACL_Overleaf_v8.12.zip) · [公式与 46 条文献逐条核查清单](citation_audit_v8.12.md)

- **论文与来源**　原 45 条文献均查到来源。修正作者名、出版版本、表 1 和表 10 的归类。区分 RLCR 原始奖励和本稿拒答改编，明确表 27B 是基于 Pass@16 的分层。新增 Geifman 等（2019）作为经验 AURC 定义的依据。实验记录与协议未改。`[verified: citation_audit_v8.12.md、references.bib、Appendix/Extended_Related_Work.tex]`
- **编号和引用**　式（1）至（9）均有标签和实际引用。图表独立目标、28 个目录项、484 个 PDF 内部链接、46 个文献条目的外部标识均已核对。原始引用位置与修正理由见清单。`[verified: main.aux、main.toc、main.bbl、PyMuPDF、pdfinfo -dests]`
- **版式与编译**　正文 8 页，全文 28 页。首页第 56 行仍为贡献引导语，第二页保留三条列表。第 26、28 页两栏底部与上一版一致。匿名包 36 个文件，本机解压独立重编，全文文本与 144 dpi 渲染逐页一致。两次各有 87 条 Underfull 提示，均无 Overfull、未解析引用或 BibTeX 警告。未在 Overleaf 在线编译。`[verified: latexmk、pdftotext、PyMuPDF、main.log、main.blg]`
- **SHA-256**　PDF `cc9aadf8b635d1a6b24fcae2f038d429b3f73d43c705849b8a221aff61ee223c`，ZIP `b7dc0142c2bd3e9704b37f25d00de17e74f3c09abf0a9c85d2f0817fbb5df83f`。`[verified: shasum -a 256]`

以下 v8.11 对应历史提交 `176339e`。`[verified: git log]`

# v8.11 复核（2026-12-26）

[匿名稿](main.pdf) · [Overleaf 工程](../LittleLearner_Calib_ACL_Overleaf_v8.11.zip)

- **附录 F.4**　第 28 页固定轨迹目标函数改用自动编号，标签为 `eq:fixed-rollout`。缩短第二行缩进，式（9）在两行右侧居中。公式内容、实验结果和 E.4 均未改动。`[verified: Appendix/Post_Mitigation_Audit.tex，main.pdf 第 28 页，main.aux]`
- **版面与引用**　按 144 dpi 与 v8.10 逐页比对，像素变化仅在第 28 页右栏公式区域。两个匿名包的 36 个文件中，仅 F.4 所在源文件有改动。本机独立解压重编后，全文 28 页的文字和渲染与本地稿一致。公式编号（1）至（9）连续，475 个内部链接及 28 个附录目录目标有效。两次编译各有 97 条 Underfull 提示，均无 Overfull 或未解析引用。未在 Overleaf 在线编译。`[verified: latexmk、pdftotext、PyMuPDF、pdfinfo -dests、两版 ZIP 逐文件比对]`
- **SHA-256**　PDF `94cef95dc3d0ab58fe513306f00918c556a1fe2aa72c09268fe04f446f9a8d33`，ZIP `e52a237c9b33ef7d5b22015ad4a4a870dbaf4feb0050f7f1f487bff246494ce5`。`[verified: shasum -a 256]`

以下 v8.10 对应历史提交 `0664ae7`。`[verified: git log]`

# v8.10 复核（2026-12-26）

[匿名稿](main.pdf) · [Overleaf 工程](../LittleLearner_Calib_ACL_Overleaf_v8.10.zip)

- **引言**　缩短表 1 的说明，使其在第 055 行结束。第二段末句 “We make three contributions to model calibration.” 排满第 056 行。文字右边界距栏边约 0.3 磅，未调整字号、字距或栏宽。第 2 页第 057 行直接开始第一条贡献。两版匿名包仅引言源文件的一行有变化。`[verified: main_sections/introduction.tex，main.pdf 第 1–2 页，两版 ZIP 逐文件比对]`
- **核查**　按 144 dpi 逐页比较 v8.9 和 v8.10，仅首页渲染有变化。正文 8 页，全文 28 页。本机独立解压重编后，匿名包与本地稿的文字和渲染逐页一致。475 个内部链接及 28 个附录目录目标页有效。两次编译各有 97 条 Underfull 提示，均无 Overfull 或未解析引用。写作检查保留 3 条句长及标点提示、1 条图数提示，无错误。未在 Overleaf 在线编译。`[verified: latexmk、pdftotext、PyMuPDF、pdfinfo -dests、check_draft.py、check_figures.py]`
- **SHA-256**　PDF `cd28a0016f3d216f2ce0d449c75a5c94eadea20500a47729979c6f30b15c1da8`，ZIP `05457bdd7f0a5625c6a1f17f51726264345e851ddbfe3b60109b5da801ab2ab4`。`[verified: shasum -a 256]`

以下 v8.9 对应历史提交 `484943e`。`[verified: git log]`

# v8.9 复核（2026-12-26）

[匿名稿](main.pdf) · [Overleaf 工程](../LittleLearner_Calib_ACL_Overleaf_v8.9.zip)

- **贡献列表**　第 2 页第 057–072 行删去单独占行的引导句，三条贡献以加粗短语开头，条目之间不加额外空行。第一项概括答前预测与答后评分的变化，第二项给出 5B GRPO 的 135 道分歧题、八次采样和 AUROC 对比，第三项保留模型间增益尚不确定的限制。`[verified: main_sections/introduction.tex，第 2 页、表 2b、表 6a 和图 8]`
- **分页与工程**　v8.8 和 v8.9 匿名包仅引言源文件有差异，按 144 dpi 逐页比对仅第 2 页渲染改变。第 2 页两栏文字均到达测量下沿，正文 16 栏的栏底留白仍不超过 2 pt。正文 8 页，全文 28 页。匿名包独立解压后在本机重编，文字和渲染与原稿一致。475 个内部链接和 28 个目录目标页通过核查。两次编译各有 97 条 Underfull 提示，无 Overfull 或未解析引用。原始 TeX 写作检查保留 3 条句长及标点提示、1 条图数提示，无错误。未在 Overleaf 在线编译。`[verified: ZIP 逐文件比对、latexmk、pdftotext、PyMuPDF、pdfinfo -dests、check_draft.py、check_figures.py]`
- **SHA-256**　PDF `d78f74d9b32a1d317278118b6d2ca9e8da41528baae49fc780ecb5eb47b356e5`，ZIP `147d8d4427c4e76077f2893f56b4088db4c5f0b799fa1c865d1814f51effb580`。`[verified: shasum -a 256]`

以下 v8.8 对应历史提交 `84d414d`。`[verified: git log]`

# v8.8 复核（2026-12-26）

[匿名稿](main.pdf) · [Overleaf 工程](../LittleLearner_Calib_ACL_Overleaf_v8.8.zip)

- **引言**　合并 v8.7 的前三个自然段，保留原句和引用。第二段末句说明与已有校准和拒答研究的比较。文献对比表 1 位于首页右栏图 1 下方，未恢复已删除的贪心正误交叉表。第 2 页图 2 下方从第 057 行开始连续排入贡献引导句和原有三条贡献。`[verified: main_sections/introduction.tex，main.pdf 第 1–2 页，v8.7 与 v8.8 引言逐词核对]`
- **分页**　正文 8 页，局限性从第 9 页开始，附录目录在第 12 页，全文 28 页。去掉页边审稿行号，按 144 dpi 渲染并对比版心，只有第 1、2 页有变化。正文 16 栏的栏底留白仍在 2 pt 以内，测量方法同 v8.7。`[verified: 提交 5f283d9 与当前 PDF 的 PyMuPDF 版心渲染及逐栏扫描]`
- **工程**　两版匿名包的 36 个文件中仅引言有变化。本机独立解压重编，逐页文字和 144 dpi 渲染均与原稿一致，475 个内部链接指向有效页，附录目录 28 项与实际页码一致。两次编译各有 97 条 Underfull 提示，无 Overfull 或未解析引用。写作脚本对原始 TeX 保留 3 条句长及标点提示、1 条图数提示，均无错误。未在 Overleaf 在线编译。`[verified: ZIP 逐文件比对、latexmk、pdftotext、pdfinfo -dests、PyMuPDF、check_draft.py、check_figures.py]`
- **SHA-256**　PDF `5c6d7e0e638e5fd465c313200b9a36a34dcec37eb72f48e096c21b969b51ae3c`，ZIP `e46f4653342c1076696fbeb8f15283b842b7f4661200f8719b7c0afa18aba401`。`[verified: shasum -a 256]`

以下 v8.7 对应历史提交 `5f283d9`。`[verified: git log]`

# v8.7 复核（2026-12-26）

[匿名稿](main.pdf) · [Overleaf 工程](../LittleLearner_Calib_ACL_Overleaf_v8.7.zip) · [栏底对照图](../experiment_result/stages/v87_layout.png)

## 正文的空白在哪里

v8.6 的第 3 页左栏与第 5 页右栏提前结束。第 7 页的标题上下和第 8 页相关工作之前也有较宽的间距。v8.7 重新安排段落、缩短重复图注，把方法与结果的解释放在对应的图表旁。正文浮动图表与文本间隔设为 13 pt，可伸缩 1 pt。保留 ACL 样式、标题区、页边距、字号和行距。第 11 页右栏随参考文献结束而留空，附录仍从第 12 页开始。`[verified: 提交 2ec929f 的 paper/main.pdf，main.tex，main.pdf 第 1–12 页]`

| 栏底至测量下沿 | v8.6 | v8.7 |
| --- | ---: | ---: |
| 第 3 页左栏 | 49.5 pt | 约 0 pt |
| 第 5 页右栏 | 70.5 pt | 约 0 pt |
| 第 8 页右栏 | 9 pt | 2 pt |

按 144 dpi 灰度渲染，左栏取横坐标 71–289 pt，右栏取 306–524 pt，纵向统一截到 775 pt。每个扫描行至少 4 个像素灰度低于 220 才计为有内容。0 pt 表示末行达到测量下沿，未计页脚或页边距。正文 16 栏最大残余为 2 pt。第 26、28 页的左右栏末行文本框下沿分别相差 0.01 pt 和 0 pt。`[verified: 两版 PDF 的 PyMuPDF 像素与单词坐标，栏底对照图]`

## 论点与证据

按 `bestpaper-writing` 的复核路线，从“同一道题，能否靠置信度判断谁答对”切入。先检验两个模型是否只是在识别题目难度，再让两个评分者匿名评同一组答案，最后分开报告单模型排序和模型间选择。首页保留图 1，文献对比表在第 2 页。图 3 保留开发集双面板。图 4–8 依次对应年级差异、探针、跨检查点迁移、干预和配对区间。第 8 页保留两段相关工作和结论，第 9 页开始局限性。`[verified: main_sections/abstract.tex、introduction.tex、experiments.tex、related_work.tex、conclusion.tex，main.pdf 第 1–9 页]`

- **预测目标与覆盖率**　答前预测对应多次独立尝试的成功比例，答后验答对应固定贪心答案的正误。重复同一个错误也能获得满分一致率。分开说明解析覆盖率与 Pass@16，并报告先前监督训练不同这一限制。`[verified: main_sections/method.tex，Appendix/Notation.tex 的 B.2 和表 13，Appendix/Experimental_Details.tex 的 E.1]`
- **评分差异**　5B GRPO 的 135 道分歧题上，答案项均值为 +0.02，评分者项为 −2.85，总差为 −2.83。两项方向相反，评分者占比可超过 100%。这项分解不能直接判定谁答对。另报同格式干扰项与按主题置换的检验。`[verified: 第 5 页式 2、表 6，附录表 16]`
- **泛化与同预算对照**　探针按课程标准分折，投影和标准化只使用训练折。比较 Trace+1 和一次一致性检查时固定同一条采样。六个单模型均有排序增益，三个规模的模型间增益区间均含零，不能据此断言更善于选择模型。`[verified: Appendix/Statistical_Protocol.tex 的 D.5，Appendix/Experimental_Details.tex 的 E.7，图 8]`
- **数字核对**　1.3B Unfiltered 在 K–5 与 Beyond 的 P(True) 均值为 0.99955 与 0.99948，LittleLearner 为 0.44713 与 0.38077。只将前者描述为接近饱和。5B Unfiltered 的 K–5 均值 0.851454 直接取三位，附录表 13 由 0.852 更正为 0.851，与正文表 2 一致。沿用既有实验，没有重新训练或改变统计口径。`[verified: ../experiment_result/audit/audit-grpo-main512-1.3b-9dafc8131eed/report/exp1_metrics.csv 和 audit-grpo-main512-5b-77271e42d136/report/exp1_metrics.csv 的 p_true、mean_score]`

## 检查和保留项

- **写作**　使用 ICLR_Writing_Skill 提交 `812509c` 下的 `bestpaper-writing`。摘要按脚本计 144 词。原始 TeX 检查无错误，引言有 3 条提示，涉及引用标签中的冒号、短句占比和平均句长。另取引言正文，去除浮动体和列表参数，展开模型名并用可见的章节引用替换标签后，平均句长为 20.4 词，短句占 7.1%，复查无提示。摘要中关于一致率的比较在正文表 5a 给出数值。图表脚本有 1 条数量提示及 1 条表格数量备注。混排浮动体会合并多个题注，实际数量按 PDF 核对，正文含 8 图 9 表。保留覆盖率、同预算对照与区间，方便核验。`[verified: check_draft.py、style_metrics.py、check_figures.py 输出，pdftotext -layout 题注]` `[opinion]`
- **排版与工程**　TeX Live 2026 下本地原稿与独立解压的 36 项匿名包均为 28 页，逐页提取文字及 144 dpi 渲染一致。11 图、30 表连续编号，45 条文献，475 个内部链接均指向有效页，附录目录 28 项目标页匹配。两次编译各有 99 条 Underfull 提示，无 Overfull、未解析引用或 LaTeX Warning。43 项字体均已嵌入，无 Type 3。复核了 28 页缩略图及重点页放大图。未在 Overleaf 线上编译。`[verified: latexmk 日志、main.blg、main.bbl、main.toc、pdfinfo -dests、pdffonts 和 PyMuPDF 核查]`
- **离线验证**　60 项 pytest 通过，Ruff 检查和格式检查通过，basedpyright 无错误或警告。`[verified: uv run pytest -q、uv run ruff check .、uv run ruff format --check .、uv run basedpyright]`
- **SHA-256**　PDF `f5deb016167693e2cdeedf04a2ab61cf0e1af0e162bcea355dea5d64f2bc1217`，ZIP `87d04bab9a7f5063dfe2a3c6bb531fc5da70f479151762de4479f66c7dcdedf4`。`[verified: shasum -a 256]`

以下 v8.6 对应历史提交 `2ec929f`。`[verified: git log]`

# v8.6 复核（2026-12-26）

- **交付**　[匿名稿](main.pdf) · [Overleaf 工程](../LittleLearner_Calib_ACL_Overleaf_v8.6.zip)。删除原首页贪心正误交叉表与引用，文献对比表顺延为第 2 页表 1。第 8 页相关工作参照提交 `ec6a096` 的两段结构，分别讨论置信度与校准、个体差异与后训练。第 8 页保留结论，第 9 页开始局限性。`[verified: main_sections/introduction.tex、main_sections/related_work.tex，main.pdf 第 1、2、8、9 页]`
- **图 3**　左图比较 Base、Chatty、GRPO 的答前置信度。右图比较 GRPO 对贪心答案的 P(True) 与 Avg@8。两者的正确性目标不同。横轴均为 K–5、G6–7、G8，纵轴分别为 0–0.5 和 0–1。逐项对照 [Base](../experiment_result/audit/audit-base-cot-pilot-5b-fe195ec6926b/report/exp1_metrics.csv)、[Chatty](../experiment_result/audit/audit-chatty-pilot-5b-8dd6e375cea3/report/exp1_metrics.csv)、[GRPO](../experiment_result/audit/audit-grpo-pilot-5b-edac6b4591e2/report/exp1_metrics.csv) 的有效分母与均值，15 项均与附录表 17 的三位小数一致。未新增推理或训练。`[verified: fig/fig1_inverse_boundary.tex，三个开发集报告的 prospective_prefill_pct.mean_score、p_true.mean_score、prospective_prefill_pct.target_mean]`
- **附录**　第 26 页补充 16 次采样全部失败的解释范围，第 28 页举例区分贪心答案的正确性标签和采样成功率。两页末行均已对齐。示例只解释训练目标。`[verified: Appendix/Post_Mitigation_Audit.tex，../scripts/run_stage9_mitigations.py L1317–1343，main.pdf 第 26、28 页]`
- **本机验证**　TeX Live 2026 下原稿与独立解压的 36 项匿名包均为 28 页，逐页提取文字和渲染结果一致，482 个内部链接均指向有效页。工程包单独将图 2 的 TeX 包装文件改名为 `fig_overview_caption.tex`，避免与同名 PDF 混淆。11 幅图、30 张表编号连续，45 条文献，附录目录 28 个条目的目标页均匹配。两次构建各有 108 条 Underfull 提示，无 Overfull、未定义引用或 LaTeX Warning。使用 Poppler 渲染复核改动页及图 3 的 96 dpi 局部，未在 Overleaf 在线编译。`[verified: 两次 latexmk 日志、main.toc、main.bbl、pdfinfo -dests、pdftotext -layout 和 PyMuPDF 渲染及链接检查]`
- **离线检查**　按锁定版本重建本机缺失的 MathCAMPS 与 Main-512 题单，后者与冻结记录 SHA-256 一致。60 项 pytest 通过，Ruff 检查、格式检查和 basedpyright 通过。`[verified: ../experiment_result/stages/stage4_protocol_freeze.md，data/processed/main512_manifest.json，uv run 输出]`
- **SHA-256**　PDF `5c30935740ab703990de4c0dd9db2c19d82897a79406ad7fc9259b61f03866e2`，ZIP `61b8177cc8c387f7355a05c34e897780f57b4f97c289dd9746cb78cf6eaafa74`。`[verified: shasum -a 256]`

以下 v8.5 的页码与表号对应提交 `ed0b633`。`[verified: git log]`

# v8.5 排版复核

- **交付**　[匿名稿](main.pdf) · [Overleaf 工程](../LittleLearner_Calib_ACL_Overleaf_v8.5.zip)。匿名版与本机署名版均为 28 页。正文第 1 到 8 页依次有图 1 到 8，对应表 1、2、3 和 4、5 和 6、7、8、9、10。第 9 页为局限性、伦理与匿名 AI 致谢，第 12 页为附录目录。`[verified: 两版独立解压重编后的 pdftotext 逐页标题统计与正文渲染]`
- **数据来源**　表 1 按题号连接两个 5B 模型的贪心正误，双方均对 158 题，仅 LL 对 37 题，仅 Unf 对 98 题，双方均错 219 题。图 3 使用开发集答前均值，完整读数移到附录表 18。图 8 按三个规模列出 Trace+1 相对原始 1-Check 的 AUROC 差及配对 95% 区间。未新增训练或修改统计结果。`[verified: 5B Main-512 generations.jsonl 的 question_id、correct 交叉计数，Appendix/Experimental_Details.tex L25–44，../experiment_result/stages/stage9_mitigation_summary.json L32064 起]`
- **检查**　两个 ZIP 各自重编后与原稿逐页文本相同，均无未解引用、Overfull、LaTeX Warning、Type 3 或未嵌入字体。匿名版与署名版分别有 106、89 条 Underfull 提示。引言检查将表 1 的 LL correct 和 LL wrong 行名误判成粗体段首标题，单独核查正文后为 0 错误、5 条句长提示。图表检查为 0 错误、3 条提示，涉及图 1 短图注、图 4 首次引用位置及图的数量。保留简洁图注，图 4 已在方法中引用，逐页图表分布由 PDF 实测。`[verified: v85-extracted 的 main.log 与 pdffonts，check_draft.py L93，check_figures.py 输出，main_sections/method.tex L14]`

以下版本的表号、页码和哈希对应提交 `10485ec`。`[verified: git log 10485ec]`

# v8.4 投稿前复核（2026-12-26）

[匿名稿](main.pdf) · [Overleaf 工程](../LittleLearner_Calib_ACL_Overleaf_v8.4.zip) · [实验记录](../experiment_result/README.md#v84-check) · [统计协议](../experiment_plan/statistical_analysis.md)。署名版本仅保存在本机，未提交 OpenReview。`[verified: 匿名稿第 1 页，paper/main.tex L86–93，交付清单 LittleLearner_Calib_ACL_Overleaf_v8.4.zip]`

## 结论与证据边界

- **同预算比较**　表 9 增补原始 1-Check。5B 的单模型 AUROC 从 0.781、0.742 升至 0.834、0.789。分歧题上增益为 0.033，95% 区间为 [−0.010, 0.073]。摘要与结论只主张单模型排序增益，校准误差单列。三规模比较是事后检验。`[verified: table/exp6_remedies.tex L27–31，main_sections/experiments.tex L219–222，Appendix/Experimental_Details.tex 的 Does entropy add information]`
- **主表交叉检查**　表 2 使用 GRPO Avg@16 和 Base 贪心正确率。K–5 的领先方向随规模变化。Unf-5B 小学 P(True) 按可用项均值 0.851454 直接取三位为 0.851。表 3a 直接从逐规模 exp1_paired.csv 取整，修正三处区间端点。表 3b 开发集只列可追溯的均值与题数，原 15 个区间没有可核算的统一来源。表 4 将自身错误与同格式干扰项分开，附录另列同格式自身错误的样本数。`[verified: table/main_exp1.tex L17–27、40–43，fig/fig1_inverse_boundary.tex L9–24、36–42，main_sections/method.tex L29–44，Appendix/Statistical_Protocol.tex L125–134，5B Base pilot 的 exp1_metrics.csv L48、176、192]`
- **干预和追问**　正式贪心标签替换干预日志标签用于拒答分组。原题级记录可用的四组重算合并置信区间，其余 35 组撤下合并区间。附录分开说明科学题的全量与条件拒答率、OLMo 首轮输入、探针目标及分离监督目标的训练公式。Warm 与 W-KL 同时改变多个条件，不能分离单一因素效应。`[verified: ../experiment_result/README.md L27–30，Appendix/Post_Mitigation_Audit.tex L163–167、245–262]`
- **复现范围**　本轮只在既有记录上做离线分析。60 项测试、Ruff 检查及格式、basedpyright 均通过。完整复现仍依赖主实验原始日志与适配器记录。已核对 45 条参考文献题名，未逐篇核对全文、作者顺序和最新出版状态。`[verified: pytest 输出 60 passed，ruff 输出 117 files already formatted，basedpyright 输出 0 errors，main.bbl 的 45 项 bibitem，../experiment_result/README.md L30]`

## 格式与交付

- **版面**　使用[官方 ACL 样式](https://github.com/acl-org/acl-style-files)，acl.sty 和 acl_natbib.bst 对比上游内容一致。恢复图表及附录标准间距，保留正文表 9，图 7 移至附录。摘要 182 词，两版均为 A4 共 28 页，结论第 8 页，局限、伦理与 AI 致谢第 9 页，附录目录第 12 页。`[verified: main.pdf 第 1、8、9、12、23 页，样式文件 LF 比对为 True，main_sections/limitations.tex L1–16]`
- **交付验证**　匿名包 36 项，署名包 37 项，后者附 main.bbl。分别独立解压重编，逐页文本与打包前一致，无未解引用、LaTeX Warning、Overfull、Type 3 或未嵌入字体。匿名 PDF 作者元数据为空，未检出已知作者账号、邮箱和本机路径。匿名 ZIP 的 SHA-256 为 `e161c91f4a7c32f0abea13cd51fdf8375a3c1a788b634b2cd3eeb1eeffc0c2e4`，PDF 为 `eb547e64d07ff488608c25d5d16550fc57b5e2ff738bb5087d419d7145a01b9a`。`[verified: release-extracted 两份 main.log、main.blg，pdfinfo 与 pdffonts 输出，独立编译输出 independent text identical]`
- **剩余提示**　匿名与署名版有 104 和 89 条 Underfull 排版提示。写作检查有 5 条句长提示。图表检查有 1 条首次引用位置提示，图 3 实际在第 3 页已引用，第 4 页展示。两个检查脚本均为 0 错误。建议提交前按 A4 实际尺寸查看密集表格。`[verified: check_draft.py 输出 0 error(s), 5 warning(s)，check_figures.py 输出 0 error(s), 1 warning(s)，main.pdf 第 3–4 页，main.log 的 Underfull 统计]` `[opinion]`

## 作者需核对

- 请在 [ARR 投稿表](https://aclrollingreview.org/cfp)的 Responsible NLP Checklist 如实填写 AI 工具与用途。稿内致谢当前文字见下，作者需根据实际参与情况补全。`[verified: ARR CFP L159–164，ARR authorchecklist L56，main_sections/limitations.tex L15–16]`

> We used OpenAI Codex to develop code, run experiments, check statistics, prepare figures and draft and revise the manuscript.

- 依据[投稿检查表](https://aclrollingreview.org/authorchecklist)确认作者顺序、所有作者 OpenReview 资料、ORCID、预印本状态及是否为重投。不要在匿名附件中附带署名包或实名仓库链接。`[verified: ARR CFP L18、137，ARR authorchecklist L37、54–58]`
- 自 2026 年 10 月起，保证送审需要合格的服务贡献者，缺少时进入抽签。被提名人须在投稿截止后 48 小时内完成服务注册。各人最多为两篇论文承担这一角色。`[verified: ARR CFP L181–187]`

---

# v8.3 论文复核与交付（历史快照 7b912f7）

- **统计口径**　答前主分析采用 Avg@8，并列出按 greedy 正误计算的敏感性结果。单题与零方差的验答统计不报告区间或显著性。详见[复核记录](../experiment_result/README.md#v83-replay)。`[verified: main_sections/experiments.tex L37，Appendix/Statistical_Protocol.tex L8–10]`
- **干预结果**　图 6、图 9 和附录使用分离目标的 Cold、W-KL 结果。图 6 空分母以短横线表示。表 27 的 LL Cold 小学答对后改错为 39.1%。跨层结果的描述限于相应层和冻结正确性标签。`[verified: main_sections/experiments.tex L130，Appendix/Post_Mitigation_Audit.tex L135、L224–226、L251]`
- **交付**　[匿名稿](main.pdf) 和 [Overleaf 工程](../LittleLearner_Calib_ACL_Overleaf_v8.3.zip) 保留审稿格式。署名预印本另存在本机。匿名与署名包分别含 36、37 个文件，署名包带 main.bbl。两个版本均为 27 页，结论在第 8 页，第 9 页为局限性，第 12 页为附录目录。`[verified: v8.3 ZIP 清单、pdftotext 第 8、9、12 页]`
- **排版与写作检查**　最终编译无未解引用、LaTeX Warning 或 Overfull。匿名与署名稿分别有 117、101 条 Underfull 松排提示。写作检查摘要通过，引言有 5 条密度和句式提示。图表检查提示生成与验答图的首次引用位置，源文件中方法段已在图前引用。`[verified: main.log 的 Underfull 统计，check_draft.py 输出 0 errors 5 warnings，check_figures.py 输出 0 errors 1 warning，main_sections/method.tex L14、L24]`

---

# Writing Report (`bestpaper-writing` + Modular ACL Main v8.0 Final Release)

## 1. Paper Framing & Full Revision Progression (v1 → v7.0 → v8.0 ARR-Hardened Final)

- **Title**: *Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure*
- **Narrative Architecture**: Scientific **RQ1–RQ4** narrative with zero internal workflow/stage labels, just-in-time notation, and strict separation between a crisp two-axis main story (`Accuracy` + `AUROC/ECE`) and a complete audit appendix (Appendices A–F):
  - **Controlled Pretraining Exposure**: frozen architecture-matched `LittleLearner` / `Unfiltered` pairs (`0.6B`/`1.3B`/`5B`, Base / Chatty SFT / GRPO-Math-Expert) on `MathCAMPS` and `ScienceQA`.
  - **Cross-Family Post-Training Replication**: independent non-Qwen 7B `allenai/OLMo-2-1124-7B` (`Base → SFT → DPO → RLVR`) on `MMLU-570`, `ScienceQA-560`, and competition `MATH-200` ($K=8$), plus `Qwen2.5-1.5B` (Base vs. Instruct).
- **Major Upgrades in v8.0 (Full ARR Reviewer Revision Package: All 3 Clarity Fixes + All 3 Full-Scale A100 GPU Upgrades)**:
  1. *Zero-Cost Precision & Clarity Hardening*:
     - Added crisp inline micro-definitions on first mention in the main text for *verbal hijacking* (Section 3.3) and *Boundary-Gated (wb)* white-box heads (Section 3.4).
     - Explicitly separated training-free ranking/individuation (`Trace+1-Check` 0-train) from supervised 3-scalar Platt calibration (`ECE`) across Abstract, Introduction, and Section 3.4.
     - Explicitly distinguished genuine recalibration on general-purpose `OLMo-2` from uniform-floor probability flattening (`T* (flat floor)`) on hijacked near-chance `LL-5B ScienceQA` in Section 3.4, Table 6, and Figure 6(b).
  2. *Three Full-Scale A100 GPU Confirmatory Upgrades*:
     - **Full `Main-512` 5B 256-Token CoT Verification** (`ctrl-cot-verify-grpo-5b-main512`, all 512 items including all 52 Grade 8 blind-spot items): tightened Figure 4(b) CIs dramatically and confirmed that CoT lifts arithmetic checking in K–5 and overlapping Grades 6–7 while leaving `LL-5B` at exact chance on unseen Grade 8 equations (`Table 3c`, `Figure 4b`, `Table 14`).
     - **Full `Main-512` 5B Pure-Base Two-Shot CoT** (`audit-base-cot-main512-5b-75c3da983d91`, all 512 items, $K=8$, nearly 3× more discordant pairs): reproduced zero-GRPO/zero-SFT competence gaps, inverse explicit overconfidence, rater-bias dominance, and `Trace-1×`/`Con@8` individuation (`Table 2a`, `Table 3a–b`, `Table 11B`).
     - **Paired 5B `RLCR (Warm)` Reward/KL Sensitivity Ablation** (`rlcr_warm_kl` and `rlcr_warm_mild` + 11-phase `cross_2x2` + 9-checkpoint `deep_mech`): proved `Unf-5B`'s earlier default warm-start collapse stemmed from heavy seeding and weak KL reward hacking—gentler seeding plus stronger KL cleanly restores `Unf-5B`'s K–5 accuracy, positive selectivity, and near-zero `ScienceQA` over-refusal—yet `LL-5B` still reproduces the exposure-driven split, oscillating between massive off-domain over-refusal and zero Grade 8 abstention while remaining null on canonical paired individuation and flat at chance in L22 nonlinear MLP probes across all nine checkpoints (`Table 5a`, `Table 22`, `Table 23`, `Table 26`, `Figure 10`).
  3. *v7.0 Visual & Layout Heritage Preserved*:
     - VERPO/GLES Red–Orange–Blue grid-free vector figures (`Overview` as **Figure 1**, centered titles + symmetric top-strip legends, crisp white in-bar labels on **Figure 10**), 0.0pt bottom-aligned composite main tables (**Tables 2–6**) and side-by-side appendix tables (**Tables 13–14**, **Tables 25–26**), uniform leading zeros, one-line-per-symbol **Table 8**, formal **Appendix B Preliminaries**, and `p-accept` v5 **Strong Accept** baseline ([p_accept_report.pdf](p_accept_report.pdf)).

## 2. Compilation, Checker & Overleaf Bundle Verification (v8.0)

- **`bestpaper-writing` Automated Checks**: `check_draft.py` = **`0` errors** across all 7 main sections and 6 appendix files; `check_figures.py` = **`0` errors** across all 10 figures and 24 tables; `pdftotext` leak scan = **`0` `Stage N` / `.py` / pending leaks**.
- **LaTeX Compilation (`pdflatex` + `bibtex`, official `[review]` ACL two-column style)**:
  - Exit status: `0` · LaTeX errors: **`0`** · BibTeX/LaTeX warnings: **`0`** · Overfull `\hbox`/`\vbox`: **`0`** · `\scriptsize`/`\tiny` occurrences: **`0`**
  - Length: **27 pages total**; Sections 1–5 (including full `Conclusion`) fit strictly inside **Pages 1–8** with **exact uniform float pacing (`1, 1, 2, 2, 2, 2, 2, 2` across Pages 1–8: 8 sleek grid-free red–orange–blue figures + 6 compact composite tables, zero 0-float pages and zero 3-float pileups)**; `Limitations` + `Ethics Statement` + `References` open cleanly at the top of **Page 9**; balanced Appendix **Pages 13–27** (`Table 24` on Page 26, `Figure 10` + aligned `Tables 25–26` + balanced prose on final **Page 27**); single-line **Table 7/8** & zero bare `\multicolumn` across all 26 tables.
- **Overleaf Bundle**: [LittleLearner_Calib_ACL_Overleaf_v8.0.zip](../LittleLearner_Calib_ACL_Overleaf_v8.0.zip) (37 clean source/figure files, POSIX `/` paths, standalone clean-directory converged compile verified at **27 pages / 0 errors / 0 warnings / 0 overfulls**).
