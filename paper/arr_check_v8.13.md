# v8.13 匿名稿 ARR 投稿核查

2026-12-26 · [审稿 PDF 快照](https://github.com/hamsterjiang23/LittleLearner-Calib/blob/fdf7faba4e6425ec445c49448ea91b4fda1fb18a/paper/main.pdf) · [匿名工程](../LittleLearner_Calib_ACL_Overleaf_v8.13.zip) · [交付哈希](report.md)

**结论为暂不建议原样提交。** 按 2027 年 1 月轮长文核查，现有 PDF 的正文确实止于第 8 页，匿名和源文件一致性检查通过。首要风险是正文压缩了图表与文字的间距，恢复默认值后结论进入第 9 页。本文记录复核结果，未修改交付稿、实验数据或投稿表单。 `[verified: fdf7fab，以下独立重编与排版对照]` `[opinion: 依据 ARR 的标准间距与页数要求]`

## 排版与页数

[ARR 投稿核对清单](https://aclrollingreview.org/authorchecklist)要求沿用标准垂直间距。[ARR 征稿说明](https://aclrollingreview.org/cfp)将通过调整垂直间距规避页数限制列入可能直接退稿的情形。长文正文上限 8 页，包含正文图表。 `[verified: Paper Format、Desk Rejection、Long Papers]`

从 ZIP 独立解压，使用本机 TeX Live 2026 和 latexmk 编译。以下均为 review 模式。每次只在临时目录调整指定设置，保留相同文字和图表，最后一行另去掉四个小结框。 `[verified: main.tex 第 86–98 行，main_sections/experiments.tex 第 9、42、132、211 行，pdftotext 按页抽取]`

| 临时编译条件 | 结论页 | Limitations 起始页 | 总页数 |
|---|---:|---:|---:|
| 原包 | 8 | 9 | 28 |
| 仅删除结论后的强制分页 | 8 | 9 | 28 |
| 仅恢复两项默认图文间距 | 9 | 10 | 29 |
| 恢复两项默认间距并删除强制分页 | 9 | 9 | 28 |
| 在上一行基础上去掉四个 RQ 小结框 | 8 | 9 | 28 |

- [main.tex 第 88–89 行](main.tex#L88) 将 `\textfloatsep` 和 `\dbltextfloatsep` 从默认的 `20pt plus 2pt minus 4pt` 改成 `13pt plus 1pt minus 1pt`。建议恢复默认值，从重复的小结和正文措辞中腾出空间。[第 96 行](main.tex#L96) 的 `\clearpage` 也应去掉，让局限性自然接续结论。第 9 页自然起排本身没有问题。 `[verified: 本地 TeX 长度输出、上表、ACLPUB Limitations]`
- [四个小结框](metadata.tex#L18)中的正文约 9 pt，常规正文为 11 pt。移除小结框的测试说明能恢复正文 8 页，但该测试也使首页第 56 行引导语移至下一页，未处理其余图表问题。不能将测试副本当成最终稿。 `[verified: 第 3、4、6 页文字尺寸、临时稿第 1–2、8 页]`

## 其他格式差异

按 [ACLPUB 版式说明](https://acl-org.github.io/ACLPUB/formatting.html) 区分明确的格式差异和需要人工判断的可读性风险。下列单项均不能用来断言一定退稿。 `[opinion]`

| 项目 | 证据与建议 |
|---|---|
| 图注和表注 | 30 张表和[图 3](fig/fig1_inverse_boundary.tex#L27)的说明都在上方，其余 10 幅图的说明在下方。指南建议统一下置。 `[verified: Figures and tables、41 个 caption 与图表主体的顺序]` |
| 一栏宽度 | 标准栏宽 7.7 cm。[图 4](main_sections/method.tex#L19)和[表 30](Appendix/Post_Mitigation_Audit.tex#L208)分别占 16 cm 版心的 46.5% 和 47%，约 7.44 和 7.52 cm。两者位于跨栏组合内但有独立编号，建议各自至少占满一栏。 `[verified: Layout、Figures and tables、PDF 第 4、28 页]` |
| 印刷可读性 | 图 6 的部分标注约 5.1 pt，图 7 图例约 4.8 pt，图 9c 的柱顶数字约 4.9 pt。表 8、26 的部分行距系数仅 0.73。建议简化图例、放大字、减少拥挤。官方以 A4 打印清晰为准，未规定所有图表文字统一的硬性最小字号。 `[verified: Fonts、PyMuPDF 最终页面文字尺寸、experiments.tex 第 174 行、Post_Mitigation_Audit.tex 第 25 行]` |
| 附录目录 | [目录](Appendix/Appendix_Menu.tex#L7)使用 9 pt、0.94 倍行距、红色链接。建议恢复常规行距和模板深蓝色。 `[verified: Hyperlinks、Appendices、PDF 第 12 页]` |

## 已通过的文件检查

- [该轮 OpenReview 表单](https://api2.openreview.net/invitations?id=aclweb.org%2FACL%2FARR%2F2027%2FJanuary%2F-%2FSubmission)要求分别提供 PDF 和 PDF 源文件。PDF 上限 50 MB，源文件为单个 ZIP 或 TGZ，上限 200 MB。源文件包仅供作者和程序主席访问，允许保留作者信息，但内容必须和提交稿一致。此处的 ZIP 应放在 `PDF_source_files`，补充软件和数据有各自的字段。 `[verified: January 2027 Submission 的 pdf、PDF_source_files、software、data]`
- PDF 为 1,752,323 字节，ZIP 为 1,316,189 字节。36 个文件包含主文件、分节、图片、样式及文献库。[官方样式](https://github.com/acl-org/acl-style-files)中的 acl.sty 和 acl_natbib.bst 与包内版本逐字节相同。原包解压编译后与交付 PDF 的全文及 28 页 144 dpi 渲染逐页一致。 `[verified: cmp、latexmk、pdftotext、PyMuPDF]`
- A4 双栏，标题 128 字符，摘要按空白分词 144 词。审稿行号 001–1618 连续，页码完整，44 个字体条目全部嵌入。正文第 8 页含两段相关工作和结论，第 9 页的局限性未发现新实验、图或额外结果。参考文献后第 12 页开始双栏附录。 `[verified: PDF、pdfinfo、pdffonts、main_sections/abstract.tex、main_sections/limitations.tex]`
- 作者栏匿名，PDF 和包内 9 个图形 PDF 的作者元数据为空。未发现署名机构、私人仓库链接、跟踪下载链接、批注或隐藏文本。483 个内部链接均有有效页面目标，46 个外部目标均为文献链接。文献库与[上次逐条核对](citation_audit_v8.12.md)相同，本轮未重读全部外部论文。 `[verified: PDF 链接、元数据、文字绘制模式、ZIP 源文、git diff 9b3fee6]`
- 按 [ACL Pubcheck 官方说明](https://github.com/acl-org/aclpubcheck)另编无行号 final 副本，本地格式检查返回空错误清单。关闭了依赖外部服务的姓名检查，未上传论文。工具面向终稿，不能代替 ARR 的审稿格式检查。 `[verified: aclpubcheck 36f793a，-p long --disable_name_check，errors-main.json]`

## 需在投稿系统确认

- [Responsible NLP Checklist](https://aclrollingreview.org/responsibleNLPresearch/) 的 B2、C1 需注意。稿内给出模型规模、硬件、精度和配置数，未见逐项许可与总计算量。34 项配置不能代替总 GPU 时数。根据实际记录补充，缺失时按表单如实解释。第 9 页致谢只有 Codex 使用说明，符合 [ARR 的 AI 披露例外](https://aclrollingreview.org/authorchecklist)，仍需在 E1 说明实际使用范围。伦理节现名 Ethics Statement，可采用 ARR 建议的 Ethical Considerations。 `[verified: B2、C1、E1、PDF 第 9、19、22–23 页]`
- [官方日程](https://aclrollingreview.org/dates)将本轮投稿截止日列为 2027 年 1 月 4 日，独立清单和提名的服务贡献者确认最迟在截止后 48 小时完成。作者资料、ORCID、预印本状态、重投、并投及[服务资格](https://aclrollingreview.org/qualifications)无法从两份文件确认。 `[verified: January 2027 Submission、ARR Dates、CFP]`
