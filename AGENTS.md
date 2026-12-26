# LittleLearner-Calib 工作约定

先读 [README](README.md)、[研究问题](experiment_plan/research_questions.md) 和[统计协议](experiment_plan/statistical_analysis.md)。论文材料追溯到 [references.md](references.md)。`[opinion]`

- 默认主实验冻结所有 LLM 参数。答后固定答案，答前独立询问。保留模型家族、原题、题型、检查点 revision、随机种子及样本来源。`[verified: configs/models.yaml、inference.evaluate、runner.run]`
- 先跑离线测试和小样本。没有明确安排时不连接服务器，不启动 GPU 作业，不上传权重或实验结果。`[opinion]`
- 分开写模拟验收、真实运行、科学结论。课程标签不是逐题暴露证明。共同有效题、全量正确率、拒答及解析失败分列。`[verified: experiment_plan/statistical_analysis.md「从覆盖率开始读」]`
- 固定题单后不得根据正式集改模板或筛题。算法或数据协议变更时保留旧报告，记录新哈希与理由。`[opinion]`
- 使用 uv、Python 3.11–3.12、完整类型注解。执行 `uv run pytest -q`、`uv run ruff check .`、`uv run ruff format --check .`、`uv run basedpyright`。新文档用中文并在事实和研究判断后保留证据标记。`[verified: pyproject.toml、README.md「本机离线验证」]`
- **持续状态维护与阶段同步**：每次完成阶段性进展，必须更新 [README.md](README.md)、本文件状态区与 [experiment_result/README.md](experiment_result/README.md)，并将新增报告、表格与图表同步提交并推送至 `origin/main`（`https://github.com/hamsterjiang23/LittleLearner-Calib.git`），不上传大体积原始权重、密钥或未过滤的大文件。`[opinion]`

## 当前项目状态（2026-12-26）

- **v8.13 ARR 格式复核**　[检查结果](paper/arr_check_v8.13.md) 对应 `fdf7fab`。交付文件未改。恢复标准图文间距后，结论进入第 9 页。图表说明、字号和局限性前的强制分页见检查记录。 `[verified: paper/arr_check_v8.13.md、paper/main.tex 第 88–96 行]`
- **v8.13 匿名稿与数值复核**　[匿名 PDF](paper/main.pdf) 和[匿名工程](LittleLearner_Calib_ACL_Overleaf_v8.13.zip) 已独立重编，正文 8 页，全文 28 页。26 张实验表的 348 行按[本版对照表](experiment_result/stages/v813_numeric_audit.csv)核对。图 9c 使用同提示对照，保留原始实验汇总。 `[verified: paper/report.md 的 v8.13 复核、v813_numeric_audit.csv]`
- **v8.12 数值核查**　[核查记录](paper/numeric_audit_v8.12.md) 对应 `9b3fee6`。表 14B、20B、26 与图 9c 的差异已在 v8.13 处理，保留原核查记录。 `[verified: experiment_result/stages/v812_numeric_audit.csv，paper/numeric_audit_v8.12.md]`
- **v8.12 公式与引文复核（历史快照 9b3fee6）**　[匿名 PDF](https://github.com/hamsterjiang23/LittleLearner-Calib/blob/9b3fee6af48b3799798e8b3badd2a76fecf4c9c4/paper/main.pdf) 和[匿名工程](LittleLearner_Calib_ACL_Overleaf_v8.12.zip) 已独立重编。9 组公式、11 幅图、30 张表与 46 篇文献均有对应引用。[逐条清单](paper/citation_audit_v8.12.md) 记录原始依据和修订范围。`[verified: paper/report.md 的 v8.12 复核]`
- **v8.11 附录公式编号（历史快照 176339e）**　[匿名工程](LittleLearner_Calib_ACL_Overleaf_v8.11.zip) 已独立重编。仅第 28 页 F.4 的目标函数排版有变化，公式编号从（1）连续至（9）。`[verified: paper/Appendix/Post_Mitigation_Audit.tex、paper/report.md 的 v8.11 复核]`
- **v8.10 引言衔接（历史快照 0664ae7）**　[匿名工程](LittleLearner_Calib_ACL_Overleaf_v8.10.zip) 已独立复核。首页引言第二段以一句贡献引导语排满第 56 行，三条贡献仍在第 2 页。第 2–28 页渲染与 v8.9 相同。`[verified: paper/main.pdf、paper/report.md 的 v8.10 复核]`
- **v8.9 引言贡献列表（历史快照 484943e）**　[匿名工程](LittleLearner_Calib_ACL_Overleaf_v8.9.zip) 已独立复核。仅第 2 页渲染有变化。三项贡献紧接图 2，去掉单独的引导句。正文 8 页，全文 28 页。`[verified: paper/main_sections/introduction.tex、paper/report.md 的 v8.9 复核]`
- **v8.8 引言与首页（历史快照 84d414d）**　[匿名工程](LittleLearner_Calib_ACL_Overleaf_v8.8.zip) 已独立重编。首页右栏为图 1 和文献对比表 1，原前三段合为一段，第二段结束于首页。贡献引导句和三项贡献均在第 2 页。第 3–28 页版心与 v8.7 一致，审稿行号顺延。`[verified: paper/main_sections/introduction.tex，paper/main.pdf，paper/report.md 的 v8.8 复核]`
- **v8.7 正文逐栏复核（历史快照 5f283d9）**　[匿名工程](LittleLearner_Calib_ACL_Overleaf_v8.7.zip) 独立编译后逐页文字与渲染一致。正文 8 页，局限性从第 9 页开始，首页无表，图 3 保留两个面板。第 3、5 页补入预测目标和评分解释，附录表 13 统一 Unf-5B 小学 P(True) 的取整。无新增实验。[栏底对照](experiment_result/stages/v87_layout.png)。`[verified: paper/main.pdf，paper/report.md 的 v8.7 复核]`
- **v8.6 正文与附录修订（历史快照 2ec929f）**　[匿名工程](LittleLearner_Calib_ACL_Overleaf_v8.6.zip) 独立编译后逐页文字一致。首页仅保留图 1，文献对比表在第 2 页。图 3 用开发集均值绘制两幅子图。第 8 页含两段相关工作与结论，第 26、28 页双栏已对齐。`[verified: paper/main.pdf，paper/report.md 的 v8.6 复核]`
- **v8.5 正文排版（历史快照 ed0b633）**　[匿名工程](LittleLearner_Calib_ACL_Overleaf_v8.5.zip) 已按页复核。两版正文均为 8 页，每页至少一图一表，局限性从第 9 页开始。实验记录沿用 v8.4。`[verified: paper/main.pdf 第 1–9 页，paper/report.md 的 v8.5 排版复核]`
- **v8.4 投稿前复核（历史快照 10485ec）** 交付为[匿名工程](LittleLearner_Calib_ACL_Overleaf_v8.4.zip)和[复核记录](experiment_result/README.md#v84-check)。正式合并需三规模主实验记录和分离目标重放目录。拒答按 Main-512 贪心正误分组，探针仍预测干预实验自身的冻结正误。追问以原题为抽样单位。署名入口和署名产物只在本地保存。`[verified: scripts/analyze_stage9_mitigations.py L978–981，scripts/recheck_paper.py L160 起，paper/Appendix/Post_Mitigation_Audit.tex L251]`
- **v8.3 论文与干预复核（历史快照 7b912f7）** 以 [正式汇总](experiment_result/stages/stage9_mitigation_summary.json)、[逐题标志](experiment_result/stages/v83_replay.json) 和[重放说明](experiment_result/README.md#v83-replay) 为准。Cold 与 W-KL 使用分离目标，Warm 与 W-Mild 保留为历史对照。旧 `audit/stage9-mitigations` 目录不能直接覆盖正式汇总。历史版本见 [Overleaf](LittleLearner_Calib_ACL_Overleaf_v8.3.zip)。`[verified: scripts/analyze_stage9_mitigations.py L576–726、L953–963，paper/Appendix/Post_Mitigation_Audit.tex L15]`
- **v8.3 统计复核** 已用三规模 Main-512 的逐题记录重建 1,615 行验答统计。固定 2,000 次分层重采样，seed 42，汇总前逐行检查 CSV 和 JSON。此前 v8.2 的“全量闭环”说明已由本次逐题核查更正。参见 [统计协议](experiment_plan/statistical_analysis.md)。`[verified: scripts/rebuild_verification.py 的 verification、scripts/run_revision_audits.py 的 checked_verification]`
- **远程算力**：辅助算力 `dilab`（`ssh hj`，A100 40GB，所有文件/环境/缓存严格置于 `/data/hj`；未终止任何未知 `gpu_runtime` 进程）；早期 Google Colab `ll-calib`（Tesla T4 16GB）已自然过期且未新开付费会话。T4 上 Qwen3/LittleLearner 权重禁止使用 `float16`（已实测溢出），0.6B/1.3B 使用 FP32，5B/7B 与 Qwen2.5-1.5B 在 A100 上使用原生 BF16。`[verified: experiment_result/stages/stage1_smoke_audit.md、experiment_result/stages/stage9_mitigation_audit.md]`
