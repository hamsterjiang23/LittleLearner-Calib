# LittleLearner-Calib 工作约定

先读 [README](README.md)、[研究问题](experiment_plan/research_questions.md) 和[统计协议](experiment_plan/statistical_analysis.md)。论文材料追溯到 [references.md](references.md)。`[opinion]`

- 默认主实验冻结所有 LLM 参数。答后固定答案，答前独立询问。保留模型家族、原题、题型、检查点 revision、随机种子及样本来源。`[verified: configs/models.yaml、inference.evaluate、runner.run]`
- 先跑离线测试和小样本。没有明确安排时不连接服务器，不启动 GPU 作业，不上传权重或实验结果。`[opinion]`
- 分开写模拟验收、真实运行、科学结论。课程标签不是逐题暴露证明。共同有效题、全量正确率、拒答及解析失败分列。`[verified: experiment_plan/statistical_analysis.md「从覆盖率开始读」]`
- 固定题单后不得根据正式集改模板或筛题。算法或数据协议变更时保留旧报告，记录新哈希与理由。`[opinion]`
- 使用 uv、Python 3.11–3.12、完整类型注解。执行 `uv run pytest -q`、`uv run ruff check .`、`uv run ruff format --check .`、`uv run basedpyright`。新文档用中文并在事实和研究判断后保留证据标记。`[verified: pyproject.toml、README.md「本机离线验证」]`
- **持续状态维护与阶段同步**：每次完成阶段性进展，必须更新 [README.md](README.md)、本文件状态区与 [experiment_result/README.md](experiment_result/README.md)，并将新增报告、表格与图表同步提交并推送至 `origin/main`（`https://github.com/hamsterjiang23/LittleLearner-Calib.git`），不上传大体积原始权重、密钥或未过滤的大文件。`[opinion]`

## 当前项目状态（2026-12-19）

- **已授权长期研究 Goal**：已完成全部十阶段科研实验与论文闭环（Stage 1–8 共 34 项真实 GPU 运行 + Stage 9 配对 5B/1.3B 五类后置纠偏范式、纠偏后 $2\times 2$ 偏置、非线性 MLP 探针、中后层因果方向手术与 7B `OLMo-2` 外部对照 + Stage 10 零权重修改轻量置信度表达 `Trace-1×`/`Trace+k-Check` 完整基线对照、ACL 2025 紧凑镜像对称纯 booktabs 正文/附录重构、矢量图紧凑化与全稿零内部阶段标签清洗、第五轮 P-Accept 标准协议盲审 **Strong Accept** 及 `bestpaper-writing` 全量检查精修 **v5.2**，总计 31 页、正文严格 $\le 8$ 页且含 6 张镜像对称主表与 5 张紧凑主图、全表 `\footnotesize` 零 `\scriptsize`/`\tiny`、0 错误/0 警告/0 越界，见 [paper/main.tex](paper/main.tex)、[paper/main.pdf](paper/main.pdf)、[paper/report.md](paper/report.md)、[paper/p_accept_report.pdf](paper/p_accept_report.pdf) 与 [LittleLearner_Calib_ACL_Overleaf_v5.2.zip](LittleLearner_Calib_ACL_Overleaf_v5.2.zip)）。`[verified: paper/main.pdf、paper/report.md、experiment_result/stages/p_accept_v5_report.md]`
- **远程算力**：辅助算力 `dilab`（`ssh hj`，A100 40GB，所有文件/环境/缓存严格置于 `/data/hj`；未终止任何未知 `gpu_runtime` 进程）；早期 Google Colab `ll-calib`（Tesla T4 16GB）已自然过期且未新开付费会话。T4 上 Qwen3/LittleLearner 权重禁止使用 `float16`（已实测溢出），0.6B/1.3B 使用 FP32，5B/7B 与 Qwen2.5-1.5B 在 A100 上使用原生 BF16。`[verified: experiment_result/stages/stage1_smoke_audit.md、experiment_result/stages/stage9_mitigation_audit.md]`
- **阶段进度（全部十阶段完成 ✅，单测与静态检查零错误 + v5.1 官方双栏终稿）**：Stage 0 ✅ · Stage 1 ✅ · Stage 2 ✅ · Stage 3 ✅ · Stage 4（冻结 `Main-512` $K=16$ 全三规模）✅ · Stage 5（外部 `Qwen2.5-1.5B`、全三规模 ScienceQA、探针迁移）✅ · Stage 6（ACL Main 论文交付包）✅ · Stage 7（ACL Main 模块化 LaTeX 初稿）✅ · Stage 8（10 项审稿驱动 GPU 运行 + 非 Qwen 7B `OLMo-2` 四阶段外部复现 + P-Accept v4）✅ · Stage 9（五类后置纠偏范式与因果手术受控审计）✅ · Stage 10（`Trace-1×`/`Trace+k-Check` 完整轻量置信度基线对照 + ACL-2025 紧凑纯 booktabs 表格排版 + 正文压缩晋升 Stage 9 主表/主图 5 + 重绘无陈旧术语总览图 2 + P-Accept v5 **Strong Accept** 与 v5.1 审稿精修闭环）✅。`[verified: experiment_result/README.md、experiment_result/stages/dualgate_mitigation_summary.json、experiment_result/stages/p_accept_v5_report.md、paper/main.pdf]`
