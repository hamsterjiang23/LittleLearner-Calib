# LittleLearner-Calib 工作约定

先读 [README](README.md)、[研究问题](experiment_plan/research_questions.md) 和[统计协议](experiment_plan/statistical_analysis.md)。论文材料追溯到 [references.md](references.md)。`[opinion]`

- 默认主实验冻结所有 LLM 参数。答后固定答案，答前独立询问。保留模型家族、原题、题型、检查点 revision、随机种子及样本来源。`[verified: configs/models.yaml、inference.evaluate、runner.run]`
- 先跑离线测试和小样本。没有明确安排时不连接服务器，不启动 GPU 作业，不上传权重或实验结果。`[opinion]`
- 分开写模拟验收、真实运行、科学结论。课程标签不是逐题暴露证明。共同有效题、全量正确率、拒答及解析失败分列。`[verified: experiment_plan/statistical_analysis.md「从覆盖率开始读」]`
- 固定题单后不得根据正式集改模板或筛题。算法或数据协议变更时保留旧报告，记录新哈希与理由。`[opinion]`
- 使用 uv、Python 3.11–3.12、完整类型注解。执行 `uv run pytest -q`、`uv run ruff check .`、`uv run ruff format --check .`、`uv run basedpyright`。新文档用中文并在事实和研究判断后保留证据标记。`[verified: pyproject.toml、README.md「本机离线验证」]`
- **持续状态维护与阶段同步**：每次完成阶段性进展，必须更新 [README.md](README.md)、本文件状态区与 [experiment_result/README.md](experiment_result/README.md)，并将新增报告、表格与图表同步提交并推送至 `origin/main`（`https://github.com/hamsterjiang23/LittleLearner-Calib.git`），不上传大体积原始权重、密钥或未过滤的大文件。`[opinion]`

## 当前项目状态（2026-12-20）

- **已授权长期研究 Goal**：已完成全部十阶段科研实验、ARR 外部审稿完整升级包与论文闭环（Stage 1–8 基础 GPU 实验 + Stage 9 配对 5B/1.3B 五类后置纠偏范式含真金标准冷启动/预热/KL-惩罚敏感度消融 `RLCR`、11 阶段纠偏后 $2\times 2$ 偏置、9 检查点非线性 MLP 探针、中后层因果方向手术与 7B `OLMo-2` 外部对照 + Stage 10 零权重修改轻量置信度表达 `Trace-1×`/`Trace+k-Check`、Platt 校准 `Con@16`、全量 `Main-512` 5B 256-token CoT 验答、全量 `Main-512` 5B 纯 Base 两样本 CoT 及 ARR 审稿三项写作精修，以及 **v8.0** 终稿：VERPO/GLES 无网格红橙蓝全图、居中标题与对称顶部图例、Overview 置前为 Figure 1、8.0 页正文含完整结论 + 8 图 + 6 复合对称表、第 9 页 Limitations、附录含 Preliminaries 与单行 Table 7/Table 8、列间距均衡的 Table 16/Table 20、全表前导零统一且零占位符、全稿 27 页、0 错误/0 警告/0 越界、零内部阶段标签与 `.py` 泄漏，见 [paper/main.tex](paper/main.tex)、[paper/main.pdf](paper/main.pdf)、[paper/report.md](paper/report.md)、[paper/p_accept_report.pdf](paper/p_accept_report.pdf) 与 [LittleLearner_Calib_ACL_Overleaf_v8.0.zip](LittleLearner_Calib_ACL_Overleaf_v8.0.zip)）。`[verified: paper/main.pdf、paper/report.md、experiment_result/stages/stage9_mitigation_summary.json]`
- **远程算力**：辅助算力 `dilab`（`ssh hj`，A100 40GB，所有文件/环境/缓存严格置于 `/data/hj`；未终止任何未知 `gpu_runtime` 进程）；早期 Google Colab `ll-calib`（Tesla T4 16GB）已自然过期且未新开付费会话。T4 上 Qwen3/LittleLearner 权重禁止使用 `float16`（已实测溢出），0.6B/1.3B 使用 FP32，5B/7B 与 Qwen2.5-1.5B 在 A100 上使用原生 BF16。`[verified: experiment_result/stages/stage1_smoke_audit.md、experiment_result/stages/stage9_mitigation_audit.md]`
- **阶段进度（全部十阶段与 ARR 审稿完整升级完成 ✅，单测与静态检查零错误 + v8.0 官方双栏终稿）**：Stage 0 ✅ · Stage 1 ✅ · Stage 2 ✅ · Stage 3 ✅ · Stage 4（冻结 `Main-512` $K=16$ 全三规模）✅ · Stage 5（外部 `Qwen2.5-1.5B`、全三规模 ScienceQA、探针迁移）✅ · Stage 6（ACL Main 论文交付包）✅ · Stage 7（ACL Main 模块化 LaTeX 初稿）✅ · Stage 8（审稿驱动 GPU 运行 + 非 Qwen 7B `OLMo-2` 四阶段外部复现 + P-Accept v4）✅ · Stage 9（五类后置纠偏范式、真金标准冷/预热/KL 敏感度 `RLCR` 与因果手术受控审计）✅ · Stage 10（`Trace-1×`/`Trace+k-Check` + P-Accept v5 **Strong Accept** + ARR 审稿三项全量 A100 升级与三项精准写作修缮 + **v8.0** 27 页零缺陷终稿与 Overleaf 打包验证）✅。`[verified: experiment_result/README.md、experiment_result/stages/stage9_mitigation_summary.json、experiment_result/stages/dualgate_mitigation_summary.json、paper/main.pdf]`
