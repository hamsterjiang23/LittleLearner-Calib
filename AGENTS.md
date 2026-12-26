# LittleLearner-Calib 工作约定

先读 [README](README.md)、[研究问题](experiment_plan/research_questions.md) 和[统计协议](experiment_plan/statistical_analysis.md)。论文材料追溯到 [references.md](references.md)。`[opinion]`

- 默认主实验冻结所有 LLM 参数。答后固定答案，答前独立询问。保留模型家族、原题、题型、检查点 revision、随机种子及样本来源。`[verified: configs/models.yaml、inference.evaluate、runner.run]`
- 先跑离线测试和小样本。没有明确安排时不连接服务器，不启动 GPU 作业，不上传权重或实验结果。`[opinion]`
- 分开写模拟验收、真实运行、科学结论。课程标签不是逐题暴露证明。共同有效题、全量正确率、拒答及解析失败分列。`[verified: experiment_plan/statistical_analysis.md「从覆盖率开始读」]`
- 固定题单后不得根据正式集改模板或筛题。算法或数据协议变更时保留旧报告，记录新哈希与理由。`[opinion]`
- 使用 uv、Python 3.11–3.12、完整类型注解。执行 `uv run pytest -q`、`uv run ruff check .`、`uv run ruff format --check .`、`uv run basedpyright`。新文档用中文并在事实和研究判断后保留证据标记。`[verified: pyproject.toml、README.md「本机离线验证」]`
- **持续状态维护与阶段同步**：每次完成阶段性进展，必须更新 [README.md](README.md)、本文件状态区与 [experiment_result/README.md](experiment_result/README.md)，并将新增报告、表格与图表同步提交并推送至 `origin/main`（`https://github.com/hamsterjiang23/LittleLearner-Calib.git`），不上传大体积原始权重、密钥或未过滤的大文件。`[opinion]`

## 当前项目状态（2026-12-26）

- **已授权长期研究 Goal**：已完成全部十二阶段科研实验、两轮 ARR 审稿升级与 **v8.2 科学正确性深度核查与全量 GPU 复跑闭环**（针对逐题审计报告全部 P0/P1/P2 问题完成代码修复、50 项单元测试与全量 GPU/CPU 复算：早停 5B Pure-Base CoT `Main-512` 完整复跑 [audit-base-cot-main512-5b-v82-5e777e127048](experiment_result/audit/audit-base-cot-main512-5b-v82-5e777e127048/report/summary.json)；三规模统一 greedy `Con@8` 与 modal@8 消融；Armijo 阻尼牛顿 1D Platt 修复 `LL-5B` 数值发散（ECE `0.434→0.068`, AUC `0.395`）；零单题/零方差退化 `exp3_verification.csv` 与 `BH-q`；11 模型统一中性提示 `ScienceQA` 指令劫持（100% 数学 GRPO vs. 0% OLMo/Qwen2.5）与冻结正确条件真实 OR（[v82_neutral_sqa_hijack_and_or.json](experiment_result/stages/v82_neutral_sqa_hijack_and_or.json)）；补齐题面字符长度残差化的全部线性/GELU MLP/跨检查点探针（`5B LL 0.514 / Unf 0.628`）；同批同提示 $\gamma{=}0$ 因果引导对照（`Unf Base 59.5%→51.5%`）；以及严格分离 $y_{\mathrm{greedy}}$ 答后与 $\hat{p}$ 答前 Brier 目标的全部 4 组 5B `RLCR Cold / W-KL` A100 复跑与冻结配对个体化验证（[stage9_v82_rlcr_summary.json](experiment_result/stages/stage9_v82_rlcr_summary.json)）；全稿严格 27 页、8.0 页正文含完整结论 + 7 图（含矢量更新 `fig_overview.pdf`）+ 9 表、第 9 页 Limitations、第 12 页单栏附录目录、0 错误/0 警告/0 越界，见 [paper/main.tex](paper/main.tex)、[paper/main.pdf](paper/main.pdf) 与 [LittleLearner_Calib_ACL_Overleaf_v8.2.zip](LittleLearner_Calib_ACL_Overleaf_v8.2.zip)）。`[verified: paper/main.pdf、experiment_result/stages/stage9_v82_rlcr_summary.json、experiment_result/stages/v82_neutral_sqa_hijack_and_or.json]`
- **远程算力**：辅助算力 `dilab`（`ssh hj`，A100 40GB，所有文件/环境/缓存严格置于 `/data/hj`；未终止任何未知 `gpu_runtime` 进程）；早期 Google Colab `ll-calib`（Tesla T4 16GB）已自然过期且未新开付费会话。T4 上 Qwen3/LittleLearner 权重禁止使用 `float16`（已实测溢出），0.6B/1.3B 使用 FP32，5B/7B 与 Qwen2.5-1.5B 在 A100 上使用原生 BF16。`[verified: experiment_result/stages/stage1_smoke_audit.md、experiment_result/stages/stage9_mitigation_audit.md]`
- **阶段进度（全部十二阶段与 v8.2 科学正确性深度核查修复闭环完成 ✅，50 项单测与静态检查零错误 + v8.2 匿名 Overleaf 与独立非匿名 arXiv 27 页终稿双包验证）**：Stage 0–11 全部完成 ✅ · Stage 12 科学正确性修订 **v8.2**（Base CoT 早停全量复跑 + Greedy Con@8 统一 + Armijo 阻尼 Platt + 单题 Bootstrap 修复 + 11 模型中性 ScienceQA & 真实 OR + 题面长度探针残差化 + 同批 $\gamma{=}0$ 引导对照 + 分离目标 RLCR 4 组 A100 复跑 + 27 页零缺陷匿名/arXiv 双包洁净室验证）✅。`[verified: experiment_result/README.md、experiment_result/stages/stage9_v82_rlcr_summary.json、paper/main.pdf]`
