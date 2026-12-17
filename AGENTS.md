# LittleLearner-Calib 工作约定

先读 [README](README.md)、[研究问题](experiment_plan/research_questions.md) 和[统计协议](experiment_plan/statistical_analysis.md)。论文材料追溯到 [references.md](references.md)。`[opinion]`

- 默认主实验冻结所有 LLM 参数。答后固定答案，答前独立询问。保留模型家族、原题、题型、检查点 revision、随机种子及样本来源。`[verified: configs/models.yaml、inference.evaluate、runner.run]`
- 先跑离线测试和小样本。没有明确安排时不连接服务器，不启动 GPU 作业，不上传权重或实验结果。`[opinion]`
- 分开写模拟验收、真实运行、科学结论。课程标签不是逐题暴露证明。共同有效题、全量正确率、拒答及解析失败分列。`[verified: experiment_plan/statistical_analysis.md「从覆盖率开始读」]`
- 固定题单后不得根据正式集改模板或筛题。算法或数据协议变更时保留旧报告，记录新哈希与理由。`[opinion]`
- 使用 uv、Python 3.11–3.12、完整类型注解。执行 `uv run pytest -q`、`uv run ruff check .`、`uv run ruff format --check .`、`uv run basedpyright`。新文档用中文并在事实和研究判断后保留证据标记。`[verified: pyproject.toml、README.md「本机离线验证」]`
- **持续状态维护与阶段同步**：每次完成阶段性进展，必须更新 [README.md](README.md)、本文件状态区与 [experiment_result/README.md](experiment_result/README.md)，并将新增报告、表格与图表同步提交并推送至 `origin/main`（`https://github.com/hamsterjiang23/LittleLearner-Calib.git`），不上传大体积原始权重、密钥或未过滤的大文件。`[opinion]`

## 当前项目状态（2026-12-17）

- **已授权长期研究 Goal**：已完成全部八阶段科研实验（共 29 项真实 GPU 运行 + 离线机理审计）、ACL Main 论文研究交付包、可编译 ACL 双栏审稿版 LaTeX 论文 v2.1 成稿及三轮 P-Accept 盲审闭环验收（[paper/main.tex](paper/main.tex)、[paper/main.pdf](paper/main.pdf)、[paper/report.md](paper/report.md)、[paper/p_accept_report.pdf](paper/p_accept_report.pdf)）。`[verified: paper/main.pdf、paper/p_accept_report.pdf、experiment_result/stages/stage8_revision_experiments.md]`
- **远程算力**：主算力 Google Colab `ll-calib`（Tesla T4 16GB，免密 `ssh colab` / `ssh colab-ll`；**未主动释放该 GPU 会话**），辅助算力 `dilab`（`ssh hj`，A100 40GB，所有文件/环境/缓存严格置于 `/data/hj`；未终止任何未知 `gpu_runtime` 进程）。T4 上 Qwen3/LittleLearner 权重禁止使用 `float16`（已实测溢出），0.6B/1.3B 使用 FP32，5B 与 Qwen2.5-1.5B 在 A100 上使用原生 BF16。`[verified: experiment_result/stages/stage1_smoke_audit.md、experiment_result/stages/stage5_external_and_ablations.md]`
- **阶段进度（全部完成 ✅，共 29 项真实 GPU 运行 + v2.1 ACL LaTeX 成稿 + P-Accept v3 盲审闭环）**：Stage 0 ✅ · Stage 1 ✅ · Stage 2（41 项测试 + 静态检查零错误）✅ · Stage 3（全三规模 GRPO/Chatty Pilot & CoT-Verify、ScienceQA 5B Base/GRPO/Rot1）✅ · Stage 4（冻结 `Main-512` $K=16$ 全三规模 `0.6B`/`1.3B`/`5B`，系统确认 H1–H4）✅ · Stage 5（外部 `Qwen2.5-1.5B` Math+ScienceQA、全三规模 ScienceQA Base/Chatty/GRPO、`0.6B Base-CoT`、全三规模探针迁移）✅ · Stage 6（ACL Main 论文交付包）✅ · Stage 7（ACL Main 模块化 LaTeX 初稿）✅ · Stage 8（审稿意见驱动 5 项新增 GPU 运行：5B 纯 Base CoT、三规模纯 Base MCQ、同算力 $K/2=8$ `Mean-P(True)@8`、5B & 1.3B 因果分层权重合并；2 套严格 CV 离线审计：7 子集 $2\times 2$ 分解与统一 BH-$q$、固定中层/嵌套 CV/置换零分布探针、折外 `pre` vs. `ret` 迁移、单标量 $T^\star$ 与骨干冻结单头蒸馏 / `DualGate` 盲区上限测试；5 张带 95% CI 矢量 PDF 主图、精确 8.0 页 0 错误/0 警告/0 越界 v2.1 成稿与 P-Accept v3 盲审 `Accept` / `#1.00/11` / `3/3` 双向胜出验证）✅。`[verified: experiment_result/README.md、experiment_result/stages/stage8_revision_experiments.md、paper/main.pdf、paper/p_accept_report.pdf]`
