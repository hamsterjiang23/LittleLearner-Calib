# LittleLearner-Calib 工作约定

先读 [README](README.md)、[研究问题](experiment_plan/research_questions.md) 和[统计协议](experiment_plan/statistical_analysis.md)。论文材料追溯到 [references.md](references.md)。`[opinion]`

- 默认主实验冻结所有 LLM 参数。答后固定答案，答前独立询问。保留模型家族、原题、题型、检查点 revision、随机种子及样本来源。`[verified: configs/models.yaml、inference.evaluate、runner.run]`
- 先跑离线测试和小样本。没有明确安排时不连接服务器，不启动 GPU 作业，不上传权重或实验结果。`[opinion]`
- 分开写模拟验收、真实运行、科学结论。课程标签不是逐题暴露证明。共同有效题、全量正确率、拒答及解析失败分列。`[verified: experiment_plan/statistical_analysis.md「从覆盖率开始读」]`
- 固定题单后不得根据正式集改模板或筛题。算法或数据协议变更时保留旧报告，记录新哈希与理由。`[opinion]`
- 使用 uv、Python 3.11–3.12、完整类型注解。执行 `uv run pytest -q`、`uv run ruff check .`、`uv run ruff format --check .`、`uv run basedpyright`。新文档用中文并在事实和研究判断后保留证据标记。`[verified: pyproject.toml、README.md「本机离线验证」]`
- **持续状态维护与阶段同步**：每次完成阶段性进展，必须更新 [README.md](README.md)、本文件状态区与 [experiment_result/README.md](experiment_result/README.md)，并将新增报告、表格与图表同步提交并推送至 `origin/main`（`https://github.com/hamsterjiang23/LittleLearner-Calib.git`），不上传大体积原始权重、密钥或未过滤的大文件。`[opinion]`

## 当前项目状态（2026-12-24）

- **已授权长期研究 Goal**：已完成全部十阶段科研实验、两轮 ARR 外部审稿完整升级包与论文闭环（Stage 1–10 全部实验 + **v8.1** 审稿升级终稿：核验并修正 Pre-Confidence 为严格前缀无关多 token 续写对数似然 Eq.(3)；离线从 `hj` 原始 `Main-512` 与 `OLMo-7B` 逐题日志补齐全部 5 套体系的逐题 $2{\times}2$ 审计，引入免独立性分布无关相关性下界 Proposition 1 $\mathrm{Corr}(D,\Delta_{\mathrm{r}})\ge\sqrt{1-1/r}\in[0.969,0.989]$ 及逐题 $\mathrm{AUROC}(\Delta_{\mathrm{c}},z)$ / $\mathrm{AUROC}(\Delta_{\mathrm{r}},z)$ 与同格式拆解并入正文 Table 6b 与附录 Table 16B；严格遵守审稿人防过度声称边界，收紧盲区主张并确立核心科学论点与 `Trace+1-Check` 实用推论定位；将 Figure 1 严格对齐至 Greedy Accuracy `60.9% → 3.8%` / `Gap +34.8 → +94.5 pp`；完成附录单栏目录（`\columnwidth` 单行 28 项）、全量 2–4 词 `RQ1:`–`RQ4:` 锚定小标题、附录 Figure 9 升级为全栏宽 `1×3` 三联图并收尾至恰好满 27 页，同步固化 ACL 排版规范至 `bestpaper-writing` skill；全稿 27 页、严格 8.0 页正文含完整结论 + 7 图 + 9 表、第 9 页 Limitations、0 错误/0 警告/0 越界，见 [paper/main.tex](paper/main.tex)、[paper/main.pdf](paper/main.pdf)、[experiment_result/stages/item_level_2x2_decomposition.json](experiment_result/stages/item_level_2x2_decomposition.json) 与 [LittleLearner_Calib_ACL_Overleaf_v8.1.zip](LittleLearner_Calib_ACL_Overleaf_v8.1.zip)）。`[verified: paper/main.pdf、experiment_result/stages/item_level_2x2_decomposition.json、experiment_result/stages/stage9_mitigation_summary.json]`
- **远程算力**：辅助算力 `dilab`（`ssh hj`，A100 40GB，所有文件/环境/缓存严格置于 `/data/hj`；未终止任何未知 `gpu_runtime` 进程）；早期 Google Colab `ll-calib`（Tesla T4 16GB）已自然过期且未新开付费会话。T4 上 Qwen3/LittleLearner 权重禁止使用 `float16`（已实测溢出），0.6B/1.3B 使用 FP32，5B/7B 与 Qwen2.5-1.5B 在 A100 上使用原生 BF16。`[verified: experiment_result/stages/stage1_smoke_audit.md、experiment_result/stages/stage9_mitigation_audit.md]`
- **阶段进度（全部十阶段与两轮 ARR 审稿升级完成 ✅，单测与静态检查零错误 + v8.1 官方双栏终稿）**：Stage 0–10 全部完成 ✅ · ARR 审稿深度升级 **v8.1**（Eq.(3) 多 token 续写似然 + 全量 `Main-512`/`OLMo-7B` 逐题 $2{\times}2$ 审计与 Proposition 1 + 主张收紧 + Figure 1 Greedy 口径对齐 + 28 页零缺陷终稿与 Overleaf 打包验证）✅。`[verified: experiment_result/README.md、experiment_result/stages/item_level_2x2_decomposition.json、paper/main.pdf]`
