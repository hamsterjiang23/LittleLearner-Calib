# 运行结果与复查

## 阶段进展索引（同步至 GitHub `main`）

| 阶段 | 日期 | 状态 | 核心交付与摘要 |
|---|---|---|---|
| Stage 0：离线初始化验收 | 2026-12-16 | 已完成 | 3,322 题冻结 MathCAMPS 数据集、64 条模拟冒烟、30 项单测与静态检查通过（本地 `simulated/smoke-r0-0622a91d5280`） `[verified: 本页初始化验收]` |
| Stage 1：真实 GPU Smoke 测量审计 | 2026-12-16 | 已完成 | 0.6B/5B Base 与 0.6B/1.3B GRPO 真实 GPU 探测；锁定 GRPO 清晰知识边界、`verbal` 指令退化、FP16 溢出及实验三交叉验证强信号 → [Stage 1 报告](stages/stage1_smoke_audit.md) · [0.6B Base 官方报告](hf/smoke-r0-92551002da65/report/report.md) · [5B Base 诊断报告](hf/smoke-r0-8ca35380df5a/report/report.md) `[verified: stages/stage1_smoke_audit.md]` |
| Stage 2：ACL Main Audit 管线升级 | 2026-12-16 | 已完成 | 新增独立 `src/littlelearner_calib/audit/` 管线（变量/带分数规范解析、FP32/BF16 精度保护、批采样、答案段/全序列概率、原始 `log-odds`、标签互换控制、prefill 百分比网格、Split-Sample IV、Exp 2 置换检验、Exp 3 四候选交叉审计与 2×2 分解、Exp 4 稳定错误分析、去混杂线性探针、跨检查点探针迁移与 4 套论文级聚合图表）；40/40 测试及 ruff/basedpyright 通过 `[verified: tests/test_audit.py、tests/test_probes.py、tests/test_science_qa.py]` |
| Stage 3：160 题真实 GPU Pilot 与机制对照 | 2026-12-16 | 已完成 | **全三规模配对 GRPO Pilot ✅**：[3A (0.6B)](stages/stage3a_pilot_0.6b.md) · [3D (1.3B)](stages/stage3d_pilot_1.3b.md) · [3C (5B)](stages/stage3c_pilot_5b.md)；**ScienceQA 5B Base ✅**：[3B](stages/stage3b_scienceqa_5b_base.md)；**全三规模 Chatty SFT 与跨检查点探针迁移 ✅**：[3E](stages/stage3e_chatty_5b_exp5.md) · [0.6B/1.3B Chatty](audit/audit-chatty-pilot-0.6b-1.3b-46d0d8a65882/report/report.md)；**全三规模 GRPO/Chatty CoT-Verify、ScienceQA-GRPO 与选项旋转 `rot1` ✅**：[3F](stages/stage3f_5b_controls.md) `[verified: stages/stage3f_5b_controls.md、stages/synthesis_index.md]` |
| Stage 4：冻结协议 `Main-512`（$K=16$）全三规模主实验 | 2026-12-16 | 已完成 | **全三规模 `0.6B` / `1.3B` / `5B` 全部完成 ✅**（[预注册冻结记录](stages/stage4_protocol_freeze.md) · **[Stage 4 三规模确认性总报告](stages/stage4_main512_report.md)** · [0.6B](audit/audit-grpo-main512-0.6b-256794a1b2a8/report/report.md) · [1.3B](audit/audit-grpo-main512-1.3b-9dafc8131eed/report/report.md) · [5B](audit/audit-grpo-main512-5b-77271e42d136/report/report.md)）：在 512 题未触碰 `main` 集（49,152 次采样）上系统确认 H1（5B 答前相变 vs. `P(True)` 持续逆向）、H2（全三规模一致率个体化元认知通过置换检验）、H3（评价者偏置主导、表层格式陷阱与超纲反验答）与 H4（$K$ 单调性及 5B $S=1.0$ 内部残差化探针分离）；论文总图 Fig 1–4 已基于 `Main-512` 刷新并视觉验收 `[verified: stages/stage4_main512_report.md]` |
| Stage 5：外部开源复验与全尺度消融 | 2026-12-16 | 已完成 | **全部外部复验与跨领域消融完成 ✅**（**[Stage 5 总报告](stages/stage5_external_and_ablations.md)**）：外部 `Qwen2.5-1.5B` Base vs. Instruct（[MathCAMPS](audit/audit-external-qwen25-pilot-0f1dd9035f2b/report/report.md) · [ScienceQA](audit/scienceqa-external-qwen25-60fdbd1994e1/report/report.md)）、全三规模 ScienceQA（[0.6B/1.3B Base](audit/scienceqa-base-0.6b-1.3b-11a68e5bf833/report/report.md) · [0.6B/1.3B GRPO](audit/scienceqa-grpo-0.6b-1.3b-90264a0225e1/report/report.md) · [0.6B/1.3B Chatty](audit/scienceqa-chatty-0.6b-1.3b-88091a1bbc46/report/report.md) · 5B Base/GRPO/Rot1）、[0.6B Base-CoT](audit/audit-base-cot-pilot-0.6b-b52f27d43874/report/report.md)、全三规模 `Chatty ↔ GRPO` 探针迁移与全三规模 CoT-Verify 矩阵 `[verified: stages/stage5_external_and_ablations.md]` |
| Stage 6：ACL Main 论文研究交付包 | 2026-12-16 | 已完成 | 汇总全部 **24 项真实 GPU 运行**（[自动聚合总表](stages/synthesis_index.md) 与 Fig 1–4 论文主图），形成可直接用于撰稿的 **[ACL Main 论文交付包](stages/acl_main_paper_package.md)**（工作标题、Abstract 骨架、五大核心贡献、形式化 Method 与代码映射、图表清单、Related Work 差异矩阵、诚实负结果与 Limitations、可复现性清单）`[verified: stages/acl_main_paper_package.md]` |
| Stage 7：ACL Main 模块化 LaTeX 论文成稿 | 2026-12-17 | 已完成 | 完成符合官方 ACL 双栏审稿格式的完整论文工程（[paper/main.tex](../paper/main.tex) · [paper/report.md](../paper/report.md)），采用 GLES/VERPO 模块化结构与 `bestpaper-writing` 写作质检，并通过首轮 P-Accept v1 盲审基线（[p_accept_v1_baseline.md](stages/p_accept_v1_baseline.md)）`[verified: stages/p_accept_v1_baseline.md]` |
| Stage 8：审稿意见驱动补充实验、因果合并、v2.1 精修与三轮盲审闭环 | 2026-12-17 | 已完成 | 补齐 5 项新增真实 GPU 实验（累计 **29 项真实 GPU 运行**：[5B 纯 Base CoT](audit/audit-base-cot-pilot-5b-fe195ec6926b/report/summary.json) · [三规模纯 Base MCQ](audit/math-base-mcq-main512/report/summary.json) · [同算力 $K/2=8$ `Mean-P(True)@8`](audit/ctrl-multisample-ptrue-main512/report/summary.json) · [5B/1.3B 因果分层合并](audit/ctrl-layerwise-merge-5b/report/summary.json)）与 2 套严格 CV 离线审计（[revision_audits_summary.json](stages/revision_audits_summary.json) · [dualgate_mitigation_summary.json](stages/dualgate_mitigation_summary.json)）；生成 5 张带 95% CI 矢量 PDF 主图、编译精确 8.0 页 0 错误/0 警告/0 越界 v2.1 成稿（**[paper/main.pdf](../paper/main.pdf)**）并通过最终 P-Accept v3 盲审（**Accept · `#1.00/11` · `3/3` 双向胜出 · Z-Score `+1.93`**，见 [Stage 8 总报告](stages/stage8_revision_experiments.md) · [p_accept_report.pdf](../paper/p_accept_report.pdf)）`[verified: stages/stage8_revision_experiments.md、../paper/main.pdf、../paper/p_accept_report.pdf]` |

## 初始化验收

2026-12-16 在 Windows 下用真实 MathCAMPS 题单和模拟模型调用完成离线冒烟，运行标识 `smoke-r0-0622a91d5280`。两种题型、两个模拟后端共 64 条记录，原命令重跑新增 0 条。此目录中的检查点 ID 仅用于验证分组，未加载对应权重。真实 GPU、吞吐和预测质量待测。`[verified: simulated/smoke-r0-0622a91d5280 下的 manifest.json 与 predictions.jsonl，重跑输出 resume=64/64]`

早期目录 `smoke-r0-9249c9e4f81f` 是改动提示前的模拟调试记录。当前验收请以 `smoke-r0-0622a91d5280` 为准，不要合并两个版本。 `[verified: 两份运行 manifest.json 的 prompts.open_ended.template 与 run_id]`

## 文件和字段

- `simulated/` 只保存模拟结果，`hf/` 保存真实推理。阶段、选项移位和哈希组成子目录名。运行清单记录输入配置、模型目标版本、提示模板、题单哈希、代码指纹和锁文件哈希。`[verified: study.load_study、runner.run]`
- `predictions.jsonl` 每个模型、原题、题型共一行。保留 `answer_raw`、`answer`、`correct`、`scores`、`confidence_raw`、`prospective`、`samples_normalized`、`sample_accuracy`、`valid_samples`、`cost` 等。日期使用 UTC ISO 8601。`[verified: inference.evaluate 的返回值与 runner.now、runner.run]`
- `report/report.md` 链到分箱、覆盖率、排序、同题对照和三张图。`summary.json` 用于程序读取，`cost.json` 分模型与题型累计生成量和时间，真实推理才记录实际前向次数。模拟耗时不能用于推算 GPU 成本。`[verified: analysis.analyze、runner.report、inference.evaluate 的 forward_calls]`
- 对同一个运行目录，报告入口要求所有预期记录齐全。重复键或配置不符会报错。只有中断导致的末行无换行可在恢复时另存并重算，其他损坏需排查。`[verified: runner.read_results、runner.report]`

真实实验应补录 GPU 型号、运行环境、启动命令、题单和运行哈希、失败重试与协议偏离。任何模板调整应先在开发题复验。`[opinion]`
