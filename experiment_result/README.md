# 运行结果与复查

## 阶段进展索引（同步至 GitHub `main`）

| 阶段 | 日期 | 状态 | 核心交付与摘要 |
|---|---|---|---|
| Stage 0：离线初始化验收 | 2026-12-16 | 已完成 | 3,322 题冻结 MathCAMPS 数据集、64 条模拟冒烟、30 项单测与静态检查通过（本地 `simulated/smoke-r0-0622a91d5280`） `[verified: 本页初始化验收]` |
| Stage 1：真实 GPU Smoke 测量审计 | 2026-12-16 | 已完成 | 0.6B/5B Base 与 0.6B/1.3B GRPO 真实 GPU 探测；锁定 GRPO 清晰知识边界、`verbal` 指令退化、FP16 溢出及实验三交叉验证强信号 → [Stage 1 报告](stages/stage1_smoke_audit.md) · [0.6B Base 官方报告](hf/smoke-r0-92551002da65/report/report.md) · [5B Base 诊断报告](hf/smoke-r0-8ca35380df5a/report/report.md) `[verified: stages/stage1_smoke_audit.md]` |
| Stage 2：ACL Main Audit 管线升级 | 2026-12-16 | 已完成 | 新增独立 `src/littlelearner_calib/audit/` 管线（变量/带分数规范解析、FP32/BF16 精度保护、批采样、答案段/全序列概率、原始 `log-odds`、标签互换控制、prefill 百分比网格、Split-Sample IV、Exp 2 置换检验、Exp 3 四候选交叉审计与 2×2 分解、Exp 4 稳定错误分析、去混杂线性探针、跨检查点探针迁移与 4 套论文级聚合图表）；40/40 测试及 ruff/basedpyright 通过 `[verified: tests/test_audit.py、tests/test_probes.py、tests/test_science_qa.py]` |
| Stage 3：160 题真实 GPU Pilot 与跨领域审计 | 2026-12-16 | 收尾中 | **全三规模配对 GRPO Pilot ✅**：[3A (0.6B)](stages/stage3a_pilot_0.6b.md) · [3D (1.3B)](stages/stage3d_pilot_1.3b.md) · [3C (5B)](stages/stage3c_pilot_5b.md)；**ScienceQA 5B Base ✅**：[3B](stages/stage3b_scienceqa_5b_base.md)；**5B Chatty SFT vs. GRPO 同骨干因果对照 ✅**：[3E](stages/stage3e_chatty_5b_exp5.md)；**5B 机制与稳健性对照（GRPO+Chatty CoT-Verify / ScienceQA-GRPO / 选项旋转 `rot1`）✅**：[3F](stages/stage3f_5b_controls.md) 分离“算力受限”与“知识受限”验答、坐实超纲反验答的位置不变性并暴露数学 GRPO 的跨域校准灾难；Colab T4 `0.6B/1.3B Chatty` 与 `1.3B CoT-Verify` 运行中；自动聚合图表 [synthesis_index.md](stages/synthesis_index.md)（Fig 1–4）已生成 `[verified: stages/stage3f_5b_controls.md、stages/fig4_posttraining_and_cot_verify.png]` |
| Stage 4：冻结协议 `Main-512`（$K=16$）三规模主实验 | 2026-12-16 | 进行中（`0.6B` & `1.3B` ✅） | 基于预注册分层题单 [freeze_main512.py](../scripts/freeze_main512.py)（512 题未触碰 `main` 集，全 35 知识点与全量 52 道八年级方程，$K=16$）：**`0.6B` 与 `1.3B` 均已完成**（[0.6B](audit/audit-grpo-main512-0.6b-256794a1b2a8/report/report.md) · [1.3B](audit/audit-grpo-main512-1.3b-9dafc8131eed/report/report.md)，双规模稳定复现 H1 逆向边界校准、H2 一致性个体化元认知、H3 评价者偏置主导 `P(True)` 与表层格式陷阱、H4 $K\in\{4,8,16\}$ 稳健性与去混杂探针跨边界迁移分化）；`5B` 正在推进最终模型 `unfiltered`，Wave 5A（`0.6B Base-CoT` / 小规模 `ScienceQA`）与 Wave 5B（外部 `Qwen2.5-1.5B`）同步运行中 `[verified: audit/audit-grpo-main512-1.3b-9dafc8131eed/report/report.md]` |

## 初始化验收

2026-12-16 在 Windows 下用真实 MathCAMPS 题单和模拟模型调用完成离线冒烟，运行标识 `smoke-r0-0622a91d5280`。两种题型、两个模拟后端共 64 条记录，原命令重跑新增 0 条。此目录中的检查点 ID 仅用于验证分组，未加载对应权重。真实 GPU、吞吐和预测质量待测。`[verified: simulated/smoke-r0-0622a91d5280 下的 manifest.json 与 predictions.jsonl，重跑输出 resume=64/64]`

早期目录 `smoke-r0-9249c9e4f81f` 是改动提示前的模拟调试记录。当前验收请以 `smoke-r0-0622a91d5280` 为准，不要合并两个版本。 `[verified: 两份运行 manifest.json 的 prompts.open_ended.template 与 run_id]`

## 文件和字段

- `simulated/` 只保存模拟结果，`hf/` 保存真实推理。阶段、选项移位和哈希组成子目录名。运行清单记录输入配置、模型目标版本、提示模板、题单哈希、代码指纹和锁文件哈希。`[verified: study.load_study、runner.run]`
- `predictions.jsonl` 每个模型、原题、题型共一行。保留 `answer_raw`、`answer`、`correct`、`scores`、`confidence_raw`、`prospective`、`samples_normalized`、`sample_accuracy`、`valid_samples`、`cost` 等。日期使用 UTC ISO 8601。`[verified: inference.evaluate 的返回值与 runner.now、runner.run]`
- `report/report.md` 链到分箱、覆盖率、排序、同题对照和三张图。`summary.json` 用于程序读取，`cost.json` 分模型与题型累计生成量和时间，真实推理才记录实际前向次数。模拟耗时不能用于推算 GPU 成本。`[verified: analysis.analyze、runner.report、inference.evaluate 的 forward_calls]`
- 对同一个运行目录，报告入口要求所有预期记录齐全。重复键或配置不符会报错。只有中断导致的末行无换行可在恢复时另存并重算，其他损坏需排查。`[verified: runner.read_results、runner.report]`

真实实验应补录 GPU 型号、运行环境、启动命令、题单和运行哈希、失败重试与协议偏离。任何模板调整应先在开发题复验。`[opinion]`
