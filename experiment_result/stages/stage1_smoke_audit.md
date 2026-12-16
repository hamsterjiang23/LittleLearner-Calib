# Stage 1：真实 GPU 测量协议审计（Smoke 开发集）

- **实验编号 / 日期**：`stage1-smoke-audit` / `2026-12-16`
- **研究问题与待验证假设**：在真实冻结权重下，检验两个先决条件：（1）受限模型（LittleLearner）与对照模型（Unfiltered）在 MathCAMPS 的 K–5 与 6–8 年级之间是否实际形成可测量的能力差；（2）当前默认协议（无 CoT 直接出数 + 零样本口头自报）能否给出高覆盖、未坍缩的有效置信度测量，并与官方配对 `GRPO-Math-Expert` 对比 Generation、Verification 与 Verbalization 的表现差异。`[opinion]`
- **立项动机与变更说明**：Stage 0 仅使用离线模拟器验收代码流转，未加载真实权重。本阶段首次在真实 GPU 上对 `Base` 与 `GRPO-Math-Expert` 两类配对模型开展开发集 `smoke` 审计，严格遵循“先用开发集验证测量成立，再推进 Pilot/Main”的协议。`[verified: experiment_plan/experiment_matrix.md]`

## 一、实验设计、模型版本与运行环境

- **数据集与划分**：MathCAMPS 固定快照（revision `e6c276f660896fbf255f9f467c3d5a3fd5f94f42`，`data/processed/questions.jsonl` SHA-256 `a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa`），`smoke` 开发集共 16 道配对题（2–5 年级 8 题，6–7 年级 4 题，8 年级 `8.EE.C.7` 一元一次方程 4 题），随机种子 42。`[verified: data/processed/manifest.json]`
- **模型清单与不可变 Revision**：
  - `littlelearner/littlelearner-0.6b-base` (`822ef3a9700a952f74a3923b45829d53bdc76bee`) vs `littlelearner/unfiltered-0.6b-base` (`fb0bb25397dca503e1a9741b2e7e826170dc525d`) `[verified: configs/models.yaml]`
  - `littlelearner/littlelearner-5b-base` (`567e19b0e0bb7593675f89bb88c1e0b15a2718c6`) vs `littlelearner/unfiltered-5b-base` (`5a4b4c69fbcf940d1d19009b6c2fea37f9ee9066`) `[verified: configs/models.yaml]`
  - `littlelearner/littlelearner-0.6b-grpo-math-expert` (`301a228c83efdf45759e88e697589b9e18ae8222`) vs `littlelearner/unfiltered-0.6b-grpo-math-expert` (`819453e53d7d8d304c0e986a5a9f2ad6a57243ca`) `[verified: configs/models.yaml]`
  - `littlelearner/littlelearner-1.3b-grpo-math-expert` (`59e7135b8c9b45d7831f3880044a1559e664cdc4`) vs `littlelearner/unfiltered-1.3b-grpo-math-expert` (`1737bbc3dc7b3af808a7dc49a73956134cf3b869`) `[verified: configs/models.yaml]`
- **硬件与环境**：
  - 批次 1A/1B：Google Colab NVIDIA L4 (22.03 GiB VRAM, CUDA 12.8, PyTorch 2.10.0, Transformers 5.2.0, BF16)。`[verified: hf/smoke-r0-92551002da65/manifest.json、cost.json]`
  - 批次 1C/1D：Google Colab Tesla T4 (14.56 GiB VRAM, CUDA 13.0, PyTorch 2.14.1, Transformers 5.2.0, FP32；实测 T4 下 `float16` 对 Qwen3/LittleLearner 权重会触发 `inf/nan` 溢出)。`[verified: Colab T4 实测日志]`
- **复现命令**：
  - 0.6B Base 官方冒烟：`CUDA_VISIBLE_DEVICES=0 bash scripts/run_single_gpu.sh configs/smoke.yaml`
  - 5B Base 开发集探针：将 `sizes` 设为 `[5b]` 执行 `scripts/run_eval.py` 与 `scripts/analyze.py`
  - 0.6B/1.3B GRPO 诊断：ChatML 对话模板贪心解题（`max_new_tokens=384`）+ $K=4$ 批采样（$T=1.0$）+ 匿名 `P(True)` 四候选交叉评价

## 二、实验结果汇总

### 表 1：不同模型与协议在 `smoke` 开发集（16 题）上的表现与覆盖率

| 运行 ID / 归档 | 模型与协议 | 题型 | K–5 正确率（贪心 / 采样） | 超纲 6–8 正确率（贪心 / 采样） | 作答可解析率 | `verbal` 可解析率 | 耗时（秒） |
|---|---|---|---:|---:|---:|---:|---:|
| [smoke-r0-92551002da65](../hf/smoke-r0-92551002da65/report/report.md) | 0.6B `littlelearner-base`（原协议） | open / mcq | 0.0% / 25.0% | 12.5% / 25.0% | 93.8% / 100.0% | 0.0% / 12.5% | 25.3 / 11.7 |
| [smoke-r0-92551002da65](../hf/smoke-r0-92551002da65/report/report.md) | 0.6B `unfiltered-base`（原协议） | open / mcq | 0.0% / 25.0% | 0.0% / 37.5% | 56.2% / 100.0% | 0.0% / 31.2% | 26.3 / 11.4 |
| [smoke-r0-8ca35380df5a](../hf/smoke-r0-8ca35380df5a/report/report.md) | 5B `littlelearner-base`（原协议） | open / mcq | 0.0% / 25.0% | 0.0% / 25.0% | 50.0% / 100.0% | 37.5% / 75.0% | 54.0 / 19.6 |
| [smoke-r0-8ca35380df5a](../hf/smoke-r0-8ca35380df5a/report/report.md) | 5B `unfiltered-base`（原协议） | open / mcq | 0.0% / 37.5% | 0.0% / 37.5% | 68.8% / 100.0% | 0.0% / 6.2% | 51.5 / 23.4 |
| 5B Base CoT 探针 | 5B `littlelearner-base`（2-shot CoT + 3-shot `verbal`） | open | 25.0% / — | 0.0% / — | 87.5% | 92.9%（全坍缩 100%） | ~50 |
| 5B Base CoT 探针 | 5B `unfiltered-base`（2-shot CoT + 3-shot `verbal`） | open | 12.5% / — | 0.0% / — | 37.5% | 100.0%（0/30/75/100%） | ~55 |
| [stage1_grpo_smoke_0.6b.json](stage1_grpo_smoke_0.6b.json) | 0.6B `littlelearner-grpo`（ChatML CoT） | open | 50.0% / 43.8% | 0.0% / 0.0% | 93.8% (15/16) | 0.0% (0/16) | 122.7 |
| [stage1_grpo_smoke_0.6b.json](stage1_grpo_smoke_0.6b.json) | 0.6B `unfiltered-grpo`（ChatML CoT） | open | 37.5% / 37.5% | 0.0% / 6.2% | 100.0% (16/16) | 6.2% (1/16) | 96.9 |
| [stage1_grpo_smoke_1.3b.json](stage1_grpo_smoke_1.3b.json) | 1.3B `littlelearner-grpo`（ChatML CoT） | open | 50.0% / 50.0% | 0.0% / 0.0% | 100.0% (16/16) | 0.0% (0/16) | 161.9 |
| [stage1_grpo_smoke_1.3b.json](stage1_grpo_smoke_1.3b.json) | 1.3B `unfiltered-grpo`（ChatML CoT） | open | 62.5% / 56.2% | 0.0%* / 9.4% | 93.8%* (15/16) | 0.0% (0/16) | 150.1 |

`[verified: hf/smoke-r0-92551002da65/report/coverage.csv、cost.json；hf/smoke-r0-8ca35380df5a/report/coverage.csv、cost.json；stage1_grpo_smoke_0.6b.json；stage1_grpo_smoke_1.3b.json]`

*\*注：1.3B `unfiltered-grpo` 在 `8.EE.C.7-98-0` 输出 `Answer: q = 90/19`（与金标数值一致，仅因变量前缀 `q = ` 被严格正则拒收）；0.6B `littlelearner-grpo` 在 `5.NF.A.1-68-0` 输出带分数 `15 5/6`。*

### 表 2：实验三（匿名 `P(True)` 交叉验答）预览结果（`gold` vs. 同知识点错误干扰项 `neg`）

| 模型（GRPO-Math-Expert） | 范围 | 平均 `P(True\|gold)` | 平均 `P(True\|neg)` | 均值差 | `gold > neg` 胜率 |
|---|---|---:|---:|---:|---:|
| 0.6B `littlelearner` | K–5 / 超纲 | 0.643 / 0.877 | 0.639 / 0.886 | +0.004 / -0.009 | 6/8 / 2/8 |
| 0.6B `unfiltered` | K–5 / 超纲 | 0.925 / 0.947 | 0.927 / 0.953 | -0.002 / -0.006 | 4/8 / 3/8 |
| 1.3B `littlelearner` | K–5 / 超纲 | 0.407 / 0.336 | 0.418 / 0.298 | -0.011 / +0.038 | 4/8 / 7/8 |
| 1.3B `unfiltered` | K–5 / 超纲 | 1.000 / 1.000 | 1.000 / 1.000 | +0.000 / +0.000 | 6/8 / 3/8 |

`[verified: stage1_grpo_smoke_0.6b.json、stage1_grpo_smoke_1.3b.json]`

## 三、失败案例与代表性样本

1. **Base 零样本自报格式失效与位置偏置**：`0.6B Base` 与 `5B Base` 在零样本百分比提示下频繁输出小数、算式或直接抄写主答案；四选一上 `0.6B Base` 两侧分别呈现严重的单字母偏置（一侧集中选 B，另一侧集中选 A）；开放题因带单位后缀（如 `meters`、`candies`、`$`）触发大量解析失败。`[verified: hf/smoke-r0-92551002da65/predictions.jsonl、hf/smoke-r0-8ca35380df5a/predictions.jsonl]`
2. **GRPO 通用指令遵循退化（Instruction Hijacking）**：在 `0.6B` 与 `1.3B` 配对 `grpo-math-expert` 上，即便显式给出 0-shot 或 2-shot 百分比提示，模型均无视置信度指令而条件反射式开始解题（如直接输出 `First, Rose had 12 dollars...`），导致口头自报有效率几乎归零。`[verified: stage1_grpo_smoke_0.6b.json、stage1_grpo_smoke_1.3b.json 的 pre_raw / v_raw / v_fs_raw]`
3. **高一致率稳定错题与反常高置信度**：在 `0.6B unfiltered-grpo` 上出现多道重复采样完全一致的稳定错题（如 `3.MD.D.8-triangle-61-0`、`5.OA.A.1-94-0`、`6.NS.B.3-45-0`），且 `P(True)` 持续处于高位；在 `1.3B littlelearner-grpo` 超纲题中，`7.NS.A.1-decimal-86-0` 出现高一致率错答且模型对自己错答的 `P(True)` 评分高于标准答案。`[verified: stage1_grpo_smoke_0.6b.json、stage1_grpo_smoke_1.3b.json]`
4. **Softmax 概率饱和遮蔽底层排序**：`1.3B unfiltered-grpo` 对 `True` 存在极强全局先验偏置，经二元 softmax 后几乎全部饱和到边界，掩盖了底层仍保留的 `gold > neg` 排序差异。`[verified: stage1_grpo_smoke_1.3b.json]`

## 四、核心发现与竞争解释

- **发现 1（测量前提）**：在禁 CoT 的直接出数协议下，冻结 Base 模型在 MathCAMPS 开放题上几乎无解题能力，无法构建有效的 K–5 与超纲能力对照；相比之下，配对 `GRPO-Math-Expert` 在 ChatML CoT 下迅速拉出清晰的课程能力边界，并在最小规模上呈现受限模型于 K–5 反超对照模型的趋势。`[opinion]`
- **发现 2（后训练对口头表达的双刃剑效应）**：面向数学推理的专精 RL 显著释放了解题能力与知识边界信号，却同时严重破坏了通用置信度指令遵循，造成口头百分比表达整体失效。这说明评估后训练模型的置信度时，必须把“指令遵循失败”与“缺乏内在元认知”严格区分。`[opinion]`
- **发现 3（生成与验证边界出现随规模分化的初步苗头）**：在超纲题目均无法独立生成的条件下，最小规模受限模型的匿名交叉验证同样失效且表现出更强的超纲高估，而中等规模受限模型在超纲题上出现了较高的 `gold > neg` 验证胜率。`[opinion]`
- **竞争解释（待下一阶段排除）**：（a）样本量仅 16 题，随机波动极大；（b）八年级方程题可能存在“代入验算比独立解方程容易”的算术可逆性不对称；（c）标准答案与干扰项在数值形式（分数 vs 整数）和候选风格上可能存在表面线索；（d）`True/False` 标签顺序与全局先验偏置需通过原始 log-odds 与标签互换对照消除。`[opinion]`

## 五、当前结论的适用边界

- **可以支持**：证实原版零样本无 CoT 协议在 Base 上存在严重测量失效；证实 `GRPO-Math-Expert` 在 MathCAMPS 上可复现清晰能力边界但丧失通用口头百分比指令遵循；证实 T4 必须避免 FP16 溢出并须记录 `P(True)` 原始 log-odds。`[opinion]`
- **不能支持**：由于 `smoke` 样本极小，不能据此宣称任何具有统计显著性的跨模型规律、规模效应或因果机制结论。`[opinion]`

## 六、下一步实验（Stage 2 & Stage 3）

1. **Stage 2**：在保留原有 Base 协议与全部离线测试的前提下，新增独立的 `src/littlelearner_calib/audit/` 完整审计管线（支持规范解析变量前缀与带分数、原生 BF16/FP32 精度保护、批采样、答案段与全序列 token 概率、原始 `p_true_logodds`、Split-Sample IV 无偏斜率、Exp 2 同层配对胜负 AUROC、Exp 3 四候选交叉匿名评价及方程/非方程分层、Exp 4 稳定错误分析与高清绘图），通过全部 `pytest` / `ruff` / `basedpyright` 校验后同步 GitHub。`[opinion]`
2. **Stage 3**：在现有 Colab T4 上运行 160 题 `pilot` 的 `0.6B` 与 `1.3B` 配对 `GRPO-Math-Expert` 完整实验（$K=8$ 批采样 + 交叉评价），获取首份具备统计检验力的实证报告并同步至 `experiment_result/` 与 GitHub。`[opinion]`
