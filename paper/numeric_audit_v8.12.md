# v8.12 正文与附录数值核查

核查对象为提交 `9b3fee6` 的 [28 页匿名稿](https://github.com/hamsterjiang23/LittleLearner-Calib/blob/9b3fee6af48b3799798e8b3badd2a76fecf4c9c4/paper/main.pdf) 和 [匿名工程](../LittleLearner_Calib_ACL_Overleaf_v8.12.zip)。本轮只记录差异，未改论文或实验记录。[逐行数据](../experiment_result/stages/v812_numeric_audit.csv) 覆盖 26 张实验表的 348 行，计入重复出现的结果、区间端点、样本量和显著性数值。2,698 项中 2,687 项在显示精度容许的舍入范围内，11 项超出，分布在 8 行。正文、图和协议中的差异另列，不计入这 11 项。表 1、10 是文献比较，表 11 是符号表，表 12 的 21 个版本前缀单独核对。 `[verified: v812_numeric_audit.csv，configs/models.yaml，external-olmo2-7b/manifest.json]`

**最影响读法的是表 14B 的符号、表 20B 的年级范围和表 26 的零拒答记录。** 已核数值没有改变摘要关于 5B 模型选择、六个模型的排序增益及配对增益不确定的结论。 `[opinion: 依据下列逐项核查]`

## 先处理统计口径

| 位置 | 论文写法 | 核对结果与依据 |
|---|---|---|
| 第 17 页，表 14B，0.6B Base | 贪心准确率的跨年级差分为 +0.005，p = 0.626 | **应为 −0.025，p = 0.166**。小学 Unf−LL 为 0.025，超纲为 0，后者减前者为 −0.025。原值对应 Avg@8 的 +0.0046875、p = 0.625687。5B 行使用了贪心口径。 `[verified: audit-base-cot-pilot-0.6b-b52f27d43874/report/exp1_paired.csv 第 2–3 行]` |
| 第 17 页，表 14B，Rater 列 | 0.6B 为 99.3%，5B 为 100.1% | 两数都能查到，但前者取全部 142 道双边解析题，后者取 139 道分歧题。若全列采用双边解析题，5B 为 **98.2%，D = +1.45，n = 507**。0.6B 仅有 2 道分歧题。 `[verified: 两组 Base 的 exp3_decomposition.csv、exp2_discordant.csv，D 的 5B_Pure_Base_Main512_v82]` |
| 第 23 页，表 20B，Qwen Instruct | G8 行列出 0.957（+0.878） | **0.957 是 G8 AUROC，+0.878 是 6–8 年级合并后的斜率**，使用 64 道有效题。现有斜率表没有 G8 单独估计，不能由该行推得。 `[verified: Qwen 的 exp1_metrics.csv、exp2_split_iv.csv，stage5_external_and_ablations.md 第 23 行]` |
| 第 26 页，表 26，Unf‑1.3B FQ‑Epistemic | TA 0.0%，Sel. 0.000，P(True) AUROC 0.512 | **0.3%、+0.003、0.511**。316 道原答错题中拒答 1 次，TA = 1/316，年级内选择性为 0.00287356，AUROC 为 0.51149111。OR 仍为 0。 `[verified: S 及 audit/stage9-mitigations/unf_1.3b/phase_unwavering_fq_epistemic_summary.json 的 main512.all、within_grade]` |
| 正文 RQ2，表 16B，附录 E.4 | 同格式候选的中心化检验写作 p ≥ 0.072 | 0.072 来自以 0.5 为中心的常规检验。三个 GRPO 规模以条件零分布均值为中心时，p 为 **0.1449、0.4433、0.5247**，5B Base 为 0.2784。原不等式仍成立，但 0.072 不是该检验的最小值。两种检验均不显著。 `[verified: D 的 same_style.dc.p_perm 与 p_perm_centered、dc_same_format.p_centered]` |
| 第 23 页，图 9c，Unf‑5B R‑T | 柱高为 70.5%，标签为 70，表 29 为 70.0% | 预存追问首轮拒答为 141/200，同提示干预对照为 140/200。与负向干预比较时应使用后者。该图其他柱高与对应对照一致。 `[verified: fig5_lightweight_stage9.pdf 柱形坐标，S 的 unf_5b.rtuning_mix.fq_200.all、deep_mech_unf_5b.arditi_causal_refusal_tests]` |

## 按完整精度直接舍入

| 位置 | 原文 | 核对值 | 计算依据 |
|---|---|---|---|
| 正文 RQ1，第 30 行源文 | 小学最大差距 3.9，5B 超纲差距 19.5 个百分点 | **4.0、19.6** | 40.234375 − 36.2548828125 = 3.9794921875，35.7421875 − 16.1865234375 = 19.5556640625。0.6B 超纲的 4.8 正确。 `[verified: M 的 exp1_coverage.csv，Avg@16]` |
| 表 16A，0.6B，仅 LL 正确的 D | +1.33 | **+1.32** | 1.32468414。 `[verified: P，only_L_right]` |
| 表 16A，0.6B，超纲分歧题的评分者项 | +0.38 | **+0.37** | 0.37466237。 `[verified: P，beyond_discordant]` |
| 表 16A，1.3B，全部分歧题的评分者项 | +8.93 | **+8.92** | 8.9248147。 `[verified: P，discordant_only]` |
| 表 16A，5B，全部解析题的评分者项 | −2.85 | **−2.84** | −2.8449496。正文另报的 135 道分歧题为 −2.845089，写 −2.85 正确。 `[verified: P，all、discordant_only]` |
| 表 18，Unf‑5B GRPO，G8 +CoT | 64% | **63%**，或沿用表 5b 的 **63.5%** | 33/52 = 63.461538%。 `[verified: ctrl-cot-verify-grpo-5b-main512/report/summary.json]` |
| 表 23B，LL‑1.3B GRPO，校准前 ECE | 0.62 | **0.61**，或沿用表 20A 的 **0.615** | 0.61456642。 `[verified: P 的 audit3_mitigation.scienceqa_temp_scaling]` |

## 容易混淆的计数与图示

- **表 14A、19A、20A** 的错误题验答率或稳定错误率使用 Beyond 子集。表 14B 的 G8 验答则用全部 52 题，5B Unf 的 40.4% 不能与只看 32 道错题的 28.1% 互换。表 8 和表 26 的冻结 Unf‑5B 小学准确率 63.7% 来自干预重跑，表 13 的 63.3% 来自主实验。两组 5B 重跑各有 8/512 道贪心标签不同。 `[verified: MCQ、M、SciQA、B 的分组汇总，S 的 paper_audit.changed_greedy_labels]`
- **图 2** 的示例 (0.60 + 0)/2 = 0.30 正确。图中写作 Inverse perplexity，正文和代码用的是负平均预测熵的指数。若按生成序列的实际 token 对数似然计算逆困惑度，通常得到不同的值。 `[verified: fig/fig_overview.pdf，Appendix/Notation.tex 第 103–108 行，scripts/run_dualgate_mitigation.py 第 387–403 行]`
- **附录 D.1** 将辅助和外部实验概括为 1,000 次重采样。0.6B Base 开发集及 Qwen 数学实验的实际汇总均记录 2,000 次。主实验 2,000 次、5B Base 主评估 1,000 次、逐题追问区间 500 次均与各自记录相符。 `[verified: 对应 report/summary.json 的 bootstrap，scripts/recheck_paper.py]`
- **附录 E.1、E.8** 的 49,152 次随机生成和 3,072 条评分记录相符。评分记录按评分者和题目计数，按模型对和题目计则有 1,536 个位置。E.8 列举的十项确实合计 34，但还需说明运行的合并规则。5B Base 同时用了开发集和主评估，5B GRPO CoT 有开发集 48 题和主评估 512 题两个目录。仅凭目录数无法推定独立 GPU 作业数。 `[verified: M 的 n_cross_eval，audit/engine.py 第 1011 行，audit-base-cot-*、ctrl-cot-verify-* 的 manifest.json]`

## 复算范围与证据边界

- **数据核对**　9 组数学实验的 CSV 与 JSON 逐字段比对，共 9,656 行一致。三规模验答 530、540、545 行中，分别有 463、510、513 个有效 p 值，按规模重算 BH 校正与保存的 q 一致。用本地题单重建的训练并集为 600 题，与正式 512 题交集为零，200 道追问题全部来自正式集。 `[verified: report/summary.json 与对应 CSV，scripts/run_revision_audits.py 的 checked_verification，build_mitigation_splits]`
- **主要计算**　由分组数重算年级差分，检查评分者项与候选项之和、相关下界、图 1 的 34.8 与 94.5 个百分点，以及图 8 的 9 组增益、区间端点及 BH 校正。5B 的 Con@8 与平均 P(True)@8 仍为 0.853 和 0.449。六个单模型增益为 0.047–0.084，三组分歧题增益为 0.010、0.042、0.033，对应 q 为 0.627、0.162、0.162。 `[verified: M、CM、D、H、S 的 paper_audit.trace_vs_check]`
- **逐题复算**　11 个检查点各 120 道中性科学题的格式标志与报告一致。Cold、W-KL 共 4 组、2,400 条追问记录，按原题聚类、随机种子 42、500 次重采样，重算转移率及首轮和末轮正确率区间。冻结答对的科学题上，Cold 拒答 2/46、0/39，W-KL 为 34/46、0/39。 `[verified: v83_replay.json，compute_fq_metrics，S 的 fq_200]`
- **证据缺口**　没有三规模的原始生成和交叉评分日志，无法独立重跑全部 AUROC、置换检验和区间。正文与 E.7 所述 16 个抽样位置的 Trace+1 范围、表 22 的 OLMo 共同 36 题 Con@8 = 0.869、E.4 的平局计分变化上限，未找到足以复算的明细。图形核对包含已标数值和主要数据系列，不把图上读出的误差线当作独立统计证据。 `[verified: 仓库 audit 与 stages 目录，S 的 paper_audit.check_position = 1]`

### 逐行表的读法

[CSV](../experiment_result/stages/v812_numeric_audit.csv) 按源文件行号定位。每行数字按表中阅读顺序排列，百分数沿用百分制，差异索引从 1 开始。仅比较已显示的实验结果，不计模型名、表头、方法参数和缺测横线。误差不超过末位半单位视为相符，正好居中的数值允许两种舍入。一个数值在两张表中出现时分别核查。 `[verified: CSV 的项数、原文数值、核对值和差异序号列]`

| 代码 | 仓库位置 |
|---|---|
| M、B、Dev | [实验目录](../experiment_result/audit/) 下的 `audit-grpo-main512-*`、`audit-base-cot-main512-5b-v82-*`、各 `*-pilot-*` 的 report |
| MCQ、CM、CoT、Merge | 同目录下的 `math-base-mcq-main512`、`ctrl-multisample-ptrue-main512`、`ctrl-cot-verify-*`、`ctrl-layerwise-merge-*` |
| Qwen、SciQA、O | 同目录下的 `audit-external-qwen25-pilot-*`、`scienceqa-*`、`external-olmo2-7b` |
| D、P、H、S | [阶段汇总](../experiment_result/stages/) 下的 `item_level_2x2_decomposition.json`、`revision_audits_summary.json`、`dualgate_mitigation_summary.json`、`stage9_mitigation_summary.json` |
