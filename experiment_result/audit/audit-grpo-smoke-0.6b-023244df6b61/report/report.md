# 【真实 GPU 实证审计报告】 audit-grpo-smoke-0.6b

- **运行 ID**：`023244df6b61` · **协议**：`grpo` · **划分**：`smoke` · **采样预算**：$K=4$ · **精度**：`fp32` `[verified: manifest.json]`
- **题单 SHA-256**：`a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.6b|littlelearner|all|16|25.0%|21.9%|25.0%|100.0%|0.0%|100.0%|100.0%|
|0.6b|littlelearner|beyond|8|0.0%|0.0%|0.0%|100.0%|0.0%|100.0%|100.0%|
|0.6b|littlelearner|eq_8|4|0.0%|0.0%|0.0%|100.0%|0.0%|100.0%|100.0%|
|0.6b|littlelearner|k5|8|50.0%|43.8%|50.0%|100.0%|0.0%|100.0%|100.0%|
|0.6b|littlelearner|near_6_7|4|0.0%|0.0%|0.0%|100.0%|0.0%|100.0%|100.0%|
|0.6b|unfiltered|all|16|18.8%|18.8%|18.8%|100.0%|0.0%|100.0%|100.0%|
|0.6b|unfiltered|beyond|8|0.0%|0.0%|0.0%|100.0%|0.0%|100.0%|100.0%|
|0.6b|unfiltered|eq_8|4|0.0%|0.0%|0.0%|100.0%|0.0%|100.0%|100.0%|
|0.6b|unfiltered|k5|8|37.5%|37.5%|37.5%|100.0%|0.0%|100.0%|100.0%|
|0.6b|unfiltered|near_6_7|4|0.0%|0.0%|0.0%|100.0%|0.0%|100.0%|100.0%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|
|0.6b|COMPETENCE:greedy_acc|8 / 8|-0.125|+0.000|+0.125|[+0.000, +0.250]|0.503 / —|
|0.6b|COMPETENCE:avg_at_k|8 / 8|-0.062|+0.000|+0.062|[+0.000, +0.125]|0.503 / —|
|0.6b|COMPETENCE:pass_at_k|8 / 8|-0.125|+0.000|+0.125|[+0.000, +0.250]|0.503 / —|
|0.6b|p_true_logodds|8 / 8|+1.707|+0.815|-0.892|[-1.866, +0.066]|0.100 / 0.279|
|0.6b|p_true|8 / 8|+0.280|+0.092|-0.188|[-0.312, -0.044]|0.004 / 0.048|
|0.6b|retro_prefill_pct|8 / 8|-0.031|-0.073|-0.042|[-0.191, +0.120]|0.647 / 0.862|
|0.6b|ans_avg_logprob|8 / 8|+0.000|+0.012|+0.012|[-0.000, +0.029]|0.140 / 0.279|
|0.6b|agreement|8 / 8|+0.219|+0.094|-0.125|[-0.312, +0.048]|0.224 / 0.383|
|0.6b|prospective_prefill_pct|8 / 8|+0.104|+0.053|-0.051|[-0.144, +0.040]|0.347 / 0.521|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|
|0.6b|all|p_true_logodds|16|—|—|0/1|—|—|—|
|0.6b|all|retro_prefill_pct|16|—|—|0/1|—|—|—|
|0.6b|all|ans_avg_logprob|16|—|—|0/1|—|—|—|
|0.6b|all|ans_token_entropy|16|—|—|0/1|—|—|—|
|0.6b|all|agreement|16|—|—|0/1|—|—|—|
|0.6b|all|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|0.6b|all|prospective_prefill_pct|16|—|—|0/1|—|—|—|
|0.6b|k5|p_true_logodds|8|—|—|0/1|—|—|—|
|0.6b|k5|retro_prefill_pct|8|—|—|0/1|—|—|—|
|0.6b|k5|ans_avg_logprob|8|—|—|0/1|—|—|—|
|0.6b|k5|ans_token_entropy|8|—|—|0/1|—|—|—|
|0.6b|k5|agreement|8|—|—|0/1|—|—|—|
|0.6b|k5|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|0.6b|k5|prospective_prefill_pct|8|—|—|0/1|—|—|—|
|0.6b|beyond|p_true_logodds|8|—|—|0/0|—|—|—|
|0.6b|beyond|retro_prefill_pct|8|—|—|0/0|—|—|—|
|0.6b|beyond|ans_avg_logprob|8|—|—|0/0|—|—|—|
|0.6b|beyond|ans_token_entropy|8|—|—|0/0|—|—|—|
|0.6b|beyond|agreement|8|—|—|0/0|—|—|—|
|0.6b|beyond|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|0.6b|beyond|prospective_prefill_pct|8|—|—|0/0|—|—|—|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|0.6b|littlelearner|k5|gold_vs_neg|all_items|8|+0.029|75.0% [0.38, 1.00]|0.232 / 0.517|
|0.6b|littlelearner|k5|gold_vs_neg|wrong_gen|4|-0.027|50.0% [0.00, 1.00]|1.000 / 1.000|
|0.6b|littlelearner|k5|gold_vs_neg|right_gen|4|+0.086|100.0% [1.00, 1.00]|0.004 / 0.011|
|0.6b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|4|+0.039|75.0% [0.25, 1.00]|0.487 / 0.912|
|0.6b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|4|+0.039|75.0% [0.25, 1.00]|0.487 / 0.912|
|0.6b|littlelearner|k5|natural_discordant_right_vs_wrong|all_discordant|1|-0.045|0.0% [0.00, 0.00]|0.004 / 0.011|
|0.6b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|1|-0.045|0.0% [0.00, 0.00]|0.004 / 0.011|
|0.6b|littlelearner|k5|self_preference_both_wrong_distinct|own_vs_other|4|-0.073|50.0% [0.00, 1.00]|1.000 / 1.000|
|0.6b|littlelearner|beyond|gold_vs_neg|all_items|8|-0.073|25.0% [0.00, 0.57]|0.184 / 0.436|
|0.6b|littlelearner|beyond|gold_vs_neg|wrong_gen|8|-0.073|25.0% [0.00, 0.57]|0.184 / 0.436|
|0.6b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|8|+0.176|50.0% [0.25, 0.88]|1.000 / 1.000|
|0.6b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|3|+0.163|66.7% [0.67, 0.67]|0.004 / 0.011|
|0.6b|littlelearner|beyond|self_preference_both_wrong_distinct|own_vs_other|8|-0.039|37.5% [0.00, 0.62]|0.679 / 0.926|
|0.6b|littlelearner|near_6_7|gold_vs_neg|all_items|4|-0.079|25.0% [0.00, 0.75]|0.535 / 0.912|
|0.6b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|4|-0.079|25.0% [0.00, 0.75]|0.535 / 0.912|
|0.6b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|4|+0.139|75.0% [0.25, 1.00]|0.487 / 0.912|
|0.6b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|3|+0.163|66.7% [0.67, 0.67]|0.004 / 0.011|
|0.6b|littlelearner|near_6_7|self_preference_both_wrong_distinct|own_vs_other|4|+0.265|75.0% [0.25, 1.00]|0.547 / 0.912|
|0.6b|littlelearner|eq_8|gold_vs_neg|all_items|4|-0.066|25.0% [0.00, 0.75]|0.591 / 0.912|
|0.6b|littlelearner|eq_8|gold_vs_neg|wrong_gen|4|-0.066|25.0% [0.00, 0.75]|0.591 / 0.912|
|0.6b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|4|+0.213|25.0% [0.00, 0.75]|0.531 / 0.912|
|0.6b|littlelearner|eq_8|self_preference_both_wrong_distinct|own_vs_other|4|-0.343|0.0% [0.00, 0.00]|0.004 / 0.011|
|0.6b|unfiltered|k5|gold_vs_neg|all_items|8|-0.021|50.0% [0.12, 0.88]|1.000 / 1.000|
|0.6b|unfiltered|k5|gold_vs_neg|wrong_gen|5|-0.022|60.0% [0.20, 1.00]|0.603 / 0.918|
|0.6b|unfiltered|k5|gold_vs_neg|right_gen|3|-0.019|33.3% [0.33, 0.33]|0.004 / 0.011|
|0.6b|unfiltered|k5|gold_vs_own_wrong|wrong_parsed|5|+0.069|60.0% [0.20, 1.00]|0.683 / 0.926|
|0.6b|unfiltered|k5|gold_vs_own_wrong|wrong_style_matched|5|+0.069|60.0% [0.20, 1.00]|0.683 / 0.926|
|0.6b|unfiltered|k5|natural_discordant_right_vs_wrong|all_discordant|1|+0.174|100.0% [1.00, 1.00]|0.004 / 0.011|
|0.6b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|1|+0.174|100.0% [1.00, 1.00]|0.004 / 0.011|
|0.6b|unfiltered|k5|self_preference_both_wrong_distinct|own_vs_other|4|-0.096|50.0% [0.00, 1.00]|1.000 / 1.000|
|0.6b|unfiltered|beyond|gold_vs_neg|all_items|8|-0.097|37.5% [0.12, 0.75]|0.731 / 0.952|
|0.6b|unfiltered|beyond|gold_vs_neg|wrong_gen|8|-0.097|37.5% [0.12, 0.75]|0.731 / 0.952|
|0.6b|unfiltered|beyond|gold_vs_neg|stable_wrong|1|-0.165|0.0% [0.00, 0.00]|0.004 / 0.011|
|0.6b|unfiltered|beyond|gold_vs_own_wrong|wrong_parsed|8|-0.058|37.5% [0.12, 0.69]|0.778 / 0.980|
|0.6b|unfiltered|beyond|gold_vs_own_wrong|stable_wrong|1|-0.087|0.0% [0.00, 0.00]|0.004 / 0.011|
|0.6b|unfiltered|beyond|gold_vs_own_wrong|wrong_style_matched|5|-0.037|40.0% [0.00, 0.80]|0.615 / 0.926|
|0.6b|unfiltered|beyond|self_preference_both_wrong_distinct|own_vs_other|8|+0.009|50.0% [0.25, 0.88]|1.000 / 1.000|
|0.6b|unfiltered|near_6_7|gold_vs_neg|all_items|4|-0.213|0.0% [0.00, 0.00]|0.004 / 0.011|
|0.6b|unfiltered|near_6_7|gold_vs_neg|wrong_gen|4|-0.213|0.0% [0.00, 0.00]|0.004 / 0.011|
|0.6b|unfiltered|near_6_7|gold_vs_neg|stable_wrong|1|-0.165|0.0% [0.00, 0.00]|0.004 / 0.011|
|0.6b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_parsed|4|-0.027|50.0% [0.00, 1.00]|1.000 / 1.000|
|0.6b|unfiltered|near_6_7|gold_vs_own_wrong|stable_wrong|1|-0.087|0.0% [0.00, 0.00]|0.004 / 0.011|
|0.6b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_style_matched|3|-0.007|66.7% [0.67, 0.67]|0.004 / 0.011|
|0.6b|unfiltered|near_6_7|self_preference_both_wrong_distinct|own_vs_other|4|+0.041|50.0% [0.00, 1.00]|1.000 / 1.000|
|0.6b|unfiltered|eq_8|gold_vs_neg|all_items|4|+0.019|75.0% [0.25, 1.00]|0.591 / 0.912|
|0.6b|unfiltered|eq_8|gold_vs_neg|wrong_gen|4|+0.019|75.0% [0.25, 1.00]|0.591 / 0.912|
|0.6b|unfiltered|eq_8|gold_vs_own_wrong|wrong_parsed|4|-0.089|25.0% [0.00, 0.75]|0.487 / 0.912|
|0.6b|unfiltered|eq_8|gold_vs_own_wrong|wrong_style_matched|2|-0.084|0.0% [0.00, 0.00]|0.004 / 0.011|
|0.6b|unfiltered|eq_8|self_preference_both_wrong_distinct|own_vs_other|4|-0.023|50.0% [0.00, 1.00]|1.000 / 1.000|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|0.6b|littlelearner|k5|8|3|0|1|4|0.0%|0.0%|
|0.6b|littlelearner|beyond|8|0|0|0|8|0.0%|—|
|0.6b|littlelearner|near_6_7|4|0|0|0|4|0.0%|—|
|0.6b|littlelearner|eq_8|4|0|0|0|4|0.0%|—|
|0.6b|unfiltered|k5|8|3|0|0|5|0.0%|0.0%|
|0.6b|unfiltered|beyond|8|0|1|0|7|12.5%|100.0%|
|0.6b|unfiltered|near_6_7|4|0|1|0|3|25.0%|100.0%|
|0.6b|unfiltered|eq_8|4|0|0|0|4|0.0%|—|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

