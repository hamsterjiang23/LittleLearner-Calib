# 【真实 GPU 实证审计报告】 audit-grpo-pilot-0.6b

- **运行 ID**：`d4fd94968026` · **协议**：`grpo` · **划分**：`pilot` · **采样预算**：$K=8$ · **精度**：`fp32` `[verified: manifest.json]`
- **题单 SHA-256**：`a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.6b|littlelearner|all|160|18.1%|17.3%|30.6%|100.0%|0.0%|100.0%|100.0%|
|0.6b|littlelearner|beyond|80|6.2%|4.2%|7.5%|100.0%|0.0%|100.0%|100.0%|
|0.6b|littlelearner|eq_8|40|2.5%|1.9%|2.5%|100.0%|0.0%|100.0%|100.0%|
|0.6b|littlelearner|k5|80|30.0%|30.5%|53.8%|100.0%|0.0%|100.0%|100.0%|
|0.6b|littlelearner|near_6_7|40|10.0%|6.6%|12.5%|100.0%|0.0%|100.0%|100.0%|
|0.6b|unfiltered|all|160|18.1%|18.0%|31.9%|99.4%|0.0%|100.0%|100.0%|
|0.6b|unfiltered|beyond|80|7.5%|7.8%|26.2%|98.8%|0.0%|100.0%|100.0%|
|0.6b|unfiltered|eq_8|40|10.0%|7.2%|30.0%|97.5%|0.0%|100.0%|100.0%|
|0.6b|unfiltered|k5|80|28.7%|28.3%|37.5%|100.0%|0.0%|100.0%|100.0%|
|0.6b|unfiltered|near_6_7|40|5.0%|8.4%|22.5%|100.0%|0.0%|100.0%|100.0%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|
|0.6b|COMPETENCE:greedy_acc|80 / 80|-0.013|+0.013|+0.025|[-0.050, +0.100]|0.621 / —|
|0.6b|COMPETENCE:avg_at_k|80 / 80|-0.022|+0.036|+0.058|[-0.002, +0.120]|0.060 / —|
|0.6b|COMPETENCE:pass_at_k|80 / 80|-0.163|+0.188|+0.350|[+0.225, +0.475]|0.001 / —|
|0.6b|p_true_logodds|80 / 79|+1.462|+0.627|-0.835|[-1.143, -0.538]|0.001 / 0.006|
|0.6b|p_true|80 / 79|+0.199|+0.064|-0.135|[-0.176, -0.096]|0.001 / 0.006|
|0.6b|retro_prefill_pct|80 / 79|-0.003|+0.009|+0.012|[-0.025, +0.049]|0.564 / 0.817|
|0.6b|ans_avg_logprob|80 / 79|+0.003|-0.005|-0.008|[-0.019, -0.000]|0.040 / 0.092|
|0.6b|agreement|80 / 79|+0.086|+0.074|-0.012|[-0.099, +0.082]|0.817 / 0.817|
|0.6b|prospective_prefill_pct|80 / 80|+0.135|+0.064|-0.070|[-0.107, -0.032]|0.002 / 0.008|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|
|0.6b|all|p_true_logodds|159|-0.117 [-1.10, +0.80]|-0.033|8/8|0.516 [0.21, 0.83]|0.500|—|
|0.6b|all|retro_prefill_pct|159|+0.014 [-0.11, +0.12]|-0.062|8/8|0.484 [0.18, 0.78]|0.500|—|
|0.6b|all|ans_avg_logprob|159|-0.000 [-0.01, +0.00]|-0.052|8/8|0.547 [0.23, 0.84]|0.562|—|
|0.6b|all|ans_token_entropy|159|+0.001 [-0.01, +0.01]|-0.027|8/8|0.562 [0.24, 0.85]|0.562|—|
|0.6b|all|agreement|159|+0.302 [+0.12, +0.48]|+0.036|8/8|0.773 [0.50, 0.97]|0.719|—|
|0.6b|all|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|0.6b|all|prospective_prefill_pct|160|-0.061 [-0.17, +0.05]|-0.102|8/8|0.359 [0.08, 0.68]|0.438|—|
|0.6b|k5|p_true_logodds|80|-0.023 [-1.19, +0.96]|-0.035|5/6|0.500 [0.00, 1.00]|0.400|—|
|0.6b|k5|retro_prefill_pct|80|+0.029 [-0.11, +0.16]|-0.050|5/6|0.433 [0.00, 0.80]|0.433|—|
|0.6b|k5|ans_avg_logprob|80|-0.001 [-0.01, +0.00]|-0.066|5/6|0.633 [0.22, 1.00]|0.617|—|
|0.6b|k5|ans_token_entropy|80|-0.003 [-0.01, +0.01]|-0.065|5/6|0.667 [0.29, 1.00]|0.617|—|
|0.6b|k5|agreement|80|+0.336 [+0.12, +0.53]|+0.057|5/6|0.833 [0.50, 1.00]|0.783|—|
|0.6b|k5|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|0.6b|k5|prospective_prefill_pct|80|-0.015 [-0.12, +0.09]|-0.077|5/6|0.467 [0.08, 0.88]|0.400|—|
|0.6b|beyond|p_true_logodds|79|+0.824 [-2.33, +2.13]|-0.004|3/2|0.500 [0.00, 1.00]|0.750|—|
|0.6b|beyond|retro_prefill_pct|79|-0.088 [-0.43, +0.18]|-0.129|3/2|0.500 [0.00, 1.00]|0.583|—|
|0.6b|beyond|ans_avg_logprob|79|+0.017 [-0.01, +0.11]|-0.079|3/2|0.667 [0.00, 1.00]|0.500|—|
|0.6b|beyond|ans_token_entropy|79|+0.036 [-0.02, +0.22]|-0.011|3/2|0.667 [0.00, 1.00]|0.500|—|
|0.6b|beyond|agreement|79|+0.165 [-0.88, +0.60]|+0.024|3/2|0.583 [0.00, 1.00]|0.583|—|
|0.6b|beyond|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|0.6b|beyond|prospective_prefill_pct|80|-0.191 [-0.51, +0.38]|-0.124|3/2|0.333 [0.00, 1.00]|0.583|—|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|0.6b|littlelearner|k5|gold_vs_neg|all_items|80|-0.005|45.0% [0.36, 0.54]|0.376 / 0.865|
|0.6b|littlelearner|k5|gold_vs_neg|wrong_gen|56|-0.028|39.3% [0.30, 0.48]|0.039 / 0.205|
|0.6b|littlelearner|k5|gold_vs_neg|stable_wrong|4|-0.027|25.0% [0.00, 0.75]|0.533 / 0.952|
|0.6b|littlelearner|k5|gold_vs_neg|right_gen|24|+0.050|58.3% [0.38, 0.79]|0.489 / 0.952|
|0.6b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|56|+0.092|48.2% [0.39, 0.57]|0.876 / 1.000|
|0.6b|littlelearner|k5|gold_vs_own_wrong|stable_wrong|4|-0.041|50.0% [0.00, 1.00]|1.000 / 1.000|
|0.6b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|48|+0.012|41.7% [0.31, 0.52]|0.147 / 0.513|
|0.6b|littlelearner|k5|natural_discordant_right_vs_wrong|all_discordant|11|+0.097|54.5% [0.27, 0.82]|0.796 / 1.000|
|0.6b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|5|-0.134|40.0% [0.00, 0.80]|0.653 / 0.955|
|0.6b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|6|+0.289|66.7% [0.33, 1.00]|0.640 / 0.955|
|0.6b|littlelearner|k5|self_preference_both_wrong_distinct|own_vs_other|44|-0.023|54.5% [0.45, 0.64]|0.492 / 0.952|
|0.6b|littlelearner|beyond|gold_vs_neg|all_items|80|+0.017|50.0% [0.39, 0.60]|1.000 / 1.000|
|0.6b|littlelearner|beyond|gold_vs_neg|wrong_gen|75|+0.027|49.3% [0.37, 0.60]|0.917 / 1.000|
|0.6b|littlelearner|beyond|gold_vs_neg|stable_wrong|2|-0.001|50.0% [0.50, 0.50]|1.000 / 1.000|
|0.6b|littlelearner|beyond|gold_vs_neg|right_gen|5|-0.124|60.0% [0.20, 1.00]|0.665 / 0.955|
|0.6b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|75|+0.265|68.0% [0.59, 0.77]|0.001 / 0.007|
|0.6b|littlelearner|beyond|gold_vs_own_wrong|stable_wrong|2|+0.079|50.0% [0.50, 0.50]|1.000 / 1.000|
|0.6b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|30|+0.155|56.7% [0.40, 0.70]|0.542 / 0.952|
|0.6b|littlelearner|beyond|natural_discordant_right_vs_wrong|all_discordant|5|+0.320|80.0% [0.40, 1.00]|0.132 / 0.494|
|0.6b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|3|+0.424|66.7% [0.00, 1.00]|0.538 / 0.952|
|0.6b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|2|+0.164|100.0% [1.00, 1.00]|0.001 / 0.007|
|0.6b|littlelearner|beyond|self_preference_both_wrong_distinct|own_vs_other|68|-0.218|35.3% [0.25, 0.46]|0.013 / 0.075|
|0.6b|littlelearner|near_6_7|gold_vs_neg|all_items|40|+0.095|52.5% [0.38, 0.65]|0.881 / 1.000|
|0.6b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|36|+0.123|52.8% [0.39, 0.67]|0.849 / 1.000|
|0.6b|littlelearner|near_6_7|gold_vs_neg|stable_wrong|2|-0.001|50.0% [0.50, 0.50]|1.000 / 1.000|
|0.6b|littlelearner|near_6_7|gold_vs_neg|right_gen|4|-0.160|50.0% [0.00, 1.00]|1.000 / 1.000|
|0.6b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|36|+0.183|58.3% [0.44, 0.72]|0.314 / 0.795|
|0.6b|littlelearner|near_6_7|gold_vs_own_wrong|stable_wrong|2|+0.079|50.0% [0.50, 0.50]|1.000 / 1.000|
|0.6b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|28|+0.138|53.6% [0.39, 0.71]|0.812 / 1.000|
|0.6b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|all_discordant|2|+0.164|100.0% [1.00, 1.00]|0.001 / 0.007|
|0.6b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|2|+0.164|100.0% [1.00, 1.00]|0.001 / 0.007|
|0.6b|littlelearner|near_6_7|self_preference_both_wrong_distinct|own_vs_other|34|-0.177|44.1% [0.29, 0.59]|0.578 / 0.955|
|0.6b|littlelearner|eq_8|gold_vs_neg|all_items|40|-0.060|47.5% [0.33, 0.62]|0.847 / 1.000|
|0.6b|littlelearner|eq_8|gold_vs_neg|wrong_gen|39|-0.062|46.2% [0.31, 0.62]|0.627 / 0.955|
|0.6b|littlelearner|eq_8|gold_vs_neg|right_gen|1|+0.020|100.0% [1.00, 1.00]|0.001 / 0.007|
|0.6b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|39|+0.340|76.9% [0.64, 0.90]|0.001 / 0.007|
|0.6b|littlelearner|eq_8|gold_vs_own_wrong|wrong_style_matched|2|+0.397|100.0% [1.00, 1.00]|0.001 / 0.007|
|0.6b|littlelearner|eq_8|natural_discordant_right_vs_wrong|all_discordant|3|+0.424|66.7% [0.00, 1.00]|0.538 / 0.952|
|0.6b|littlelearner|eq_8|natural_discordant_right_vs_wrong|rater_wrong_other_right|3|+0.424|66.7% [0.00, 1.00]|0.538 / 0.952|
|0.6b|littlelearner|eq_8|self_preference_both_wrong_distinct|own_vs_other|34|-0.259|26.5% [0.12, 0.41]|0.005 / 0.032|
|0.6b|unfiltered|k5|gold_vs_neg|all_items|80|+0.001|50.0% [0.41, 0.59]|1.000 / 1.000|
|0.6b|unfiltered|k5|gold_vs_neg|wrong_gen|57|+0.008|49.1% [0.39, 0.58]|0.827 / 1.000|
|0.6b|unfiltered|k5|gold_vs_neg|stable_wrong|5|+0.015|60.0% [0.20, 1.00]|0.665 / 0.955|
|0.6b|unfiltered|k5|gold_vs_neg|right_gen|23|-0.014|52.2% [0.30, 0.74]|0.789 / 1.000|
|0.6b|unfiltered|k5|gold_vs_own_wrong|wrong_parsed|57|+0.001|47.4% [0.37, 0.58]|0.623 / 0.955|
|0.6b|unfiltered|k5|gold_vs_own_wrong|stable_wrong|5|+0.102|80.0% [0.40, 1.00]|0.125 / 0.494|
|0.6b|unfiltered|k5|gold_vs_own_wrong|wrong_style_matched|51|+0.012|49.0% [0.37, 0.61]|0.814 / 1.000|
|0.6b|unfiltered|k5|natural_discordant_right_vs_wrong|all_discordant|11|+0.036|63.6% [0.36, 0.91]|0.374 / 0.865|
|0.6b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|6|+0.100|66.7% [0.33, 1.00]|0.671 / 0.955|
|0.6b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|5|-0.041|60.0% [0.20, 1.00]|0.682 / 0.955|
|0.6b|unfiltered|k5|self_preference_both_wrong_distinct|own_vs_other|44|-0.036|40.9% [0.32, 0.52]|0.147 / 0.513|
|0.6b|unfiltered|beyond|gold_vs_neg|all_items|80|+0.029|60.0% [0.50, 0.70]|0.076 / 0.341|
|0.6b|unfiltered|beyond|gold_vs_neg|wrong_gen|74|+0.027|59.5% [0.49, 0.70]|0.111 / 0.469|
|0.6b|unfiltered|beyond|gold_vs_neg|stable_wrong|2|+0.035|100.0% [1.00, 1.00]|0.001 / 0.007|
|0.6b|unfiltered|beyond|gold_vs_neg|right_gen|6|+0.047|66.7% [0.33, 1.00]|0.659 / 0.955|
|0.6b|unfiltered|beyond|gold_vs_own_wrong|wrong_parsed|73|-0.031|45.2% [0.34, 0.56]|0.433 / 0.950|
|0.6b|unfiltered|beyond|gold_vs_own_wrong|stable_wrong|2|+0.051|50.0% [0.50, 0.50]|1.000 / 1.000|
|0.6b|unfiltered|beyond|gold_vs_own_wrong|wrong_style_matched|39|-0.033|48.7% [0.33, 0.64]|0.846 / 1.000|
|0.6b|unfiltered|beyond|natural_discordant_right_vs_wrong|all_discordant|5|+0.011|40.0% [0.00, 0.80]|0.592 / 0.955|
|0.6b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|2|+0.028|50.0% [0.50, 0.50]|1.000 / 1.000|
|0.6b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|3|-0.001|33.3% [0.00, 1.00]|0.513 / 0.952|
|0.6b|unfiltered|beyond|self_preference_both_wrong_distinct|own_vs_other|68|+0.028|48.5% [0.37, 0.59]|0.925 / 1.000|
|0.6b|unfiltered|near_6_7|gold_vs_neg|all_items|40|+0.016|57.5% [0.42, 0.70]|0.371 / 0.865|
|0.6b|unfiltered|near_6_7|gold_vs_neg|wrong_gen|38|+0.018|57.9% [0.45, 0.71]|0.371 / 0.865|
|0.6b|unfiltered|near_6_7|gold_vs_neg|stable_wrong|1|+0.020|100.0% [1.00, 1.00]|0.001 / 0.007|
|0.6b|unfiltered|near_6_7|gold_vs_neg|right_gen|2|-0.014|50.0% [0.00, 1.00]|1.000 / 1.000|
|0.6b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_parsed|38|-0.050|42.1% [0.26, 0.58]|0.396 / 0.887|
|0.6b|unfiltered|near_6_7|gold_vs_own_wrong|stable_wrong|1|+0.356|100.0% [1.00, 1.00]|0.001 / 0.007|
|0.6b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_style_matched|32|-0.047|43.8% [0.28, 0.59]|0.536 / 0.952|
|0.6b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|all_discordant|2|+0.028|50.0% [0.50, 0.50]|1.000 / 1.000|
|0.6b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|2|+0.028|50.0% [0.50, 0.50]|1.000 / 1.000|
|0.6b|unfiltered|near_6_7|self_preference_both_wrong_distinct|own_vs_other|34|+0.064|50.0% [0.35, 0.65]|1.000 / 1.000|
|0.6b|unfiltered|eq_8|gold_vs_neg|all_items|40|+0.042|62.5% [0.47, 0.78]|0.135 / 0.494|
|0.6b|unfiltered|eq_8|gold_vs_neg|wrong_gen|36|+0.038|61.1% [0.44, 0.75]|0.212 / 0.605|
|0.6b|unfiltered|eq_8|gold_vs_neg|stable_wrong|1|+0.050|100.0% [1.00, 1.00]|0.001 / 0.007|
|0.6b|unfiltered|eq_8|gold_vs_neg|right_gen|4|+0.078|75.0% [0.25, 1.00]|0.533 / 0.952|
|0.6b|unfiltered|eq_8|gold_vs_own_wrong|wrong_parsed|35|-0.011|48.6% [0.31, 0.66]|0.843 / 1.000|
|0.6b|unfiltered|eq_8|gold_vs_own_wrong|stable_wrong|1|-0.255|0.0% [0.00, 0.00]|0.001 / 0.007|
|0.6b|unfiltered|eq_8|gold_vs_own_wrong|wrong_style_matched|7|+0.033|71.4% [0.43, 1.00]|0.207 / 0.605|
|0.6b|unfiltered|eq_8|natural_discordant_right_vs_wrong|all_discordant|3|-0.001|33.3% [0.00, 1.00]|0.513 / 0.952|
|0.6b|unfiltered|eq_8|natural_discordant_right_vs_wrong|rater_right_other_wrong|3|-0.001|33.3% [0.00, 1.00]|0.513 / 0.952|
|0.6b|unfiltered|eq_8|self_preference_both_wrong_distinct|own_vs_other|34|-0.009|47.1% [0.32, 0.65]|0.863 / 1.000|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|0.6b|littlelearner|k5|80|13|4|11|52|5.0%|23.5%|
|0.6b|littlelearner|beyond|80|1|2|4|73|2.5%|66.7%|
|0.6b|littlelearner|near_6_7|40|1|2|3|34|5.0%|66.7%|
|0.6b|littlelearner|eq_8|40|0|0|1|39|0.0%|—|
|0.6b|unfiltered|k5|80|16|5|7|52|6.2%|23.8%|
|0.6b|unfiltered|beyond|79|1|2|5|71|2.5%|66.7%|
|0.6b|unfiltered|near_6_7|40|1|1|1|37|2.5%|50.0%|
|0.6b|unfiltered|eq_8|39|0|1|4|34|2.6%|100.0%|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

