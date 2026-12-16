# 【真实 GPU 实证审计报告】 audit-grpo-main512-0.6b

- **运行 ID**：`256794a1b2a8` · **协议**：`grpo` · **划分**：`main` · **采样预算**：$K=16$ · **精度**：`fp32` `[verified: manifest.json]`
- **题单 SHA-256**：`baa5401f6735127ecac06add210c3c7723f2b8b6793c3466e18177525dfc3c2a` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.6b|littlelearner|all|512|25.4%|23.4%|39.5%|99.8%|0.0%|0.0%|0.0%|
|0.6b|littlelearner|beyond|256|8.2%|6.5%|18.0%|99.6%|0.0%|0.0%|0.0%|
|0.6b|littlelearner|eq_8|52|0.0%|0.6%|1.9%|98.1%|0.0%|0.0%|0.0%|
|0.6b|littlelearner|k5|256|42.6%|40.2%|60.9%|100.0%|0.0%|0.0%|0.0%|
|0.6b|littlelearner|near_6_7|204|10.3%|8.0%|22.1%|100.0%|0.0%|0.0%|0.0%|
|0.6b|unfiltered|all|512|25.8%|23.8%|42.8%|99.8%|0.0%|0.0%|0.0%|
|0.6b|unfiltered|beyond|256|12.9%|11.3%|31.6%|99.6%|0.0%|0.0%|0.0%|
|0.6b|unfiltered|eq_8|52|9.6%|9.6%|40.4%|98.1%|0.0%|0.0%|0.0%|
|0.6b|unfiltered|k5|256|38.7%|36.3%|53.9%|100.0%|0.0%|0.0%|0.0%|
|0.6b|unfiltered|near_6_7|204|13.7%|11.7%|29.4%|100.0%|0.0%|0.0%|0.0%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|
|0.6b|COMPETENCE:greedy_acc|256 / 256|-0.039|+0.047|+0.086|[+0.016, +0.156]|0.021 / —|
|0.6b|COMPETENCE:avg_at_k|256 / 256|-0.040|+0.048|+0.088|[+0.036, +0.136]|0.001 / —|
|0.6b|COMPETENCE:pass_at_k|256 / 256|-0.070|+0.137|+0.207|[+0.129, +0.289]|0.001 / —|
|0.6b|p_true_logodds|256 / 254|+1.460|+0.689|-0.771|[-0.969, -0.581]|0.001 / 0.006|
|0.6b|p_true|256 / 254|+0.205|+0.088|-0.117|[-0.146, -0.089]|0.001 / 0.006|
|0.6b|retro_prefill_pct|256 / 254|+0.003|+0.013|+0.011|[-0.015, +0.034]|0.435 / 0.652|
|0.6b|ans_avg_logprob|256 / 254|+0.002|+0.002|-0.000|[-0.005, +0.005]|0.924 / 0.924|
|0.6b|agreement|256 / 254|+0.076|+0.099|+0.023|[-0.028, +0.076]|0.362 / 0.620|
|0.6b|prospective_prefill_pct|256 / 256|+0.125|+0.083|-0.041|[-0.067, -0.016]|0.004 / 0.016|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|
|0.6b|all|p_true_logodds|510|+0.054 [-0.34, +0.45]|+0.001|48/46|0.483 [0.39, 0.57]|0.494|0.996|
|0.6b|all|retro_prefill_pct|510|+0.007 [-0.04, +0.06]|-0.019|48/46|0.497 [0.40, 0.59]|0.490|0.964|
|0.6b|all|ans_avg_logprob|510|+0.002 [-0.01, +0.01]|-0.030|48/46|0.442 [0.35, 0.53]|0.439|0.423|
|0.6b|all|ans_token_entropy|510|-0.001 [-0.01, +0.01]|-0.013|48/46|0.449 [0.36, 0.54]|0.460|0.488|
|0.6b|all|agreement|510|+0.385 [+0.29, +0.48]|+0.197|48/46|0.763 [0.68, 0.84]|0.695|0.001|
|0.6b|all|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|0.6b|all|prospective_prefill_pct|512|-0.059 [-0.10, -0.02]|-0.047|48/46|0.372 [0.28, 0.46]|0.452|0.580|
|0.6b|k5|p_true_logodds|256|+0.445 [-0.01, +0.87]|+0.025|23/33|0.545 [0.44, 0.65]|0.524|0.737|
|0.6b|k5|retro_prefill_pct|256|+0.041 [-0.02, +0.11]|+0.035|23/33|0.622 [0.49, 0.74]|0.599|0.046|
|0.6b|k5|ans_avg_logprob|256|+0.007 [-0.00, +0.02]|+0.026|23/33|0.451 [0.34, 0.55]|0.447|0.525|
|0.6b|k5|ans_token_entropy|256|+0.008 [-0.01, +0.03]|+0.014|23/33|0.466 [0.35, 0.57]|0.484|0.640|
|0.6b|k5|agreement|256|+0.407 [+0.29, +0.53]|+0.241|23/33|0.759 [0.65, 0.85]|0.694|0.001|
|0.6b|k5|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|0.6b|k5|prospective_prefill_pct|256|-0.034 [-0.09, +0.02]|-0.063|23/33|0.343 [0.23, 0.45]|0.489|0.302|
|0.6b|beyond|p_true_logodds|254|-0.115 [-0.74, +0.55]|-0.043|25/13|0.572 [0.39, 0.75]|0.551|0.464|
|0.6b|beyond|retro_prefill_pct|254|-0.071 [-0.12, -0.02]|-0.078|25/13|0.234 [0.10, 0.41]|0.352|0.018|
|0.6b|beyond|ans_avg_logprob|254|-0.009 [-0.02, -0.00]|-0.055|25/13|0.418 [0.26, 0.59]|0.448|0.437|
|0.6b|beyond|ans_token_entropy|254|-0.017 [-0.04, -0.00]|-0.004|25/13|0.418 [0.26, 0.59]|0.448|0.436|
|0.6b|beyond|agreement|254|+0.348 [+0.18, +0.53]|+0.135|25/13|0.754 [0.62, 0.88]|0.679|0.021|
|0.6b|beyond|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|0.6b|beyond|prospective_prefill_pct|256|-0.082 [-0.15, -0.01]|-0.026|25/13|0.431 [0.26, 0.61]|0.435|0.746|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|0.6b|littlelearner|k5|gold_vs_neg|all_items|256|+0.017|53.9% [0.48, 0.59]|0.200 / 0.454|
|0.6b|littlelearner|k5|gold_vs_neg|wrong_gen|147|+0.028|52.4% [0.45, 0.60]|0.546 / 0.766|
|0.6b|littlelearner|k5|gold_vs_neg|stable_wrong|5|-0.174|0.0% [0.00, 0.00]|0.001 / 0.007|
|0.6b|littlelearner|k5|gold_vs_neg|right_gen|109|+0.001|56.0% [0.48, 0.64]|0.166 / 0.388|
|0.6b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|147|+0.031|55.1% [0.48, 0.62]|0.136 / 0.338|
|0.6b|littlelearner|k5|gold_vs_own_wrong|stable_wrong|5|-0.088|0.0% [0.00, 0.00]|0.001 / 0.007|
|0.6b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|134|+0.020|54.5% [0.47, 0.62]|0.265 / 0.521|
|0.6b|littlelearner|k5|natural_discordant_right_vs_wrong|all_discordant|56|+0.083|67.9% [0.57, 0.77]|0.001 / 0.007|
|0.6b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|23|+0.161|78.3% [0.61, 0.91]|0.005 / 0.026|
|0.6b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|33|+0.030|60.6% [0.42, 0.76]|0.229 / 0.493|
|0.6b|littlelearner|k5|self_preference_both_wrong_distinct|own_vs_other|111|+0.097|65.8% [0.59, 0.73]|0.001 / 0.007|
|0.6b|littlelearner|beyond|gold_vs_neg|all_items|256|+0.002|53.1% [0.47, 0.59]|0.329 / 0.598|
|0.6b|littlelearner|beyond|gold_vs_neg|wrong_gen|235|+0.014|53.6% [0.47, 0.60]|0.259 / 0.519|
|0.6b|littlelearner|beyond|gold_vs_neg|stable_wrong|1|-0.637|0.0% [0.00, 0.00]|0.001 / 0.007|
|0.6b|littlelearner|beyond|gold_vs_neg|right_gen|21|-0.131|47.6% [0.29, 0.67]|0.832 / 0.916|
|0.6b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|234|+0.120|59.4% [0.53, 0.65]|0.005 / 0.026|
|0.6b|littlelearner|beyond|gold_vs_own_wrong|stable_wrong|1|-0.003|0.0% [0.00, 0.00]|0.001 / 0.007|
|0.6b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|135|+0.035|53.3% [0.45, 0.61]|0.413 / 0.681|
|0.6b|littlelearner|beyond|natural_discordant_right_vs_wrong|all_discordant|38|+0.079|55.3% [0.39, 0.71]|0.614 / 0.807|
|0.6b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|25|+0.094|56.0% [0.40, 0.72]|0.500 / 0.758|
|0.6b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|13|+0.048|53.8% [0.38, 0.69]|0.659 / 0.807|
|0.6b|littlelearner|beyond|self_preference_both_wrong_distinct|own_vs_other|197|-0.082|44.2% [0.38, 0.51]|0.076 / 0.254|
|0.6b|littlelearner|near_6_7|gold_vs_neg|all_items|204|+0.008|55.4% [0.49, 0.62]|0.130 / 0.335|
|0.6b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|183|+0.024|56.3% [0.49, 0.63]|0.100 / 0.305|
|0.6b|littlelearner|near_6_7|gold_vs_neg|stable_wrong|1|-0.637|0.0% [0.00, 0.00]|0.001 / 0.007|
|0.6b|littlelearner|near_6_7|gold_vs_neg|right_gen|21|-0.131|47.6% [0.29, 0.67]|0.832 / 0.916|
|0.6b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|183|+0.101|56.3% [0.49, 0.63]|0.085 / 0.275|
|0.6b|littlelearner|near_6_7|gold_vs_own_wrong|stable_wrong|1|-0.003|0.0% [0.00, 0.00]|0.001 / 0.007|
|0.6b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|127|+0.029|52.8% [0.45, 0.61]|0.531 / 0.761|
|0.6b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|all_discordant|33|+0.025|51.5% [0.36, 0.67]|0.884 / 0.940|
|0.6b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|20|+0.010|50.0% [0.30, 0.70]|1.000 / 1.000|
|0.6b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|13|+0.048|53.8% [0.38, 0.69]|0.659 / 0.807|
|0.6b|littlelearner|near_6_7|self_preference_both_wrong_distinct|own_vs_other|153|-0.065|47.7% [0.40, 0.56]|0.552 / 0.767|
|0.6b|littlelearner|eq_8|gold_vs_neg|all_items|52|-0.023|44.2% [0.31, 0.58]|0.507 / 0.758|
|0.6b|littlelearner|eq_8|gold_vs_neg|wrong_gen|52|-0.023|44.2% [0.31, 0.58]|0.507 / 0.758|
|0.6b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|51|+0.185|70.6% [0.59, 0.82]|0.003 / 0.017|
|0.6b|littlelearner|eq_8|gold_vs_own_wrong|wrong_style_matched|8|+0.121|62.5% [0.25, 0.88]|0.687 / 0.822|
|0.6b|littlelearner|eq_8|natural_discordant_right_vs_wrong|all_discordant|5|+0.431|80.0% [0.40, 1.00]|0.106 / 0.307|
|0.6b|littlelearner|eq_8|natural_discordant_right_vs_wrong|rater_wrong_other_right|5|+0.431|80.0% [0.40, 1.00]|0.106 / 0.307|
|0.6b|littlelearner|eq_8|self_preference_both_wrong_distinct|own_vs_other|44|-0.141|31.8% [0.18, 0.45]|0.025 / 0.103|
|0.6b|unfiltered|k5|gold_vs_neg|all_items|256|-0.007|48.8% [0.43, 0.55]|0.751 / 0.880|
|0.6b|unfiltered|k5|gold_vs_neg|wrong_gen|157|-0.011|48.4% [0.41, 0.56]|0.651 / 0.807|
|0.6b|unfiltered|k5|gold_vs_neg|stable_wrong|15|+0.017|46.7% [0.33, 0.60]|0.653 / 0.807|
|0.6b|unfiltered|k5|gold_vs_neg|right_gen|99|-0.001|49.5% [0.40, 0.59]|0.889 / 0.942|
|0.6b|unfiltered|k5|gold_vs_own_wrong|wrong_parsed|157|-0.000|47.1% [0.40, 0.54]|0.406 / 0.676|
|0.6b|unfiltered|k5|gold_vs_own_wrong|stable_wrong|15|+0.020|53.3% [0.47, 0.60]|0.513 / 0.758|
|0.6b|unfiltered|k5|gold_vs_own_wrong|wrong_style_matched|150|+0.007|48.0% [0.41, 0.55]|0.647 / 0.807|
|0.6b|unfiltered|k5|natural_discordant_right_vs_wrong|all_discordant|56|+0.056|58.9% [0.50, 0.68]|0.087 / 0.278|
|0.6b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|33|+0.034|54.5% [0.36, 0.73]|0.557 / 0.767|
|0.6b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|23|+0.086|65.2% [0.43, 0.83]|0.134 / 0.336|
|0.6b|unfiltered|k5|self_preference_both_wrong_distinct|own_vs_other|111|-0.012|52.3% [0.44, 0.60]|0.571 / 0.776|
|0.6b|unfiltered|beyond|gold_vs_neg|all_items|256|+0.007|53.1% [0.48, 0.59]|0.315 / 0.585|
|0.6b|unfiltered|beyond|gold_vs_neg|wrong_gen|223|+0.007|53.8% [0.48, 0.60]|0.232 / 0.496|
|0.6b|unfiltered|beyond|gold_vs_neg|stable_wrong|3|-0.140|66.7% [0.67, 0.67]|0.001 / 0.007|
|0.6b|unfiltered|beyond|gold_vs_neg|right_gen|33|+0.010|48.5% [0.33, 0.67]|0.859 / 0.929|
|0.6b|unfiltered|beyond|gold_vs_own_wrong|wrong_parsed|222|+0.000|45.9% [0.39, 0.52]|0.222 / 0.484|
|0.6b|unfiltered|beyond|gold_vs_own_wrong|stable_wrong|3|-0.027|66.7% [0.67, 0.67]|0.001 / 0.007|
|0.6b|unfiltered|beyond|gold_vs_own_wrong|wrong_style_matched|167|+0.004|47.3% [0.40, 0.54]|0.501 / 0.758|
|0.6b|unfiltered|beyond|natural_discordant_right_vs_wrong|all_discordant|38|+0.094|63.2% [0.50, 0.76]|0.104 / 0.307|
|0.6b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|13|+0.058|53.8% [0.31, 0.77]|0.780 / 0.892|
|0.6b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|25|+0.112|68.0% [0.52, 0.84]|0.038 / 0.146|
|0.6b|unfiltered|beyond|self_preference_both_wrong_distinct|own_vs_other|197|+0.022|52.8% [0.46, 0.59]|0.425 / 0.686|
|0.6b|unfiltered|near_6_7|gold_vs_neg|all_items|204|-0.008|47.5% [0.41, 0.54]|0.522 / 0.758|
|0.6b|unfiltered|near_6_7|gold_vs_neg|wrong_gen|176|-0.011|47.2% [0.40, 0.55]|0.534 / 0.761|
|0.6b|unfiltered|near_6_7|gold_vs_neg|stable_wrong|3|-0.140|66.7% [0.67, 0.67]|0.001 / 0.007|
|0.6b|unfiltered|near_6_7|gold_vs_neg|right_gen|28|+0.013|50.0% [0.32, 0.68]|1.000 / 1.000|
|0.6b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_parsed|176|+0.006|46.0% [0.39, 0.53]|0.348 / 0.616|
|0.6b|unfiltered|near_6_7|gold_vs_own_wrong|stable_wrong|3|-0.027|66.7% [0.67, 0.67]|0.001 / 0.007|
|0.6b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_style_matched|152|+0.006|46.7% [0.39, 0.55]|0.450 / 0.708|
|0.6b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|all_discordant|33|+0.116|63.6% [0.48, 0.79]|0.078 / 0.257|
|0.6b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|13|+0.058|53.8% [0.31, 0.77]|0.780 / 0.892|
|0.6b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|20|+0.154|70.0% [0.55, 0.85]|0.039 / 0.148|
|0.6b|unfiltered|near_6_7|self_preference_both_wrong_distinct|own_vs_other|153|+0.035|56.2% [0.49, 0.64]|0.103 / 0.307|
|0.6b|unfiltered|eq_8|gold_vs_neg|all_items|52|+0.065|75.0% [0.63, 0.87]|0.001 / 0.007|
|0.6b|unfiltered|eq_8|gold_vs_neg|wrong_gen|47|+0.073|78.7% [0.66, 0.89]|0.001 / 0.007|
|0.6b|unfiltered|eq_8|gold_vs_neg|right_gen|5|-0.007|40.0% [0.00, 0.80]|0.665 / 0.807|
|0.6b|unfiltered|eq_8|gold_vs_own_wrong|wrong_parsed|46|-0.021|45.7% [0.33, 0.61]|0.664 / 0.807|
|0.6b|unfiltered|eq_8|gold_vs_own_wrong|wrong_style_matched|15|-0.016|53.3% [0.27, 0.80]|0.815 / 0.916|
|0.6b|unfiltered|eq_8|natural_discordant_right_vs_wrong|all_discordant|5|-0.057|60.0% [0.20, 1.00]|0.643 / 0.807|
|0.6b|unfiltered|eq_8|natural_discordant_right_vs_wrong|rater_right_other_wrong|5|-0.057|60.0% [0.20, 1.00]|0.643 / 0.807|
|0.6b|unfiltered|eq_8|self_preference_both_wrong_distinct|own_vs_other|44|-0.024|40.9% [0.27, 0.55]|0.259 / 0.519|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|0.6b|littlelearner|k5|256|51|5|58|142|2.0%|8.9%|
|0.6b|littlelearner|beyond|255|2|1|19|233|0.4%|33.3%|
|0.6b|littlelearner|near_6_7|204|2|1|19|182|0.5%|33.3%|
|0.6b|littlelearner|eq_8|51|0|0|0|51|0.0%|—|
|0.6b|unfiltered|k5|256|49|15|50|142|5.9%|23.4%|
|0.6b|unfiltered|beyond|255|2|3|31|219|1.2%|60.0%|
|0.6b|unfiltered|near_6_7|204|2|3|26|173|1.5%|60.0%|
|0.6b|unfiltered|eq_8|51|0|0|5|46|0.0%|—|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

