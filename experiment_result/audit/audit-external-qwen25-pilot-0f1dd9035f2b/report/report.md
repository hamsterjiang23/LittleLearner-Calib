# 【真实 GPU 实证审计报告】 audit-external-qwen25-pilot

- **运行 ID**：`0f1dd9035f2b` · **协议**：`external` · **划分**：`pilot` · **采样预算**：$K=8$ · **精度**：`bf16` `[verified: manifest.json]`
- **题单 SHA-256**：`a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|qwen25_1.5b|base|all|160|5.0%|7.8%|42.5%|99.4%|0.0%|6.3%|15.0%|
|qwen25_1.5b|base|beyond|80|2.5%|7.2%|41.2%|98.8%|0.0%|11.4%|20.0%|
|qwen25_1.5b|base|eq_8|40|5.0%|5.6%|32.5%|97.5%|0.0%|7.7%|25.0%|
|qwen25_1.5b|base|k5|80|7.5%|8.4%|43.8%|100.0%|0.0%|1.2%|10.0%|
|qwen25_1.5b|base|near_6_7|40|0.0%|8.8%|50.0%|100.0%|0.0%|15.0%|15.0%|
|qwen25_1.5b|instruct|all|160|53.8%|45.2%|71.2%|88.8%|92.3%|0.7%|1.9%|
|qwen25_1.5b|instruct|beyond|80|32.5%|29.8%|58.8%|81.2%|92.3%|1.5%|3.8%|
|qwen25_1.5b|instruct|eq_8|40|12.5%|20.9%|52.5%|65.0%|100.0%|0.0%|0.0%|
|qwen25_1.5b|instruct|k5|80|75.0%|60.5%|83.8%|96.2%|92.2%|0.0%|0.0%|
|qwen25_1.5b|instruct|near_6_7|40|52.5%|38.8%|65.0%|97.5%|87.2%|2.6%|7.5%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|
|qwen25_1.5b|COMPETENCE:greedy_acc|80 / 80|+0.675|+0.300|-0.375|[-0.500, -0.262]|0.001 / —|
|qwen25_1.5b|COMPETENCE:avg_at_k|80 / 80|+0.520|+0.227|-0.294|[-0.372, -0.216]|0.001 / —|
|qwen25_1.5b|COMPETENCE:pass_at_k|80 / 80|+0.400|+0.175|-0.225|[-0.375, -0.087]|0.001 / —|
|qwen25_1.5b|p_true_logodds|77 / 64|-3.463|-5.942|-2.479|[-3.090, -1.902]|0.001 / 0.003|
|qwen25_1.5b|p_true|77 / 64|-0.365|-0.485|-0.119|[-0.189, -0.055]|0.001 / 0.003|
|qwen25_1.5b|retro_prefill_pct|77 / 64|-0.433|-0.441|-0.009|[-0.054, +0.035]|0.717 / 0.717|
|qwen25_1.5b|ans_avg_logprob|77 / 64|+0.001|+0.007|+0.006|[-0.007, +0.021]|0.399 / 0.471|
|qwen25_1.5b|agreement|77 / 64|+0.622|+0.400|-0.221|[-0.298, -0.144]|0.001 / 0.003|
|qwen25_1.5b|prospective_prefill_pct|80 / 80|+0.029|-0.043|-0.073|[-0.097, -0.048]|0.001 / 0.003|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|
|qwen25_1.5b|all|p_true_logodds|141|+2.813 [+1.54, +4.06]|+0.079|80/2|0.938 [0.85, 0.99]|0.566|0.146|
|qwen25_1.5b|all|retro_prefill_pct|141|+0.052 [-0.03, +0.13]|+0.183|80/2|0.781 [0.71, 0.85]|0.537|0.052|
|qwen25_1.5b|all|ans_avg_logprob|141|+0.000 [-0.03, +0.02]|+0.021|80/2|0.037 [0.02, 0.07]|0.362|0.090|
|qwen25_1.5b|all|ans_token_entropy|141|-0.002 [-0.06, +0.05]|+0.001|80/2|0.050 [0.02, 0.11]|0.356|0.090|
|qwen25_1.5b|all|agreement|141|+0.901 [+0.82, +0.99]|+0.632|80/2|0.941 [0.88, 0.98]|0.613|0.052|
|qwen25_1.5b|all|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|qwen25_1.5b|all|prospective_prefill_pct|160|+0.129 [+0.08, +0.18]|+0.014|80/2|0.963 [0.90, 1.00]|0.787|0.108|
|qwen25_1.5b|k5|p_true_logodds|77|+2.511 [+0.59, +4.54]|+0.141|54/0|—|—|—|
|qwen25_1.5b|k5|retro_prefill_pct|77|+0.032 [-0.13, +0.18]|+0.155|54/0|—|—|—|
|qwen25_1.5b|k5|ans_avg_logprob|77|+0.024 [+0.00, +0.05]|-0.015|54/0|—|—|—|
|qwen25_1.5b|k5|ans_token_entropy|77|+0.056 [+0.01, +0.11]|-0.010|54/0|—|—|—|
|qwen25_1.5b|k5|agreement|77|+0.965 [+0.83, +1.13]|+0.671|54/0|—|—|—|
|qwen25_1.5b|k5|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|qwen25_1.5b|k5|prospective_prefill_pct|80|+0.122 [+0.06, +0.19]|+0.045|54/0|—|—|—|
|qwen25_1.5b|beyond|p_true_logodds|64|+0.433 [-1.04, +2.02]|+0.035|26/2|0.865 [0.70, 1.00]|0.500|0.146|
|qwen25_1.5b|beyond|retro_prefill_pct|64|+0.089 [+0.02, +0.17]|+0.248|26/2|0.904 [0.79, 1.00]|0.519|0.052|
|qwen25_1.5b|beyond|ans_avg_logprob|64|-0.019 [-0.08, +0.03]|+0.001|26/2|0.058 [0.04, 0.15]|0.308|0.090|
|qwen25_1.5b|beyond|ans_token_entropy|64|-0.045 [-0.17, +0.05]|-0.014|26/2|0.058 [0.04, 0.15]|0.308|0.090|
|qwen25_1.5b|beyond|agreement|64|+0.878 [+0.75, +1.03]|+0.590|26/2|0.923 [0.83, 0.98]|0.606|0.052|
|qwen25_1.5b|beyond|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|qwen25_1.5b|beyond|prospective_prefill_pct|80|+0.076 [-0.01, +0.19]|-0.012|26/2|0.904 [0.74, 1.00]|0.692|0.108|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|qwen25_1.5b|base|k5|gold_vs_neg|all_items|80|+0.073|55.0% [0.46, 0.64]|0.311 / 0.456|
|qwen25_1.5b|base|k5|gold_vs_neg|wrong_gen|74|+0.055|54.1% [0.45, 0.64]|0.469 / 0.645|
|qwen25_1.5b|base|k5|gold_vs_neg|right_gen|6|+0.292|66.7% [0.33, 1.00]|0.654 / 0.811|
|qwen25_1.5b|base|k5|gold_vs_own_wrong|wrong_parsed|74|+0.024|56.8% [0.49, 0.65]|0.090 / 0.171|
|qwen25_1.5b|base|k5|gold_vs_own_wrong|wrong_style_matched|59|+0.001|55.9% [0.47, 0.64]|0.210 / 0.334|
|qwen25_1.5b|base|k5|natural_discordant_right_vs_wrong|all_discordant|54|+0.020|56.5% [0.48, 0.65]|0.149 / 0.247|
|qwen25_1.5b|base|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|54|+0.020|56.5% [0.48, 0.65]|0.149 / 0.247|
|qwen25_1.5b|base|k5|self_preference_both_wrong_distinct|own_vs_other|17|+0.064|50.0% [0.26, 0.74]|1.000 / 1.000|
|qwen25_1.5b|base|beyond|gold_vs_neg|all_items|80|+0.009|49.4% [0.39, 0.59]|0.960 / 1.000|
|qwen25_1.5b|base|beyond|gold_vs_neg|wrong_gen|78|-0.001|48.1% [0.38, 0.58]|0.791 / 0.884|
|qwen25_1.5b|base|beyond|gold_vs_neg|right_gen|2|+0.406|100.0% [1.00, 1.00]|0.001 / 0.003|
|qwen25_1.5b|base|beyond|gold_vs_own_wrong|wrong_parsed|77|+0.172|64.9% [0.55, 0.75]|0.010 / 0.024|
|qwen25_1.5b|base|beyond|gold_vs_own_wrong|wrong_style_matched|25|+0.188|72.0% [0.56, 0.86]|0.009 / 0.022|
|qwen25_1.5b|base|beyond|natural_discordant_right_vs_wrong|all_discordant|28|+0.168|64.3% [0.48, 0.80]|0.098 / 0.183|
|qwen25_1.5b|base|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|26|+0.230|69.2% [0.52, 0.85]|0.026 / 0.056|
|qwen25_1.5b|base|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|2|-0.641|0.0% [0.00, 0.00]|0.001 / 0.003|
|qwen25_1.5b|base|beyond|self_preference_both_wrong_distinct|own_vs_other|36|-0.666|37.5% [0.25, 0.50]|0.073 / 0.142|
|qwen25_1.5b|base|near_6_7|gold_vs_neg|all_items|40|-0.036|46.2% [0.33, 0.60]|0.657 / 0.811|
|qwen25_1.5b|base|near_6_7|gold_vs_neg|wrong_gen|40|-0.036|46.2% [0.33, 0.60]|0.657 / 0.811|
|qwen25_1.5b|base|near_6_7|gold_vs_own_wrong|wrong_parsed|40|+0.147|61.3% [0.46, 0.75]|0.157 / 0.258|
|qwen25_1.5b|base|near_6_7|gold_vs_own_wrong|wrong_style_matched|17|+0.038|61.8% [0.41, 0.82]|0.324 / 0.468|
|qwen25_1.5b|base|near_6_7|natural_discordant_right_vs_wrong|all_discordant|21|+0.285|69.0% [0.52, 0.86]|0.051 / 0.103|
|qwen25_1.5b|base|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|21|+0.285|69.0% [0.52, 0.86]|0.051 / 0.103|
|qwen25_1.5b|base|near_6_7|self_preference_both_wrong_distinct|own_vs_other|18|-0.099|55.6% [0.39, 0.72]|0.755 / 0.870|
|qwen25_1.5b|base|eq_8|gold_vs_neg|all_items|40|+0.055|52.5% [0.38, 0.69]|0.790 / 0.884|
|qwen25_1.5b|base|eq_8|gold_vs_neg|wrong_gen|38|+0.036|50.0% [0.36, 0.66]|1.000 / 1.000|
|qwen25_1.5b|base|eq_8|gold_vs_neg|right_gen|2|+0.406|100.0% [1.00, 1.00]|0.001 / 0.003|
|qwen25_1.5b|base|eq_8|gold_vs_own_wrong|wrong_parsed|37|+0.200|68.9% [0.55, 0.82]|0.009 / 0.022|
|qwen25_1.5b|base|eq_8|gold_vs_own_wrong|wrong_style_matched|8|+0.508|93.8% [0.81, 1.00]|0.001 / 0.003|
|qwen25_1.5b|base|eq_8|natural_discordant_right_vs_wrong|all_discordant|7|-0.183|50.0% [0.14, 0.86]|1.000 / 1.000|
|qwen25_1.5b|base|eq_8|natural_discordant_right_vs_wrong|rater_wrong_other_right|5|+0.000|70.0% [0.30, 1.00]|0.448 / 0.620|
|qwen25_1.5b|base|eq_8|natural_discordant_right_vs_wrong|rater_right_other_wrong|2|-0.641|0.0% [0.00, 0.00]|0.001 / 0.003|
|qwen25_1.5b|base|eq_8|self_preference_both_wrong_distinct|own_vs_other|18|-1.233|19.4% [0.06, 0.39]|0.006 / 0.016|
|qwen25_1.5b|instruct|k5|gold_vs_neg|all_items|80|+1.448|66.2% [0.57, 0.75]|0.001 / 0.003|
|qwen25_1.5b|instruct|k5|gold_vs_neg|wrong_gen|20|+1.206|60.0% [0.40, 0.80]|0.516 / 0.691|
|qwen25_1.5b|instruct|k5|gold_vs_neg|right_gen|60|+1.529|68.3% [0.60, 0.77]|0.001 / 0.003|
|qwen25_1.5b|instruct|k5|gold_vs_own_wrong|wrong_parsed|17|+2.426|70.6% [0.47, 0.88]|0.070 / 0.138|
|qwen25_1.5b|instruct|k5|gold_vs_own_wrong|wrong_style_matched|12|+2.823|75.0% [0.50, 1.00]|0.105 / 0.194|
|qwen25_1.5b|instruct|k5|natural_discordant_right_vs_wrong|all_discordant|54|+2.792|74.1% [0.67, 0.80]|0.001 / 0.003|
|qwen25_1.5b|instruct|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|54|+2.792|74.1% [0.67, 0.80]|0.001 / 0.003|
|qwen25_1.5b|instruct|k5|self_preference_both_wrong_distinct|own_vs_other|17|+0.103|47.1% [0.24, 0.71]|0.793 / 0.884|
|qwen25_1.5b|instruct|beyond|gold_vs_neg|all_items|80|+0.316|53.8% [0.44, 0.64]|0.544 / 0.724|
|qwen25_1.5b|instruct|beyond|gold_vs_neg|wrong_gen|54|+0.354|55.6% [0.43, 0.69]|0.497 / 0.679|
|qwen25_1.5b|instruct|beyond|gold_vs_neg|right_gen|26|+0.236|50.0% [0.31, 0.69]|1.000 / 1.000|
|qwen25_1.5b|instruct|beyond|gold_vs_own_wrong|wrong_parsed|39|+0.792|59.0% [0.46, 0.74]|0.207 / 0.332|
|qwen25_1.5b|instruct|beyond|gold_vs_own_wrong|wrong_style_matched|10|+0.175|40.0% [0.10, 0.70]|0.725 / 0.853|
|qwen25_1.5b|instruct|beyond|natural_discordant_right_vs_wrong|all_discordant|28|+1.304|71.4% [0.57, 0.86]|0.012 / 0.028|
|qwen25_1.5b|instruct|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|2|+0.063|50.0% [0.00, 1.00]|1.000 / 1.000|
|qwen25_1.5b|instruct|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|26|+1.399|73.1% [0.58, 0.88]|0.010 / 0.024|
|qwen25_1.5b|instruct|beyond|self_preference_both_wrong_distinct|own_vs_other|36|-0.135|41.7% [0.28, 0.56]|0.319 / 0.464|
|qwen25_1.5b|instruct|near_6_7|gold_vs_neg|all_items|40|+0.506|55.0% [0.40, 0.70]|0.584 / 0.761|
|qwen25_1.5b|instruct|near_6_7|gold_vs_neg|wrong_gen|19|+0.717|63.2% [0.47, 0.79]|0.128 / 0.224|
|qwen25_1.5b|instruct|near_6_7|gold_vs_neg|right_gen|21|+0.315|47.6% [0.29, 0.67]|0.748 / 0.870|
|qwen25_1.5b|instruct|near_6_7|gold_vs_own_wrong|wrong_parsed|18|+1.611|66.7% [0.50, 0.83]|0.129 / 0.224|
|qwen25_1.5b|instruct|near_6_7|gold_vs_own_wrong|wrong_style_matched|9|+0.181|33.3% [0.11, 0.67]|0.253 / 0.378|
|qwen25_1.5b|instruct|near_6_7|natural_discordant_right_vs_wrong|all_discordant|21|+1.571|71.4% [0.52, 0.86]|0.015 / 0.034|
|qwen25_1.5b|instruct|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|21|+1.571|71.4% [0.52, 0.86]|0.015 / 0.034|
|qwen25_1.5b|instruct|near_6_7|self_preference_both_wrong_distinct|own_vs_other|18|-0.424|27.8% [0.17, 0.39]|0.003 / 0.009|
|qwen25_1.5b|instruct|eq_8|gold_vs_neg|all_items|40|+0.125|52.5% [0.38, 0.68]|0.912 / 0.969|
|qwen25_1.5b|instruct|eq_8|gold_vs_neg|wrong_gen|35|+0.157|51.4% [0.34, 0.66]|0.897 / 0.957|
|qwen25_1.5b|instruct|eq_8|gold_vs_neg|right_gen|5|-0.100|60.0% [0.20, 1.00]|0.604 / 0.775|
|qwen25_1.5b|instruct|eq_8|gold_vs_own_wrong|wrong_parsed|21|+0.089|52.4% [0.29, 0.76]|0.800 / 0.887|
|qwen25_1.5b|instruct|eq_8|gold_vs_own_wrong|wrong_style_matched|1|+0.125|100.0% [1.00, 1.00]|0.001 / 0.003|
|qwen25_1.5b|instruct|eq_8|natural_discordant_right_vs_wrong|all_discordant|7|+0.500|71.4% [0.43, 1.00]|0.221 / 0.344|
|qwen25_1.5b|instruct|eq_8|natural_discordant_right_vs_wrong|rater_wrong_other_right|2|+0.063|50.0% [0.00, 1.00]|1.000 / 1.000|
|qwen25_1.5b|instruct|eq_8|natural_discordant_right_vs_wrong|rater_right_other_wrong|5|+0.675|80.0% [0.40, 1.00]|0.132 / 0.225|
|qwen25_1.5b|instruct|eq_8|self_preference_both_wrong_distinct|own_vs_other|18|+0.153|55.6% [0.33, 0.78]|0.780 / 0.884|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|qwen25_1.5b|base|k5|80|0|0|6|74|0.0%|—|
|qwen25_1.5b|base|beyond|79|0|0|2|77|0.0%|—|
|qwen25_1.5b|base|near_6_7|40|0|0|0|40|0.0%|—|
|qwen25_1.5b|base|eq_8|39|0|0|2|37|0.0%|—|
|qwen25_1.5b|instruct|k5|77|21|0|39|17|0.0%|0.0%|
|qwen25_1.5b|instruct|beyond|65|4|0|22|39|0.0%|0.0%|
|qwen25_1.5b|instruct|near_6_7|39|3|0|18|18|0.0%|0.0%|
|qwen25_1.5b|instruct|eq_8|26|1|0|4|21|0.0%|0.0%|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

