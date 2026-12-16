# 【真实 GPU 实证审计报告】 audit-grpo-pilot-1.3b

- **运行 ID**：`37f16ab588e2` · **协议**：`grpo` · **划分**：`pilot` · **采样预算**：$K=8$ · **精度**：`fp32` `[verified: manifest.json]`
- **题单 SHA-256**：`a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1.3b|littlelearner|all|160|21.9%|22.3%|28.7%|100.0%|0.0%|100.0%|100.0%|
|1.3b|littlelearner|beyond|80|3.8%|6.2%|10.0%|100.0%|0.0%|100.0%|100.0%|
|1.3b|littlelearner|eq_8|40|0.0%|0.0%|0.0%|100.0%|0.0%|100.0%|100.0%|
|1.3b|littlelearner|k5|80|40.0%|38.4%|47.5%|100.0%|0.0%|100.0%|100.0%|
|1.3b|littlelearner|near_6_7|40|7.5%|12.5%|20.0%|100.0%|0.0%|100.0%|100.0%|
|1.3b|unfiltered|all|160|30.6%|30.5%|53.1%|100.0%|0.0%|100.0%|100.0%|
|1.3b|unfiltered|beyond|80|23.8%|20.9%|46.2%|100.0%|0.0%|100.0%|100.0%|
|1.3b|unfiltered|eq_8|40|27.5%|21.6%|57.5%|100.0%|0.0%|100.0%|100.0%|
|1.3b|unfiltered|k5|80|37.5%|40.0%|60.0%|100.0%|0.0%|100.0%|100.0%|
|1.3b|unfiltered|near_6_7|40|20.0%|20.3%|35.0%|100.0%|0.0%|100.0%|100.0%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|
|1.3b|COMPETENCE:greedy_acc|80 / 80|-0.025|+0.200|+0.225|[+0.113, +0.350]|0.001 / —|
|1.3b|COMPETENCE:avg_at_k|80 / 80|+0.016|+0.147|+0.131|[+0.047, +0.225]|0.003 / —|
|1.3b|COMPETENCE:pass_at_k|80 / 80|+0.125|+0.362|+0.237|[+0.125, +0.363]|0.002 / —|
|1.3b|p_true_logodds|80 / 80|+9.300|+9.671|+0.371|[-0.148, +0.900]|0.164 / 0.179|
|1.3b|p_true|80 / 80|+0.618|+0.714|+0.096|[+0.028, +0.162]|0.003 / 0.012|
|1.3b|retro_prefill_pct|80 / 80|+0.007|+0.261|+0.254|[+0.142, +0.369]|0.001 / 0.012|
|1.3b|ans_avg_logprob|80 / 80|+0.000|-0.006|-0.006|[-0.018, +0.000]|0.099 / 0.138|
|1.3b|agreement|80 / 80|-0.056|+0.023|+0.080|[-0.016, +0.173]|0.105 / 0.138|
|1.3b|prospective_prefill_pct|80 / 80|+0.383|+0.208|-0.175|[-0.279, -0.074]|0.002 / 0.012|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|
|1.3b|all|p_true_logodds|160|+0.897 [-0.14, +1.94]|+0.082|26/12|0.580 [0.42, 0.73]|0.500|0.840|
|1.3b|all|retro_prefill_pct|160|+0.124 [-0.08, +0.36]|-0.015|26/12|0.564 [0.44, 0.69]|0.574|0.169|
|1.3b|all|ans_avg_logprob|160|-0.002 [-0.01, +0.00]|+0.099|26/12|0.425 [0.31, 0.54]|0.466|1.000|
|1.3b|all|ans_token_entropy|160|+0.002 [-0.02, +0.01]|+0.104|26/12|0.410 [0.27, 0.54]|0.532|0.473|
|1.3b|all|agreement|160|+0.421 [+0.29, +0.58]|+0.261|26/12|0.902 [0.81, 0.98]|0.838|0.648|
|1.3b|all|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|1.3b|all|prospective_prefill_pct|160|-0.147 [-0.31, +0.04]|-0.110|26/12|0.458 [0.32, 0.58]|0.567|0.840|
|1.3b|k5|p_true_logodds|80|+0.591 [-0.70, +1.76]|+0.125|10/12|0.567 [0.31, 0.80]|0.500|0.840|
|1.3b|k5|retro_prefill_pct|80|+0.003 [-0.24, +0.26]|-0.080|10/12|0.525 [0.27, 0.79]|0.558|0.840|
|1.3b|k5|ans_avg_logprob|80|+0.001 [-0.00, +0.00]|+0.077|10/12|0.604 [0.38, 0.81]|0.562|0.516|
|1.3b|k5|ans_token_entropy|80|+0.003 [-0.00, +0.01]|+0.062|10/12|0.567 [0.31, 0.80]|0.567|0.696|
|1.3b|k5|agreement|80|+0.396 [+0.24, +0.58]|+0.226|10/12|0.904 [0.75, 1.00]|0.821|0.648|
|1.3b|k5|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|1.3b|k5|prospective_prefill_pct|80|-0.118 [-0.30, +0.09]|-0.180|10/12|0.550 [0.28, 0.80]|0.575|0.500|
|1.3b|beyond|p_true_logodds|80|+1.409 [-0.96, +3.73]|+0.045|16/0|—|—|—|
|1.3b|beyond|retro_prefill_pct|80|+0.173 [-0.34, +0.83]|+0.011|16/0|—|—|—|
|1.3b|beyond|ans_avg_logprob|80|-0.002 [-0.04, +0.01]|+0.118|16/0|—|—|—|
|1.3b|beyond|ans_token_entropy|80|+0.010 [-0.05, +0.05]|+0.131|16/0|—|—|—|
|1.3b|beyond|agreement|80|+0.459 [+0.16, +0.94]|+0.296|16/0|—|—|—|
|1.3b|beyond|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|1.3b|beyond|prospective_prefill_pct|80|-0.049 [-0.42, +0.29]|-0.034|16/0|—|—|—|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|1.3b|littlelearner|k5|gold_vs_neg|all_items|80|+0.028|46.2% [0.38, 0.55]|0.498 / 0.897|
|1.3b|littlelearner|k5|gold_vs_neg|wrong_gen|48|-0.071|39.6% [0.31, 0.48]|0.049 / 0.180|
|1.3b|littlelearner|k5|gold_vs_neg|stable_wrong|9|-0.193|22.2% [0.00, 0.56]|0.058 / 0.208|
|1.3b|littlelearner|k5|gold_vs_neg|right_gen|32|+0.175|56.2% [0.41, 0.75]|0.574 / 0.903|
|1.3b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|48|+0.061|47.9% [0.38, 0.58]|0.807 / 0.985|
|1.3b|littlelearner|k5|gold_vs_own_wrong|stable_wrong|9|-0.209|33.3% [0.11, 0.67]|0.276 / 0.650|
|1.3b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|41|+0.049|46.3% [0.37, 0.56]|0.518 / 0.897|
|1.3b|littlelearner|k5|natural_discordant_right_vs_wrong|all_discordant|22|+0.023|40.9% [0.23, 0.64]|0.534 / 0.897|
|1.3b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|10|+0.003|30.0% [0.00, 0.60]|0.287 / 0.660|
|1.3b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|12|+0.039|50.0% [0.25, 0.75]|1.000 / 1.000|
|1.3b|littlelearner|k5|self_preference_both_wrong_distinct|own_vs_other|37|+0.008|51.4% [0.35, 0.68]|0.861 / 1.000|
|1.3b|littlelearner|beyond|gold_vs_neg|all_items|80|+0.013|48.8% [0.38, 0.59]|0.849 / 1.000|
|1.3b|littlelearner|beyond|gold_vs_neg|wrong_gen|77|+0.040|49.4% [0.38, 0.60]|0.905 / 1.000|
|1.3b|littlelearner|beyond|gold_vs_neg|stable_wrong|1|-2.253|0.0% [0.00, 0.00]|0.001 / 0.008|
|1.3b|littlelearner|beyond|gold_vs_neg|right_gen|3|-0.668|33.3% [0.00, 0.67]|0.526 / 0.897|
|1.3b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|77|+0.002|54.5% [0.44, 0.66]|0.413 / 0.824|
|1.3b|littlelearner|beyond|gold_vs_own_wrong|stable_wrong|1|+0.125|100.0% [1.00, 1.00]|0.001 / 0.008|
|1.3b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|35|+0.071|54.3% [0.37, 0.69]|0.588 / 0.903|
|1.3b|littlelearner|beyond|natural_discordant_right_vs_wrong|all_discordant|16|-0.010|50.0% [0.31, 0.69]|1.000 / 1.000|
|1.3b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|16|-0.010|50.0% [0.31, 0.69]|1.000 / 1.000|
|1.3b|littlelearner|beyond|self_preference_both_wrong_distinct|own_vs_other|60|+0.077|55.0% [0.45, 0.65]|0.429 / 0.846|
|1.3b|littlelearner|near_6_7|gold_vs_neg|all_items|40|-0.011|45.0% [0.30, 0.60]|0.586 / 0.903|
|1.3b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|37|+0.042|45.9% [0.30, 0.62]|0.598 / 0.903|
|1.3b|littlelearner|near_6_7|gold_vs_neg|stable_wrong|1|-2.253|0.0% [0.00, 0.00]|0.001 / 0.008|
|1.3b|littlelearner|near_6_7|gold_vs_neg|right_gen|3|-0.668|33.3% [0.00, 0.67]|0.526 / 0.897|
|1.3b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|37|+0.206|62.2% [0.46, 0.76]|0.124 / 0.361|
|1.3b|littlelearner|near_6_7|gold_vs_own_wrong|stable_wrong|1|+0.125|100.0% [1.00, 1.00]|0.001 / 0.008|
|1.3b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|33|+0.148|57.6% [0.42, 0.73]|0.368 / 0.759|
|1.3b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|all_discordant|5|-0.044|40.0% [0.20, 0.60]|0.481 / 0.885|
|1.3b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|5|-0.044|40.0% [0.20, 0.60]|0.481 / 0.885|
|1.3b|littlelearner|near_6_7|self_preference_both_wrong_distinct|own_vs_other|32|-0.200|31.2% [0.19, 0.47]|0.018 / 0.079|
|1.3b|littlelearner|eq_8|gold_vs_neg|all_items|40|+0.037|52.5% [0.38, 0.68]|0.897 / 1.000|
|1.3b|littlelearner|eq_8|gold_vs_neg|wrong_gen|40|+0.037|52.5% [0.38, 0.68]|0.897 / 1.000|
|1.3b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|40|-0.188|47.5% [0.33, 0.62]|0.895 / 1.000|
|1.3b|littlelearner|eq_8|gold_vs_own_wrong|wrong_style_matched|2|-1.194|0.0% [0.00, 0.00]|0.001 / 0.008|
|1.3b|littlelearner|eq_8|natural_discordant_right_vs_wrong|all_discordant|11|+0.006|54.5% [0.27, 0.82]|0.753 / 0.943|
|1.3b|littlelearner|eq_8|natural_discordant_right_vs_wrong|rater_wrong_other_right|11|+0.006|54.5% [0.27, 0.82]|0.753 / 0.943|
|1.3b|littlelearner|eq_8|self_preference_both_wrong_distinct|own_vs_other|28|+0.393|82.1% [0.68, 0.96]|0.002 / 0.013|
|1.3b|unfiltered|k5|gold_vs_neg|all_items|80|+0.003|46.2% [0.36, 0.56]|0.531 / 0.897|
|1.3b|unfiltered|k5|gold_vs_neg|wrong_gen|50|-0.022|44.0% [0.34, 0.54]|0.337 / 0.734|
|1.3b|unfiltered|k5|gold_vs_neg|stable_wrong|8|-0.034|37.5% [0.12, 0.75]|0.708 / 0.943|
|1.3b|unfiltered|k5|gold_vs_neg|right_gen|30|+0.044|50.0% [0.37, 0.63]|1.000 / 1.000|
|1.3b|unfiltered|k5|gold_vs_own_wrong|wrong_parsed|50|+0.022|48.0% [0.38, 0.56]|0.845 / 1.000|
|1.3b|unfiltered|k5|gold_vs_own_wrong|stable_wrong|8|-0.011|50.0% [0.12, 0.88]|1.000 / 1.000|
|1.3b|unfiltered|k5|gold_vs_own_wrong|wrong_style_matched|46|+0.015|45.7% [0.37, 0.54]|0.472 / 0.885|
|1.3b|unfiltered|k5|natural_discordant_right_vs_wrong|all_discordant|22|+0.023|50.0% [0.27, 0.73]|1.000 / 1.000|
|1.3b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|12|+0.051|58.3% [0.33, 0.83]|0.769 / 0.949|
|1.3b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|10|-0.010|40.0% [0.10, 0.70]|0.745 / 0.943|
|1.3b|unfiltered|k5|self_preference_both_wrong_distinct|own_vs_other|37|-0.021|51.4% [0.35, 0.68]|0.894 / 1.000|
|1.3b|unfiltered|beyond|gold_vs_neg|all_items|80|-0.054|37.5% [0.28, 0.47]|0.025 / 0.102|
|1.3b|unfiltered|beyond|gold_vs_neg|wrong_gen|61|-0.040|37.7% [0.26, 0.49]|0.036 / 0.140|
|1.3b|unfiltered|beyond|gold_vs_neg|stable_wrong|2|+0.444|50.0% [0.50, 0.50]|1.000 / 1.000|
|1.3b|unfiltered|beyond|gold_vs_neg|right_gen|19|-0.099|36.8% [0.16, 0.58]|0.204 / 0.528|
|1.3b|unfiltered|beyond|gold_vs_own_wrong|wrong_parsed|61|+0.157|70.5% [0.59, 0.80]|0.001 / 0.008|
|1.3b|unfiltered|beyond|gold_vs_own_wrong|stable_wrong|2|+0.041|100.0% [1.00, 1.00]|0.001 / 0.008|
|1.3b|unfiltered|beyond|gold_vs_own_wrong|wrong_style_matched|37|+0.051|73.0% [0.59, 0.86]|0.002 / 0.013|
|1.3b|unfiltered|beyond|natural_discordant_right_vs_wrong|all_discordant|16|+0.361|68.8% [0.50, 0.88]|0.123 / 0.361|
|1.3b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|16|+0.361|68.8% [0.50, 0.88]|0.123 / 0.361|
|1.3b|unfiltered|beyond|self_preference_both_wrong_distinct|own_vs_other|60|+0.049|51.7% [0.42, 0.62]|0.873 / 1.000|
|1.3b|unfiltered|near_6_7|gold_vs_neg|all_items|40|-0.011|47.5% [0.33, 0.62]|0.841 / 1.000|
|1.3b|unfiltered|near_6_7|gold_vs_neg|wrong_gen|32|-0.001|46.9% [0.31, 0.62]|0.844 / 1.000|
|1.3b|unfiltered|near_6_7|gold_vs_neg|stable_wrong|2|+0.444|50.0% [0.50, 0.50]|1.000 / 1.000|
|1.3b|unfiltered|near_6_7|gold_vs_neg|right_gen|8|-0.052|50.0% [0.25, 0.75]|1.000 / 1.000|
|1.3b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_parsed|32|+0.176|81.2% [0.69, 0.94]|0.001 / 0.008|
|1.3b|unfiltered|near_6_7|gold_vs_own_wrong|stable_wrong|2|+0.041|100.0% [1.00, 1.00]|0.001 / 0.008|
|1.3b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_style_matched|27|+0.135|81.5% [0.67, 0.93]|0.001 / 0.008|
|1.3b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|all_discordant|5|-0.023|40.0% [0.00, 0.80]|0.613 / 0.903|
|1.3b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|5|-0.023|40.0% [0.00, 0.80]|0.613 / 0.903|
|1.3b|unfiltered|near_6_7|self_preference_both_wrong_distinct|own_vs_other|32|-0.192|28.1% [0.16, 0.41]|0.004 / 0.022|
|1.3b|unfiltered|eq_8|gold_vs_neg|all_items|40|-0.097|27.5% [0.15, 0.42]|0.002 / 0.013|
|1.3b|unfiltered|eq_8|gold_vs_neg|wrong_gen|29|-0.083|27.6% [0.10, 0.45]|0.010 / 0.050|
|1.3b|unfiltered|eq_8|gold_vs_neg|right_gen|11|-0.133|27.3% [0.00, 0.55]|0.104 / 0.325|
|1.3b|unfiltered|eq_8|gold_vs_own_wrong|wrong_parsed|29|+0.135|58.6% [0.41, 0.76]|0.336 / 0.734|
|1.3b|unfiltered|eq_8|gold_vs_own_wrong|wrong_style_matched|10|-0.177|50.0% [0.20, 0.80]|1.000 / 1.000|
|1.3b|unfiltered|eq_8|natural_discordant_right_vs_wrong|all_discordant|11|+0.536|81.8% [0.55, 1.00]|0.015 / 0.069|
|1.3b|unfiltered|eq_8|natural_discordant_right_vs_wrong|rater_right_other_wrong|11|+0.536|81.8% [0.55, 1.00]|0.015 / 0.069|
|1.3b|unfiltered|eq_8|self_preference_both_wrong_distinct|own_vs_other|28|+0.325|78.6% [0.64, 0.93]|0.001 / 0.008|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|1.3b|littlelearner|k5|80|23|9|9|39|11.2%|28.1%|
|1.3b|littlelearner|beyond|80|2|1|1|76|1.2%|33.3%|
|1.3b|littlelearner|near_6_7|40|2|1|1|36|2.5%|33.3%|
|1.3b|littlelearner|eq_8|40|0|0|0|40|0.0%|—|
|1.3b|unfiltered|k5|80|23|8|7|42|10.0%|25.8%|
|1.3b|unfiltered|beyond|80|2|2|17|59|2.5%|50.0%|
|1.3b|unfiltered|near_6_7|40|2|2|6|30|5.0%|50.0%|
|1.3b|unfiltered|eq_8|40|0|0|11|29|0.0%|—|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

