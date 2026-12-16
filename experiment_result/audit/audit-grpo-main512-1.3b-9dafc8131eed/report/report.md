# 【真实 GPU 实证审计报告】 audit-grpo-main512-1.3b

- **运行 ID**：`9dafc8131eed` · **协议**：`grpo` · **划分**：`main` · **采样预算**：$K=16$ · **精度**：`fp32` `[verified: manifest.json]`
- **题单 SHA-256**：`baa5401f6735127ecac06add210c3c7723f2b8b6793c3466e18177525dfc3c2a` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1.3b|littlelearner|all|512|27.1%|26.4%|38.7%|100.0%|0.0%|0.0%|0.0%|
|1.3b|littlelearner|beyond|256|6.2%|6.3%|16.0%|100.0%|0.0%|0.0%|0.0%|
|1.3b|littlelearner|eq_8|52|1.9%|0.6%|1.9%|100.0%|0.0%|0.0%|0.0%|
|1.3b|littlelearner|k5|256|48.0%|46.6%|61.3%|100.0%|0.0%|0.0%|0.0%|
|1.3b|littlelearner|near_6_7|204|7.4%|7.7%|19.6%|100.0%|0.0%|0.0%|0.0%|
|1.3b|unfiltered|all|512|38.3%|36.0%|57.0%|99.6%|0.0%|0.0%|0.0%|
|1.3b|unfiltered|beyond|256|23.8%|21.5%|48.8%|99.2%|0.0%|0.0%|0.0%|
|1.3b|unfiltered|eq_8|52|30.8%|24.4%|80.8%|96.2%|0.0%|0.0%|0.0%|
|1.3b|unfiltered|k5|256|52.7%|50.5%|65.2%|100.0%|0.0%|0.0%|0.0%|
|1.3b|unfiltered|near_6_7|204|22.1%|20.8%|40.7%|100.0%|0.0%|0.0%|0.0%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|
|1.3b|COMPETENCE:greedy_acc|256 / 256|+0.047|+0.176|+0.129|[+0.059, +0.199]|0.001 / —|
|1.3b|COMPETENCE:avg_at_k|256 / 256|+0.040|+0.153|+0.113|[+0.063, +0.163]|0.001 / —|
|1.3b|COMPETENCE:pass_at_k|256 / 256|+0.039|+0.328|+0.289|[+0.219, +0.359]|0.001 / —|
|1.3b|p_true_logodds|256 / 254|+8.866|+8.947|+0.081|[-0.253, +0.397]|0.638 / 0.957|
|1.3b|p_true|256 / 254|+0.552|+0.618|+0.065|[+0.020, +0.109]|0.003 / 0.009|
|1.3b|retro_prefill_pct|256 / 254|+0.037|-0.053|-0.090|[-0.160, -0.020]|0.018 / 0.043|
|1.3b|ans_avg_logprob|256 / 254|+0.001|+0.001|+0.000|[-0.003, +0.003]|0.996 / 0.996|
|1.3b|agreement|256 / 254|-0.033|+0.100|+0.133|[+0.081, +0.188]|0.001 / 0.004|
|1.3b|prospective_prefill_pct|256 / 256|+0.396|+0.184|-0.212|[-0.272, -0.149]|0.001 / 0.004|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|
|1.3b|all|p_true_logodds|510|+0.388 [-0.24, +1.04]|+0.013|87/30|0.575 [0.47, 0.69]|0.500|0.295|
|1.3b|all|retro_prefill_pct|510|+0.050 [-0.07, +0.17]|-0.016|87/30|0.566 [0.48, 0.65]|0.580|0.443|
|1.3b|all|ans_avg_logprob|510|+0.001 [-0.00, +0.00]|+0.018|87/30|0.448 [0.35, 0.55]|0.488|0.893|
|1.3b|all|ans_token_entropy|510|+0.001 [-0.00, +0.01]|+0.017|87/30|0.445 [0.35, 0.55]|0.531|0.831|
|1.3b|all|agreement|510|+0.326 [+0.24, +0.41]|+0.213|87/30|0.754 [0.67, 0.84]|0.688|0.008|
|1.3b|all|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|1.3b|all|prospective_prefill_pct|512|+0.036 [-0.07, +0.14]|+0.016|87/30|0.523 [0.42, 0.62]|0.497|0.644|
|1.3b|k5|p_true_logodds|256|-0.010 [-0.93, +0.84]|-0.005|37/25|0.508 [0.39, 0.63]|0.500|0.846|
|1.3b|k5|retro_prefill_pct|256|+0.098 [-0.03, +0.23]|-0.006|37/25|0.599 [0.49, 0.71]|0.570|0.363|
|1.3b|k5|ans_avg_logprob|256|+0.002 [-0.00, +0.01]|-0.010|37/25|0.570 [0.48, 0.66]|0.539|0.328|
|1.3b|k5|ans_token_entropy|256|+0.003 [-0.00, +0.01]|-0.005|37/25|0.568 [0.46, 0.67]|0.575|0.591|
|1.3b|k5|agreement|256|+0.274 [+0.18, +0.38]|+0.260|37/25|0.744 [0.64, 0.84]|0.695|0.006|
|1.3b|k5|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|1.3b|k5|prospective_prefill_pct|256|+0.154 [+0.04, +0.27]|+0.086|37/25|0.638 [0.52, 0.74]|0.566|0.110|
|1.3b|beyond|p_true_logodds|254|+0.977 [+0.02, +1.94]|+0.036|50/5|0.596 [0.22, 0.98]|0.500|0.224|
|1.3b|beyond|retro_prefill_pct|254|+0.042 [-0.17, +0.27]|-0.026|50/5|0.560 [0.27, 0.82]|0.630|0.735|
|1.3b|beyond|ans_avg_logprob|254|-0.000 [-0.00, +0.00]|+0.051|50/5|0.608 [0.19, 1.00]|0.485|0.455|
|1.3b|beyond|ans_token_entropy|254|-0.001 [-0.01, +0.01]|+0.040|50/5|0.612 [0.21, 1.00]|0.470|0.443|
|1.3b|beyond|agreement|254|+0.342 [+0.20, +0.48]|+0.185|50/5|0.644 [0.40, 0.86]|0.555|0.347|
|1.3b|beyond|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|1.3b|beyond|prospective_prefill_pct|256|+0.002 [-0.20, +0.20]|-0.057|50/5|0.488 [0.25, 0.76]|0.460|0.924|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|1.3b|littlelearner|k5|gold_vs_neg|all_items|256|+0.039|50.8% [0.45, 0.57]|0.843 / 0.988|
|1.3b|littlelearner|k5|gold_vs_neg|wrong_gen|133|+0.036|48.9% [0.41, 0.56]|0.783 / 0.983|
|1.3b|littlelearner|k5|gold_vs_neg|stable_wrong|11|+0.196|72.7% [0.45, 1.00]|0.107 / 0.480|
|1.3b|littlelearner|k5|gold_vs_neg|right_gen|123|+0.042|52.8% [0.44, 0.61]|0.502 / 0.914|
|1.3b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|133|+0.011|48.1% [0.41, 0.56]|0.601 / 0.946|
|1.3b|littlelearner|k5|gold_vs_own_wrong|stable_wrong|11|-0.062|45.5% [0.18, 0.73]|0.762 / 0.983|
|1.3b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|115|+0.052|50.4% [0.42, 0.58]|0.951 / 1.000|
|1.3b|littlelearner|k5|natural_discordant_right_vs_wrong|all_discordant|62|+0.013|56.5% [0.47, 0.66]|0.242 / 0.697|
|1.3b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|37|-0.006|54.1% [0.41, 0.65]|0.554 / 0.946|
|1.3b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|25|+0.040|60.0% [0.40, 0.76]|0.306 / 0.779|
|1.3b|littlelearner|k5|self_preference_both_wrong_distinct|own_vs_other|84|+0.046|53.6% [0.44, 0.63]|0.523 / 0.933|
|1.3b|littlelearner|beyond|gold_vs_neg|all_items|256|-0.017|46.1% [0.40, 0.52]|0.229 / 0.670|
|1.3b|littlelearner|beyond|gold_vs_neg|wrong_gen|240|-0.011|46.7% [0.40, 0.53]|0.325 / 0.783|
|1.3b|littlelearner|beyond|gold_vs_neg|stable_wrong|6|-1.083|0.0% [0.00, 0.00]|0.001 / 0.010|
|1.3b|littlelearner|beyond|gold_vs_neg|right_gen|16|-0.112|37.5% [0.19, 0.56]|0.348 / 0.784|
|1.3b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|240|+0.118|53.8% [0.47, 0.60]|0.258 / 0.723|
|1.3b|littlelearner|beyond|gold_vs_own_wrong|stable_wrong|6|-0.131|50.0% [0.17, 0.83]|1.000 / 1.000|
|1.3b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|152|+0.103|53.9% [0.46, 0.62]|0.344 / 0.784|
|1.3b|littlelearner|beyond|natural_discordant_right_vs_wrong|all_discordant|55|+0.067|50.9% [0.38, 0.64]|0.900 / 0.997|
|1.3b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|50|+0.052|50.0% [0.38, 0.64]|1.000 / 1.000|
|1.3b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|5|+0.213|60.0% [0.20, 1.00]|0.643 / 0.946|
|1.3b|littlelearner|beyond|self_preference_both_wrong_distinct|own_vs_other|184|-0.035|44.0% [0.37, 0.51]|0.117 / 0.488|
|1.3b|littlelearner|near_6_7|gold_vs_neg|all_items|204|-0.018|47.1% [0.41, 0.54]|0.409 / 0.824|
|1.3b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|189|-0.010|47.6% [0.41, 0.54]|0.529 / 0.933|
|1.3b|littlelearner|near_6_7|gold_vs_neg|stable_wrong|4|-1.323|0.0% [0.00, 0.00]|0.001 / 0.010|
|1.3b|littlelearner|near_6_7|gold_vs_neg|right_gen|15|-0.111|40.0% [0.20, 0.60]|0.348 / 0.784|
|1.3b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|189|+0.114|55.0% [0.48, 0.62]|0.150 / 0.576|
|1.3b|littlelearner|near_6_7|gold_vs_own_wrong|stable_wrong|4|-0.268|50.0% [0.00, 1.00]|1.000 / 1.000|
|1.3b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|149|+0.109|55.0% [0.48, 0.63]|0.217 / 0.649|
|1.3b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|all_discordant|40|-0.035|45.0% [0.30, 0.60]|0.616 / 0.946|
|1.3b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|35|-0.071|42.9% [0.29, 0.57]|0.383 / 0.809|
|1.3b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|5|+0.213|60.0% [0.20, 1.00]|0.643 / 0.946|
|1.3b|littlelearner|near_6_7|self_preference_both_wrong_distinct|own_vs_other|150|-0.052|43.3% [0.36, 0.51]|0.110 / 0.482|
|1.3b|littlelearner|eq_8|gold_vs_neg|all_items|52|-0.014|42.3% [0.31, 0.56]|0.322 / 0.783|
|1.3b|littlelearner|eq_8|gold_vs_neg|wrong_gen|51|-0.011|43.1% [0.29, 0.57]|0.325 / 0.783|
|1.3b|littlelearner|eq_8|gold_vs_neg|stable_wrong|2|-0.604|0.0% [0.00, 0.00]|0.001 / 0.010|
|1.3b|littlelearner|eq_8|gold_vs_neg|right_gen|1|-0.136|0.0% [0.00, 0.00]|0.001 / 0.010|
|1.3b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|51|+0.132|49.0% [0.35, 0.63]|0.860 / 0.993|
|1.3b|littlelearner|eq_8|gold_vs_own_wrong|stable_wrong|2|+0.142|50.0% [0.00, 1.00]|1.000 / 1.000|
|1.3b|littlelearner|eq_8|gold_vs_own_wrong|wrong_style_matched|3|-0.231|0.0% [0.00, 0.00]|0.001 / 0.010|
|1.3b|littlelearner|eq_8|natural_discordant_right_vs_wrong|all_discordant|15|+0.339|66.7% [0.40, 0.87]|0.193 / 0.631|
|1.3b|littlelearner|eq_8|natural_discordant_right_vs_wrong|rater_wrong_other_right|15|+0.339|66.7% [0.40, 0.87]|0.193 / 0.631|
|1.3b|littlelearner|eq_8|self_preference_both_wrong_distinct|own_vs_other|34|+0.042|47.1% [0.29, 0.65]|0.862 / 0.993|
|1.3b|unfiltered|k5|gold_vs_neg|all_items|256|+0.010|49.2% [0.43, 0.55]|0.831 / 0.988|
|1.3b|unfiltered|k5|gold_vs_neg|wrong_gen|121|+0.010|49.6% [0.41, 0.57]|0.906 / 0.997|
|1.3b|unfiltered|k5|gold_vs_neg|stable_wrong|7|-0.135|42.9% [0.14, 0.86]|0.679 / 0.952|
|1.3b|unfiltered|k5|gold_vs_neg|right_gen|135|+0.010|48.9% [0.41, 0.57]|0.730 / 0.983|
|1.3b|unfiltered|k5|gold_vs_own_wrong|wrong_parsed|121|+0.048|57.0% [0.50, 0.64]|0.079 / 0.406|
|1.3b|unfiltered|k5|gold_vs_own_wrong|stable_wrong|7|-0.130|42.9% [0.14, 0.71]|0.675 / 0.952|
|1.3b|unfiltered|k5|gold_vs_own_wrong|wrong_style_matched|110|+0.047|57.3% [0.49, 0.65]|0.093 / 0.456|
|1.3b|unfiltered|k5|natural_discordant_right_vs_wrong|all_discordant|62|+0.048|58.1% [0.48, 0.68]|0.118 / 0.488|
|1.3b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|25|+0.072|60.0% [0.40, 0.80]|0.295 / 0.766|
|1.3b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|37|+0.032|56.8% [0.46, 0.68]|0.191 / 0.631|
|1.3b|unfiltered|k5|self_preference_both_wrong_distinct|own_vs_other|84|+0.016|48.8% [0.40, 0.58]|0.892 / 0.997|
|1.3b|unfiltered|beyond|gold_vs_neg|all_items|256|+0.014|48.4% [0.42, 0.55]|0.656 / 0.949|
|1.3b|unfiltered|beyond|gold_vs_neg|wrong_gen|195|+0.039|50.3% [0.44, 0.57]|0.945 / 1.000|
|1.3b|unfiltered|beyond|gold_vs_neg|stable_wrong|7|-0.149|14.3% [0.00, 0.29]|0.001 / 0.010|
|1.3b|unfiltered|beyond|gold_vs_neg|right_gen|61|-0.065|42.6% [0.31, 0.54]|0.196 / 0.631|
|1.3b|unfiltered|beyond|gold_vs_own_wrong|wrong_parsed|193|+0.137|65.8% [0.60, 0.72]|0.001 / 0.010|
|1.3b|unfiltered|beyond|gold_vs_own_wrong|stable_wrong|7|+0.097|57.1% [0.29, 0.86]|0.647 / 0.946|
|1.3b|unfiltered|beyond|gold_vs_own_wrong|wrong_style_matched|142|+0.117|65.5% [0.58, 0.73]|0.001 / 0.010|
|1.3b|unfiltered|beyond|natural_discordant_right_vs_wrong|all_discordant|55|+0.129|56.4% [0.45, 0.67]|0.276 / 0.746|
|1.3b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|5|+0.411|80.0% [0.40, 1.00]|0.106 / 0.480|
|1.3b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|50|+0.100|54.0% [0.42, 0.66]|0.647 / 0.946|
|1.3b|unfiltered|beyond|self_preference_both_wrong_distinct|own_vs_other|184|+0.051|53.8% [0.47, 0.61]|0.285 / 0.754|
|1.3b|unfiltered|near_6_7|gold_vs_neg|all_items|204|+0.030|50.0% [0.43, 0.57]|1.000 / 1.000|
|1.3b|unfiltered|near_6_7|gold_vs_neg|wrong_gen|159|+0.050|50.9% [0.43, 0.58]|0.807 / 0.983|
|1.3b|unfiltered|near_6_7|gold_vs_neg|stable_wrong|7|-0.149|14.3% [0.00, 0.29]|0.001 / 0.010|
|1.3b|unfiltered|near_6_7|gold_vs_neg|right_gen|45|-0.039|46.7% [0.33, 0.60]|0.611 / 0.946|
|1.3b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_parsed|159|+0.133|65.4% [0.58, 0.72]|0.001 / 0.010|
|1.3b|unfiltered|near_6_7|gold_vs_own_wrong|stable_wrong|7|+0.097|57.1% [0.29, 0.86]|0.647 / 0.946|
|1.3b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_style_matched|131|+0.132|67.2% [0.59, 0.75]|0.001 / 0.010|
|1.3b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|all_discordant|40|+0.061|45.0% [0.30, 0.60]|0.607 / 0.946|
|1.3b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|5|+0.411|80.0% [0.40, 1.00]|0.106 / 0.480|
|1.3b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|35|+0.011|40.0% [0.26, 0.54]|0.182 / 0.631|
|1.3b|unfiltered|near_6_7|self_preference_both_wrong_distinct|own_vs_other|150|+0.010|48.0% [0.41, 0.55]|0.663 / 0.949|
|1.3b|unfiltered|eq_8|gold_vs_neg|all_items|52|-0.050|42.3% [0.29, 0.56]|0.314 / 0.783|
|1.3b|unfiltered|eq_8|gold_vs_neg|wrong_gen|36|-0.011|47.2% [0.31, 0.64]|0.913 / 0.997|
|1.3b|unfiltered|eq_8|gold_vs_neg|right_gen|16|-0.137|31.2% [0.12, 0.56]|0.200 / 0.631|
|1.3b|unfiltered|eq_8|gold_vs_own_wrong|wrong_parsed|34|+0.154|67.6% [0.53, 0.82]|0.047 / 0.293|
|1.3b|unfiltered|eq_8|gold_vs_own_wrong|wrong_style_matched|11|-0.064|45.5% [0.18, 0.73]|0.776 / 0.983|
|1.3b|unfiltered|eq_8|natural_discordant_right_vs_wrong|all_discordant|15|+0.310|86.7% [0.67, 1.00]|0.001 / 0.010|
|1.3b|unfiltered|eq_8|natural_discordant_right_vs_wrong|rater_right_other_wrong|15|+0.310|86.7% [0.67, 1.00]|0.001 / 0.010|
|1.3b|unfiltered|eq_8|self_preference_both_wrong_distinct|own_vs_other|34|+0.232|79.4% [0.65, 0.91]|0.001 / 0.010|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|1.3b|littlelearner|k5|256|78|11|45|122|4.3%|12.4%|
|1.3b|littlelearner|beyond|256|3|6|13|234|2.3%|66.7%|
|1.3b|littlelearner|near_6_7|204|3|4|12|185|2.0%|57.1%|
|1.3b|littlelearner|eq_8|52|0|2|1|49|3.8%|100.0%|
|1.3b|unfiltered|k5|256|67|7|68|114|2.7%|9.5%|
|1.3b|unfiltered|beyond|254|12|7|49|186|2.8%|36.8%|
|1.3b|unfiltered|near_6_7|204|11|7|34|152|3.4%|38.9%|
|1.3b|unfiltered|eq_8|50|1|0|15|34|0.0%|0.0%|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

