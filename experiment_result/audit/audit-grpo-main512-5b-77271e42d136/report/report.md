# 【真实 GPU 实证审计报告】 audit-grpo-main512-5b

- **运行 ID**：`77271e42d136` · **协议**：`grpo` · **划分**：`main` · **采样预算**：$K=16$ · **精度**：`bf16` `[verified: manifest.json]`
- **题单 SHA-256**：`baa5401f6735127ecac06add210c3c7723f2b8b6793c3466e18177525dfc3c2a` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|5b|littlelearner|all|512|38.1%|38.6%|52.3%|100.0%|0.0%|0.0%|0.0%|
|5b|littlelearner|beyond|256|15.2%|16.2%|28.9%|100.0%|0.0%|0.0%|0.0%|
|5b|littlelearner|eq_8|52|3.8%|1.8%|7.7%|100.0%|0.0%|0.0%|0.0%|
|5b|littlelearner|k5|256|60.9%|61.1%|75.8%|100.0%|0.0%|0.0%|0.0%|
|5b|littlelearner|near_6_7|204|18.1%|19.9%|34.3%|100.0%|0.0%|0.0%|0.0%|
|5b|unfiltered|all|512|50.0%|48.9%|68.2%|99.8%|0.0%|0.0%|0.0%|
|5b|unfiltered|beyond|256|36.7%|35.7%|57.0%|99.6%|0.0%|0.0%|0.0%|
|5b|unfiltered|eq_8|52|40.4%|43.3%|80.8%|98.1%|0.0%|0.0%|0.0%|
|5b|unfiltered|k5|256|63.3%|62.1%|79.3%|100.0%|0.0%|0.0%|0.0%|
|5b|unfiltered|near_6_7|204|35.8%|33.8%|51.0%|100.0%|0.0%|0.0%|0.0%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|
|5b|COMPETENCE:greedy_acc|256 / 256|+0.023|+0.215|+0.191|[+0.109, +0.270]|0.001 / —|
|5b|COMPETENCE:avg_at_k|256 / 256|+0.011|+0.196|+0.185|[+0.124, +0.245]|0.001 / —|
|5b|COMPETENCE:pass_at_k|256 / 256|+0.035|+0.281|+0.246|[+0.172, +0.320]|0.001 / —|
|5b|p_true_logodds|256 / 255|-2.200|-3.479|-1.279|[-1.618, -0.974]|0.001 / 0.002|
|5b|p_true|256 / 255|-0.106|-0.219|-0.113|[-0.142, -0.086]|0.001 / 0.002|
|5b|retro_prefill_pct|256 / 255|+0.320|+0.479|+0.158|[+0.090, +0.226]|0.001 / 0.002|
|5b|ans_avg_logprob|256 / 255|+0.001|+0.001|+0.000|[-0.003, +0.004]|0.881 / 0.987|
|5b|agreement|256 / 255|-0.001|+0.129|+0.131|[+0.074, +0.188]|0.001 / 0.002|
|5b|prospective_prefill_pct|256 / 256|+0.108|+0.315|+0.206|[+0.153, +0.257]|0.001 / 0.002|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|
|5b|all|p_true_logodds|511|-0.455 [-0.95, +0.03]|+0.039|98/37|0.388 [0.30, 0.47]|0.486|0.748|
|5b|all|retro_prefill_pct|511|+0.071 [-0.03, +0.17]|-0.012|98/37|0.538 [0.43, 0.64]|0.483|0.372|
|5b|all|ans_avg_logprob|511|+0.001 [-0.00, +0.01]|+0.006|98/37|0.459 [0.37, 0.55]|0.491|0.356|
|5b|all|ans_token_entropy|511|+0.001 [-0.01, +0.01]|-0.002|98/37|0.468 [0.38, 0.56]|0.473|0.477|
|5b|all|agreement|511|+0.391 [+0.31, +0.47]|+0.265|98/37|0.869 [0.81, 0.92]|0.768|0.001|
|5b|all|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|all|prospective_prefill_pct|512|+0.094 [+0.01, +0.18]|+0.008|98/37|0.542 [0.44, 0.63]|0.520|0.515|
|5b|k5|p_true_logodds|256|+0.352 [-0.27, +1.01]|+0.068|32/26|0.533 [0.42, 0.63]|0.537|0.662|
|5b|k5|retro_prefill_pct|256|-0.057 [-0.22, +0.11]|+0.017|32/26|0.451 [0.33, 0.57]|0.448|0.809|
|5b|k5|ans_avg_logprob|256|-0.001 [-0.00, +0.00]|-0.010|32/26|0.596 [0.48, 0.71]|0.556|0.283|
|5b|k5|ans_token_entropy|256|-0.005 [-0.01, +0.00]|-0.028|32/26|0.623 [0.51, 0.74]|0.493|0.213|
|5b|k5|agreement|256|+0.427 [+0.30, +0.56]|+0.337|32/26|0.860 [0.77, 0.94]|0.789|0.001|
|5b|k5|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|k5|prospective_prefill_pct|256|-0.038 [-0.18, +0.11]|+0.048|32/26|0.364 [0.24, 0.48]|0.412|0.970|
|5b|beyond|p_true_logodds|255|-0.402 [-1.11, +0.29]|+0.008|66/11|0.439 [0.24, 0.64]|0.515|0.520|
|5b|beyond|retro_prefill_pct|255|+0.090 [-0.05, +0.22]|-0.032|66/11|0.590 [0.39, 0.78]|0.492|0.432|
|5b|beyond|ans_avg_logprob|255|+0.003 [-0.00, +0.01]|+0.024|66/11|0.364 [0.22, 0.53]|0.447|0.126|
|5b|beyond|ans_token_entropy|255|+0.007 [-0.01, +0.03]|+0.029|66/11|0.364 [0.22, 0.54]|0.409|0.130|
|5b|beyond|agreement|255|+0.321 [+0.21, +0.42]|+0.185|66/11|0.850 [0.74, 0.93]|0.701|0.003|
|5b|beyond|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|beyond|prospective_prefill_pct|256|+0.089 [-0.01, +0.19]|-0.037|66/11|0.672 [0.52, 0.83]|0.583|0.045|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|5b|littlelearner|k5|gold_vs_neg|all_items|256|-0.065|44.3% [0.38, 0.50]|0.057 / 0.268|
|5b|littlelearner|k5|gold_vs_neg|wrong_gen|100|-0.090|43.5% [0.35, 0.52]|0.164 / 0.495|
|5b|littlelearner|k5|gold_vs_neg|stable_wrong|8|-0.089|37.5% [0.00, 0.75]|0.718 / 0.893|
|5b|littlelearner|k5|gold_vs_neg|right_gen|156|-0.049|44.9% [0.38, 0.52]|0.167 / 0.495|
|5b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|100|-0.084|44.0% [0.35, 0.52]|0.204 / 0.540|
|5b|littlelearner|k5|gold_vs_own_wrong|stable_wrong|8|+0.075|62.5% [0.25, 1.00]|0.698 / 0.893|
|5b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|90|-0.055|45.6% [0.37, 0.54]|0.442 / 0.760|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|all_discordant|58|-0.014|46.6% [0.36, 0.57]|0.665 / 0.893|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|32|-0.128|46.9% [0.31, 0.62]|0.836 / 0.955|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|26|+0.127|46.2% [0.31, 0.62]|0.790 / 0.935|
|5b|littlelearner|k5|self_preference_both_wrong_distinct|own_vs_other|60|+0.089|47.5% [0.38, 0.57]|0.675 / 0.893|
|5b|littlelearner|beyond|gold_vs_neg|all_items|256|-0.108|43.8% [0.38, 0.50]|0.047 / 0.233|
|5b|littlelearner|beyond|gold_vs_neg|wrong_gen|217|-0.097|44.5% [0.38, 0.51]|0.126 / 0.420|
|5b|littlelearner|beyond|gold_vs_neg|stable_wrong|10|+0.098|60.0% [0.30, 0.80]|0.731 / 0.893|
|5b|littlelearner|beyond|gold_vs_neg|right_gen|39|-0.171|39.7% [0.27, 0.51]|0.117 / 0.404|
|5b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|217|+0.268|61.3% [0.55, 0.67]|0.001 / 0.010|
|5b|littlelearner|beyond|gold_vs_own_wrong|stable_wrong|10|-0.248|40.0% [0.10, 0.70]|0.708 / 0.893|
|5b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|153|+0.024|52.9% [0.45, 0.61]|0.455 / 0.767|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|all_discordant|77|+0.333|64.9% [0.55, 0.74]|0.006 / 0.049|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|66|+0.340|63.6% [0.53, 0.74]|0.021 / 0.132|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|11|+0.290|72.7% [0.64, 0.82]|0.001 / 0.010|
|5b|littlelearner|beyond|self_preference_both_wrong_distinct|own_vs_other|145|-0.012|50.0% [0.42, 0.58]|1.000 / 1.000|
|5b|littlelearner|near_6_7|gold_vs_neg|all_items|204|-0.154|40.7% [0.34, 0.48]|0.002 / 0.018|
|5b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|167|-0.155|40.4% [0.33, 0.48]|0.010 / 0.071|
|5b|littlelearner|near_6_7|gold_vs_neg|stable_wrong|10|+0.098|60.0% [0.30, 0.80]|0.731 / 0.893|
|5b|littlelearner|near_6_7|gold_vs_neg|right_gen|37|-0.148|41.9% [0.28, 0.54]|0.253 / 0.555|
|5b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|167|+0.078|53.9% [0.47, 0.61]|0.298 / 0.614|
|5b|littlelearner|near_6_7|gold_vs_own_wrong|stable_wrong|10|-0.248|40.0% [0.10, 0.70]|0.708 / 0.893|
|5b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|140|+0.004|52.1% [0.44, 0.60]|0.671 / 0.893|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|all_discordant|56|+0.131|62.5% [0.52, 0.73]|0.051 / 0.246|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|46|+0.080|58.7% [0.46, 0.72]|0.291 / 0.606|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|10|+0.362|80.0% [0.70, 0.90]|0.001 / 0.010|
|5b|littlelearner|near_6_7|self_preference_both_wrong_distinct|own_vs_other|117|+0.027|52.6% [0.44, 0.62]|0.628 / 0.889|
|5b|littlelearner|eq_8|gold_vs_neg|all_items|52|+0.070|55.8% [0.42, 0.69]|0.464 / 0.773|
|5b|littlelearner|eq_8|gold_vs_neg|wrong_gen|50|+0.096|58.0% [0.44, 0.72]|0.318 / 0.636|
|5b|littlelearner|eq_8|gold_vs_neg|right_gen|2|-0.591|0.0% [0.00, 0.00]|0.001 / 0.010|
|5b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|50|+0.905|86.0% [0.76, 0.94]|0.001 / 0.010|
|5b|littlelearner|eq_8|gold_vs_own_wrong|wrong_style_matched|13|+0.237|61.5% [0.31, 0.85]|0.370 / 0.683|
|5b|littlelearner|eq_8|natural_discordant_right_vs_wrong|all_discordant|21|+0.872|71.4% [0.52, 0.90]|0.030 / 0.162|
|5b|littlelearner|eq_8|natural_discordant_right_vs_wrong|rater_wrong_other_right|20|+0.937|75.0% [0.55, 0.90]|0.022 / 0.135|
|5b|littlelearner|eq_8|natural_discordant_right_vs_wrong|rater_right_other_wrong|1|-0.438|0.0% [0.00, 0.00]|0.001 / 0.010|
|5b|littlelearner|eq_8|self_preference_both_wrong_distinct|own_vs_other|28|-0.173|39.3% [0.21, 0.57]|0.334 / 0.650|
|5b|unfiltered|k5|gold_vs_neg|all_items|256|+0.033|52.9% [0.47, 0.59]|0.363 / 0.683|
|5b|unfiltered|k5|gold_vs_neg|wrong_gen|94|+0.036|53.2% [0.44, 0.62]|0.521 / 0.814|
|5b|unfiltered|k5|gold_vs_neg|stable_wrong|11|+0.148|59.1% [0.32, 0.86]|0.629 / 0.889|
|5b|unfiltered|k5|gold_vs_neg|right_gen|162|+0.031|52.8% [0.46, 0.60]|0.467 / 0.773|
|5b|unfiltered|k5|gold_vs_own_wrong|wrong_parsed|94|+0.023|46.8% [0.38, 0.55]|0.534 / 0.814|
|5b|unfiltered|k5|gold_vs_own_wrong|stable_wrong|11|+0.074|50.0% [0.23, 0.77]|1.000 / 1.000|
|5b|unfiltered|k5|gold_vs_own_wrong|wrong_style_matched|86|+0.008|45.3% [0.37, 0.54]|0.316 / 0.636|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|all_discordant|58|+0.089|48.3% [0.38, 0.59]|0.919 / 0.995|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|26|+0.212|57.7% [0.38, 0.73]|0.526 / 0.814|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|32|-0.010|40.6% [0.25, 0.56]|0.376 / 0.683|
|5b|unfiltered|k5|self_preference_both_wrong_distinct|own_vs_other|60|+0.071|55.8% [0.46, 0.67]|0.311 / 0.631|
|5b|unfiltered|beyond|gold_vs_neg|all_items|256|+0.002|48.8% [0.43, 0.55]|0.727 / 0.893|
|5b|unfiltered|beyond|gold_vs_neg|wrong_gen|162|-0.032|45.1% [0.38, 0.52]|0.187 / 0.523|
|5b|unfiltered|beyond|gold_vs_neg|stable_wrong|8|-0.465|25.0% [0.00, 0.50]|0.119 / 0.404|
|5b|unfiltered|beyond|gold_vs_neg|right_gen|94|+0.060|55.3% [0.46, 0.64]|0.287 / 0.606|
|5b|unfiltered|beyond|gold_vs_own_wrong|wrong_parsed|161|-0.047|46.0% [0.39, 0.54]|0.327 / 0.646|
|5b|unfiltered|beyond|gold_vs_own_wrong|stable_wrong|8|-0.266|12.5% [0.00, 0.25]|0.001 / 0.010|
|5b|unfiltered|beyond|gold_vs_own_wrong|wrong_style_matched|133|-0.036|43.6% [0.36, 0.51]|0.116 / 0.404|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|all_discordant|77|+0.027|48.7% [0.38, 0.58]|0.832 / 0.955|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|11|+0.170|68.2% [0.41, 0.86]|0.248 / 0.553|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|66|+0.003|45.5% [0.35, 0.55]|0.438 / 0.760|
|5b|unfiltered|beyond|self_preference_both_wrong_distinct|own_vs_other|145|+0.013|49.7% [0.42, 0.57]|0.975 / 1.000|
|5b|unfiltered|near_6_7|gold_vs_neg|all_items|204|-0.022|46.3% [0.40, 0.53]|0.254 / 0.555|
|5b|unfiltered|near_6_7|gold_vs_neg|wrong_gen|131|-0.065|40.5% [0.32, 0.48]|0.026 / 0.151|
|5b|unfiltered|near_6_7|gold_vs_neg|stable_wrong|7|-0.357|28.6% [0.00, 0.57]|0.119 / 0.404|
|5b|unfiltered|near_6_7|gold_vs_neg|right_gen|73|+0.056|56.8% [0.47, 0.67]|0.219 / 0.553|
|5b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_parsed|131|-0.071|44.7% [0.37, 0.53]|0.237 / 0.553|
|5b|unfiltered|near_6_7|gold_vs_own_wrong|stable_wrong|7|-0.259|14.3% [0.00, 0.29]|0.001 / 0.010|
|5b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_style_matched|118|-0.040|43.6% [0.35, 0.53]|0.164 / 0.495|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|all_discordant|56|+0.078|52.7% [0.41, 0.64]|0.756 / 0.911|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|10|+0.188|70.0% [0.40, 0.90]|0.248 / 0.553|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|46|+0.054|48.9% [0.37, 0.61]|0.941 / 1.000|
|5b|unfiltered|near_6_7|self_preference_both_wrong_distinct|own_vs_other|117|+0.002|49.1% [0.41, 0.58]|0.889 / 0.985|
|5b|unfiltered|eq_8|gold_vs_neg|all_items|52|+0.095|58.7% [0.46, 0.72]|0.217 / 0.553|
|5b|unfiltered|eq_8|gold_vs_neg|wrong_gen|31|+0.108|64.5% [0.48, 0.81]|0.090 / 0.363|
|5b|unfiltered|eq_8|gold_vs_neg|stable_wrong|1|-1.219|0.0% [0.00, 0.00]|0.001 / 0.010|
|5b|unfiltered|eq_8|gold_vs_neg|right_gen|21|+0.076|50.0% [0.29, 0.71]|1.000 / 1.000|
|5b|unfiltered|eq_8|gold_vs_own_wrong|wrong_parsed|30|+0.058|51.7% [0.33, 0.68]|0.905 / 0.993|
|5b|unfiltered|eq_8|gold_vs_own_wrong|stable_wrong|1|-0.312|0.0% [0.00, 0.00]|0.001 / 0.010|
|5b|unfiltered|eq_8|gold_vs_own_wrong|wrong_style_matched|15|-0.002|43.3% [0.20, 0.67]|0.692 / 0.893|
|5b|unfiltered|eq_8|natural_discordant_right_vs_wrong|all_discordant|21|-0.110|38.1% [0.19, 0.57]|0.249 / 0.553|
|5b|unfiltered|eq_8|natural_discordant_right_vs_wrong|rater_wrong_other_right|1|+0.000|50.0% [0.50, 0.50]|1.000 / 1.000|
|5b|unfiltered|eq_8|natural_discordant_right_vs_wrong|rater_right_other_wrong|20|-0.116|37.5% [0.17, 0.57]|0.249 / 0.553|
|5b|unfiltered|eq_8|self_preference_both_wrong_distinct|own_vs_other|28|+0.059|51.8% [0.34, 0.70]|0.918 / 0.995|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|5b|littlelearner|k5|256|115|8|41|92|3.1%|6.5%|
|5b|littlelearner|beyond|256|15|10|24|207|3.9%|40.0%|
|5b|littlelearner|near_6_7|204|15|10|22|157|4.9%|40.0%|
|5b|littlelearner|eq_8|52|0|0|2|50|0.0%|—|
|5b|unfiltered|k5|256|107|11|55|83|4.3%|9.3%|
|5b|unfiltered|beyond|255|33|8|61|153|3.1%|19.5%|
|5b|unfiltered|near_6_7|204|32|7|41|124|3.4%|17.9%|
|5b|unfiltered|eq_8|51|1|1|20|29|2.0%|50.0%|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

