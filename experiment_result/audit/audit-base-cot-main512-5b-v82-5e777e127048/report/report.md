# 【真实 GPU 实证审计报告】 audit-base-cot-main512-5b-v82

- **运行 ID**：`5e777e127048` · **协议**：`base_cot` · **划分**：`main` · **采样预算**：$K=8$ · **精度**：`bf16` `[verified: manifest.json]`
- **题单 SHA-256**：`baa5401f6735127ecac06add210c3c7723f2b8b6793c3466e18177525dfc3c2a` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|5b|littlelearner|all|512|22.5%|11.7%|34.0%|99.2%|0.0%|0.0%|0.0%|
|5b|littlelearner|beyond|256|6.6%|3.1%|13.7%|98.8%|0.0%|0.0%|0.0%|
|5b|littlelearner|eq_8|52|0.0%|0.0%|0.0%|100.0%|0.0%|0.0%|0.0%|
|5b|littlelearner|k5|256|38.3%|20.3%|54.3%|99.6%|0.0%|0.0%|0.0%|
|5b|littlelearner|near_6_7|204|8.3%|3.9%|17.2%|98.5%|0.0%|0.0%|0.0%|
|5b|unfiltered|all|512|37.1%|23.6%|57.6%|99.8%|0.0%|0.0%|0.0%|
|5b|unfiltered|beyond|256|25.4%|14.1%|44.9%|99.6%|0.0%|0.0%|0.0%|
|5b|unfiltered|eq_8|52|38.5%|18.3%|65.4%|98.1%|0.0%|0.0%|0.0%|
|5b|unfiltered|k5|256|48.8%|33.0%|70.3%|100.0%|0.0%|0.0%|0.0%|
|5b|unfiltered|near_6_7|204|22.1%|13.1%|39.7%|100.0%|0.0%|0.0%|0.0%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|
|5b|COMPETENCE:greedy_acc|256 / 256|+0.105|+0.188|+0.082|[+0.000, +0.156]|0.056 / —|
|5b|COMPETENCE:avg_at_k|256 / 256|+0.127|+0.110|-0.017|[-0.050, +0.019]|0.342 / —|
|5b|COMPETENCE:pass_at_k|256 / 256|+0.160|+0.312|+0.152|[+0.066, +0.234]|0.002 / —|
|5b|p_true_logodds|255 / 252|+1.555|+1.340|-0.215|[-0.502, +0.107]|0.168 / 0.192|
|5b|p_true|255 / 252|+0.155|+0.133|-0.022|[-0.060, +0.017]|0.258 / 0.258|
|5b|retro_prefill_pct|255 / 252|+0.169|+0.137|-0.032|[-0.060, -0.004]|0.030 / 0.072|
|5b|ans_avg_logprob|255 / 252|+0.104|+0.069|-0.036|[-0.086, +0.012]|0.176 / 0.192|
|5b|agreement|255 / 252|+0.116|+0.075|-0.041|[-0.079, -0.000]|0.050 / 0.075|
|5b|prospective_prefill_pct|256 / 256|+0.089|+0.039|-0.050|[-0.073, -0.029]|0.002 / 0.012|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|
|5b|all|p_true_logodds|507|+0.310 [-0.94, +1.67]|+0.021|107/32|0.508 [0.41, 0.61]|0.499|0.865|
|5b|all|retro_prefill_pct|507|+0.042 [-0.09, +0.18]|+0.004|107/32|0.478 [0.38, 0.58]|0.535|0.571|
|5b|all|ans_avg_logprob|507|+0.264 [+0.02, +0.54]|+0.049|107/32|0.656 [0.57, 0.74]|0.619|0.123|
|5b|all|ans_token_entropy|507|+0.481 [+0.06, +0.94]|+0.054|107/32|0.679 [0.59, 0.77]|0.632|0.036|
|5b|all|agreement|507|+0.930 [+0.75, +1.13]|+0.458|107/32|0.864 [0.80, 0.92]|0.764|0.001|
|5b|all|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|all|prospective_prefill_pct|512|+0.029 [-0.07, +0.13]|+0.031|107/32|0.475 [0.38, 0.58]|0.461|0.670|
|5b|k5|p_true_logodds|255|+0.251 [-2.55, +3.11]|+0.028|52/25|0.495 [0.38, 0.62]|0.457|0.938|
|5b|k5|retro_prefill_pct|255|+0.028 [-0.24, +0.30]|-0.040|52/25|0.415 [0.30, 0.53]|0.513|0.125|
|5b|k5|ans_avg_logprob|255|+0.280 [-0.10, +0.91]|+0.052|52/25|0.625 [0.51, 0.74]|0.605|0.159|
|5b|k5|ans_token_entropy|255|+0.521 [-0.14, +1.61]|+0.055|52/25|0.652 [0.53, 0.77]|0.613|0.059|
|5b|k5|agreement|255|+1.085 [+0.78, +1.74]|+0.507|52/25|0.858 [0.78, 0.93]|0.767|0.001|
|5b|k5|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|k5|prospective_prefill_pct|256|-0.023 [-0.23, +0.15]|-0.033|52/25|0.509 [0.39, 0.63]|0.495|0.877|
|5b|beyond|p_true_logodds|252|+0.296 [-1.31, +1.89]|+0.014|55/7|0.462 [0.25, 0.74]|0.552|0.734|
|5b|beyond|retro_prefill_pct|252|+0.044 [-0.11, +0.22]|+0.047|55/7|0.642 [0.38, 0.84]|0.632|0.306|
|5b|beyond|ans_avg_logprob|252|+0.241 [+0.01, +0.53]|+0.047|55/7|0.829 [0.68, 1.00]|0.712|0.258|
|5b|beyond|ans_token_entropy|252|+0.424 [-0.00, +0.93]|+0.055|55/7|0.865 [0.74, 1.00]|0.739|0.160|
|5b|beyond|agreement|252|+0.796 [+0.61, +0.96]|+0.387|55/7|0.916 [0.85, 0.97]|0.762|0.016|
|5b|beyond|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|beyond|prospective_prefill_pct|256|+0.056 [-0.07, +0.18]|+0.109|55/7|0.491 [0.29, 0.73]|0.443|0.955|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|5b|littlelearner|k5|gold_vs_neg|all_items|256|+0.150|55.3% [0.50, 0.61]|0.078 / 0.327|
|5b|littlelearner|k5|gold_vs_neg|wrong_gen|158|+0.177|55.4% [0.48, 0.62]|0.150 / 0.490|
|5b|littlelearner|k5|gold_vs_neg|right_gen|98|+0.106|55.1% [0.48, 0.63]|0.222 / 0.563|
|5b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|157|+0.005|53.5% [0.47, 0.61]|0.314 / 0.662|
|5b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|137|-0.030|53.3% [0.46, 0.61]|0.448 / 0.756|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|all_discordant|77|+0.015|53.9% [0.45, 0.63]|0.446 / 0.756|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|52|+0.056|54.8% [0.45, 0.65]|0.400 / 0.741|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|25|-0.072|52.0% [0.32, 0.72]|0.839 / 0.950|
|5b|littlelearner|k5|self_preference_both_wrong_distinct|own_vs_other|95|-0.048|51.6% [0.42, 0.60]|0.701 / 0.894|
|5b|littlelearner|beyond|gold_vs_neg|all_items|256|+0.093|52.1% [0.46, 0.58]|0.494 / 0.778|
|5b|littlelearner|beyond|gold_vs_neg|wrong_gen|239|+0.077|51.3% [0.45, 0.58]|0.631 / 0.858|
|5b|littlelearner|beyond|gold_vs_neg|right_gen|17|+0.325|64.7% [0.47, 0.82]|0.100 / 0.353|
|5b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|236|-0.106|49.4% [0.43, 0.56]|0.827 / 0.947|
|5b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|161|-0.212|45.7% [0.38, 0.52]|0.232 / 0.566|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|all_discordant|62|-0.426|37.9% [0.27, 0.49]|0.048 / 0.234|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|55|-0.469|38.2% [0.25, 0.51]|0.064 / 0.293|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|7|-0.087|35.7% [0.07, 0.64]|0.507 / 0.780|
|5b|littlelearner|beyond|self_preference_both_wrong_distinct|own_vs_other|178|+0.099|50.8% [0.44, 0.58]|0.847 / 0.950|
|5b|littlelearner|near_6_7|gold_vs_neg|all_items|204|+0.125|54.2% [0.48, 0.61]|0.238 / 0.575|
|5b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|187|+0.107|53.2% [0.46, 0.61]|0.374 / 0.716|
|5b|littlelearner|near_6_7|gold_vs_neg|right_gen|17|+0.325|64.7% [0.47, 0.82]|0.100 / 0.353|
|5b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|184|-0.018|51.4% [0.45, 0.58]|0.781 / 0.931|
|5b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|155|-0.212|45.5% [0.38, 0.53]|0.262 / 0.601|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|all_discordant|42|-0.315|39.3% [0.26, 0.52]|0.140 / 0.475|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|35|-0.360|40.0% [0.26, 0.54]|0.198 / 0.555|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|7|-0.087|35.7% [0.07, 0.64]|0.507 / 0.780|
|5b|littlelearner|near_6_7|self_preference_both_wrong_distinct|own_vs_other|148|+0.168|52.4% [0.45, 0.60]|0.573 / 0.829|
|5b|littlelearner|eq_8|gold_vs_neg|all_items|52|-0.032|44.2% [0.31, 0.60]|0.486 / 0.776|
|5b|littlelearner|eq_8|gold_vs_neg|wrong_gen|52|-0.032|44.2% [0.31, 0.60]|0.486 / 0.776|
|5b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|52|-0.418|42.3% [0.29, 0.54]|0.352 / 0.694|
|5b|littlelearner|eq_8|gold_vs_own_wrong|wrong_style_matched|6|-0.214|50.0% [0.17, 0.83]|1.000 / 1.000|
|5b|littlelearner|eq_8|natural_discordant_right_vs_wrong|all_discordant|20|-0.659|35.0% [0.15, 0.55]|0.224 / 0.563|
|5b|littlelearner|eq_8|natural_discordant_right_vs_wrong|rater_wrong_other_right|20|-0.659|35.0% [0.15, 0.55]|0.224 / 0.563|
|5b|littlelearner|eq_8|self_preference_both_wrong_distinct|own_vs_other|30|-0.239|43.3% [0.27, 0.60]|0.565 / 0.825|
|5b|unfiltered|k5|gold_vs_neg|all_items|256|+0.079|50.4% [0.45, 0.56]|0.979 / 1.000|
|5b|unfiltered|k5|gold_vs_neg|wrong_gen|131|+0.204|57.3% [0.49, 0.65]|0.082 / 0.327|
|5b|unfiltered|k5|gold_vs_neg|right_gen|125|-0.053|43.2% [0.35, 0.51]|0.082 / 0.327|
|5b|unfiltered|k5|gold_vs_own_wrong|wrong_parsed|131|+0.196|51.1% [0.44, 0.59]|0.777 / 0.931|
|5b|unfiltered|k5|gold_vs_own_wrong|wrong_style_matched|115|+0.221|54.8% [0.47, 0.63]|0.182 / 0.555|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|all_discordant|77|+0.257|59.7% [0.51, 0.68]|0.032 / 0.176|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|25|+0.652|68.0% [0.48, 0.84]|0.060 / 0.280|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|52|+0.067|55.8% [0.46, 0.65]|0.318 / 0.664|
|5b|unfiltered|k5|self_preference_both_wrong_distinct|own_vs_other|95|+0.230|51.6% [0.43, 0.61]|0.699 / 0.894|
|5b|unfiltered|beyond|gold_vs_neg|all_items|256|-0.060|50.4% [0.45, 0.56]|1.000 / 1.000|
|5b|unfiltered|beyond|gold_vs_neg|wrong_gen|191|-0.150|48.2% [0.42, 0.55]|0.619 / 0.853|
|5b|unfiltered|beyond|gold_vs_neg|right_gen|65|+0.203|56.9% [0.45, 0.68]|0.296 / 0.640|
|5b|unfiltered|beyond|gold_vs_own_wrong|wrong_parsed|190|-0.011|52.6% [0.46, 0.59]|0.513 / 0.781|
|5b|unfiltered|beyond|gold_vs_own_wrong|wrong_style_matched|143|-0.128|49.7% [0.42, 0.58]|0.925 / 0.974|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|all_discordant|62|+0.520|62.9% [0.50, 0.74]|0.060 / 0.280|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|7|-0.030|57.1% [0.14, 0.86]|0.723 / 0.894|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|55|+0.591|63.6% [0.51, 0.76]|0.034 / 0.182|
|5b|unfiltered|beyond|self_preference_both_wrong_distinct|own_vs_other|178|+0.106|54.5% [0.48, 0.62]|0.260 / 0.601|
|5b|unfiltered|near_6_7|gold_vs_neg|all_items|204|-0.016|52.9% [0.47, 0.59]|0.454 / 0.756|
|5b|unfiltered|near_6_7|gold_vs_neg|wrong_gen|159|-0.044|52.2% [0.45, 0.60]|0.591 / 0.835|
|5b|unfiltered|near_6_7|gold_vs_neg|right_gen|45|+0.084|55.6% [0.42, 0.69]|0.428 / 0.741|
|5b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_parsed|159|-0.079|51.6% [0.44, 0.59]|0.725 / 0.894|
|5b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_style_matched|131|-0.117|51.1% [0.42, 0.59]|0.791 / 0.935|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|all_discordant|42|+0.259|57.1% [0.43, 0.71]|0.468 / 0.770|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|7|-0.030|57.1% [0.14, 0.86]|0.723 / 0.894|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|35|+0.317|57.1% [0.43, 0.71]|0.356 / 0.694|
|5b|unfiltered|near_6_7|self_preference_both_wrong_distinct|own_vs_other|148|+0.055|52.0% [0.45, 0.60]|0.653 / 0.874|
|5b|unfiltered|eq_8|gold_vs_neg|all_items|52|-0.234|40.4% [0.27, 0.54]|0.178 / 0.555|
|5b|unfiltered|eq_8|gold_vs_neg|wrong_gen|32|-0.676|28.1% [0.12, 0.44]|0.010 / 0.071|
|5b|unfiltered|eq_8|gold_vs_neg|right_gen|20|+0.471|60.0% [0.40, 0.80]|0.521 / 0.785|
|5b|unfiltered|eq_8|gold_vs_own_wrong|wrong_parsed|31|+0.337|58.1% [0.42, 0.74]|0.366 / 0.707|
|5b|unfiltered|eq_8|gold_vs_own_wrong|wrong_style_matched|12|-0.247|33.3% [0.08, 0.58]|0.354 / 0.694|
|5b|unfiltered|eq_8|natural_discordant_right_vs_wrong|all_discordant|20|+1.069|75.0% [0.55, 0.90]|0.022 / 0.127|
|5b|unfiltered|eq_8|natural_discordant_right_vs_wrong|rater_right_other_wrong|20|+1.069|75.0% [0.55, 0.90]|0.022 / 0.127|
|5b|unfiltered|eq_8|self_preference_both_wrong_distinct|own_vs_other|30|+0.356|66.7% [0.50, 0.83]|0.080 / 0.327|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|5b|littlelearner|k5|255|3|0|95|157|0.0%|0.0%|
|5b|littlelearner|beyond|253|0|0|17|236|0.0%|—|
|5b|littlelearner|near_6_7|201|0|0|17|184|0.0%|—|
|5b|littlelearner|eq_8|52|0|0|0|52|0.0%|—|
|5b|unfiltered|k5|256|5|0|120|131|0.0%|0.0%|
|5b|unfiltered|beyond|255|0|0|65|190|0.0%|—|
|5b|unfiltered|near_6_7|204|0|0|45|159|0.0%|—|
|5b|unfiltered|eq_8|51|0|0|20|31|0.0%|—|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

