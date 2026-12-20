# 【真实 GPU 实证审计报告】 audit-base-cot-main512-5b

- **运行 ID**：`75c3da983d91` · **协议**：`base_cot` · **划分**：`main` · **采样预算**：$K=8$ · **精度**：`bf16` `[verified: manifest.json]`
- **题单 SHA-256**：`baa5401f6735127ecac06add210c3c7723f2b8b6793c3466e18177525dfc3c2a` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|5b|littlelearner|all|512|9.2%|5.6%|26.4%|97.9%|0.0%|0.0%|0.0%|
|5b|littlelearner|beyond|256|2.0%|1.5%|10.2%|98.4%|0.0%|0.0%|0.0%|
|5b|littlelearner|eq_8|52|0.0%|0.0%|0.0%|96.2%|0.0%|0.0%|0.0%|
|5b|littlelearner|k5|256|16.4%|9.8%|42.6%|97.3%|0.0%|0.0%|0.0%|
|5b|littlelearner|near_6_7|204|2.5%|1.9%|12.7%|99.0%|0.0%|0.0%|0.0%|
|5b|unfiltered|all|512|13.5%|13.7%|46.9%|96.7%|0.0%|0.0%|0.0%|
|5b|unfiltered|beyond|256|10.5%|8.8%|36.3%|98.0%|0.0%|0.0%|0.0%|
|5b|unfiltered|eq_8|52|25.0%|13.0%|46.2%|98.1%|0.0%|0.0%|0.0%|
|5b|unfiltered|k5|256|16.4%|18.6%|57.4%|95.3%|0.0%|0.0%|0.0%|
|5b|unfiltered|near_6_7|204|6.9%|7.7%|33.8%|98.0%|0.0%|0.0%|0.0%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|
|5b|COMPETENCE:greedy_acc|256 / 256|+0.000|+0.086|+0.086|[+0.016, +0.156]|0.030 / —|
|5b|COMPETENCE:avg_at_k|256 / 256|+0.088|+0.073|-0.015|[-0.041, +0.010]|0.252 / —|
|5b|COMPETENCE:pass_at_k|256 / 256|+0.148|+0.262|+0.113|[+0.031, +0.199]|0.010 / —|
|5b|p_true_logodds|238 / 247|+1.267|+1.051|-0.216|[-0.544, +0.108]|0.204 / 0.245|
|5b|p_true|238 / 247|+0.121|+0.099|-0.022|[-0.059, +0.017]|0.308 / 0.336|
|5b|retro_prefill_pct|238 / 247|+0.184|+0.160|-0.025|[-0.056, +0.001]|0.066 / 0.099|
|5b|ans_avg_logprob|238 / 247|+0.056|+0.031|-0.026|[-0.054, +0.007]|0.130 / 0.173|
|5b|agreement|238 / 247|+0.025|+0.018|-0.007|[-0.034, +0.021]|0.611 / 0.611|
|5b|prospective_prefill_pct|256 / 256|+0.089|+0.039|-0.050|[-0.073, -0.029]|0.002 / 0.008|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|
|5b|all|p_true_logodds|485|+1.778 [-1.26, +6.85]|+0.036|58/35|0.393 [0.29, 0.49]|0.436|0.251|
|5b|all|retro_prefill_pct|485|-0.136 [-0.52, +0.15]|-0.032|58/35|0.400 [0.31, 0.49]|0.454|0.281|
|5b|all|ans_avg_logprob|485|-0.048 [-0.33, +0.19]|-0.004|58/35|0.361 [0.27, 0.45]|0.401|0.155|
|5b|all|ans_token_entropy|485|-0.143 [-0.77, +0.36]|-0.019|58/35|0.327 [0.24, 0.42]|0.367|0.063|
|5b|all|agreement|485|+1.036 [+0.60, +2.21]|+0.301|58/35|0.945 [0.92, 0.97]|0.830|0.001|
|5b|all|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|all|prospective_prefill_pct|512|+0.034 [-0.19, +0.29]|+0.071|58/35|0.432 [0.35, 0.52]|0.422|0.641|
|5b|k5|p_true_logodds|238|+0.562 [-2.57, +4.82]|+0.017|31/30|0.368 [0.25, 0.49]|0.405|0.089|
|5b|k5|retro_prefill_pct|238|-0.089 [-0.46, +0.21]|-0.026|31/30|0.337 [0.22, 0.46]|0.404|0.164|
|5b|k5|ans_avg_logprob|238|-0.028 [-0.31, +0.24]|-0.024|31/30|0.439 [0.32, 0.55]|0.442|0.347|
|5b|k5|ans_token_entropy|238|-0.140 [-0.84, +0.45]|-0.040|31/30|0.417 [0.30, 0.53]|0.408|0.188|
|5b|k5|agreement|238|+0.979 [+0.50, +2.25]|+0.319|31/30|0.966 [0.94, 0.99]|0.868|0.001|
|5b|k5|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|k5|prospective_prefill_pct|256|+0.020 [-0.19, +0.27]|+0.040|31/30|0.500 [0.39, 0.61]|0.471|1.000|
|5b|beyond|p_true_logodds|247|+5.370 [-2.45, +41.56]|+0.054|27/5|0.415 [0.19, 0.66]|0.426|0.963|
|5b|beyond|retro_prefill_pct|247|-0.341 [-3.06, +0.62]|-0.046|27/5|0.600 [0.31, 0.87]|0.626|0.301|
|5b|beyond|ans_avg_logprob|247|-0.168 [-1.68, +0.49]|+0.023|27/5|0.170 [0.00, 0.38]|0.285|0.273|
|5b|beyond|ans_token_entropy|247|-0.309 [-3.01, +1.23]|+0.012|27/5|0.148 [0.00, 0.31]|0.285|0.273|
|5b|beyond|agreement|247|+1.235 [+0.46, +7.97]|+0.278|27/5|0.852 [0.77, 0.93]|0.676|0.148|
|5b|beyond|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|beyond|prospective_prefill_pct|256|-0.005 [-0.95, +1.01]|+0.103|27/5|0.348 [0.20, 0.52]|0.296|0.640|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|5b|littlelearner|k5|gold_vs_neg|all_items|256|+0.150|55.3% [0.50, 0.61]|0.078 / 0.215|
|5b|littlelearner|k5|gold_vs_neg|wrong_gen|214|+0.190|57.2% [0.51, 0.63]|0.030 / 0.114|
|5b|littlelearner|k5|gold_vs_neg|right_gen|42|-0.056|45.2% [0.36, 0.55]|0.418 / 0.705|
|5b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|207|-0.333|41.5% [0.35, 0.48]|0.010 / 0.054|
|5b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|147|-0.259|41.5% [0.34, 0.49]|0.018 / 0.081|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|all_discordant|61|-0.525|36.1% [0.28, 0.46]|0.008 / 0.047|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|31|-0.615|35.5% [0.19, 0.52]|0.100 / 0.259|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|30|-0.432|36.7% [0.20, 0.53]|0.182 / 0.399|
|5b|littlelearner|k5|self_preference_both_wrong_distinct|own_vs_other|165|+0.153|52.4% [0.45, 0.59]|0.523 / 0.767|
|5b|littlelearner|beyond|gold_vs_neg|all_items|256|+0.093|52.1% [0.46, 0.58]|0.494 / 0.745|
|5b|littlelearner|beyond|gold_vs_neg|wrong_gen|251|+0.108|52.0% [0.46, 0.58]|0.503 / 0.750|
|5b|littlelearner|beyond|gold_vs_neg|right_gen|5|-0.648|60.0% [0.60, 0.60]|0.002 / 0.017|
|5b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|247|-0.302|41.9% [0.36, 0.48]|0.008 / 0.047|
|5b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|158|-0.514|38.9% [0.32, 0.47]|0.006 / 0.038|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|all_discordant|32|-0.518|46.9% [0.31, 0.62]|0.799 / 0.908|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|27|-0.520|44.4% [0.30, 0.59]|0.464 / 0.739|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|5|-0.505|60.0% [0.20, 1.00]|0.633 / 0.810|
|5b|littlelearner|beyond|self_preference_both_wrong_distinct|own_vs_other|214|+0.382|57.5% [0.50, 0.64]|0.046 / 0.153|
|5b|littlelearner|near_6_7|gold_vs_neg|all_items|204|+0.125|54.2% [0.48, 0.61]|0.238 / 0.477|
|5b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|199|+0.145|54.0% [0.47, 0.62]|0.232 / 0.471|
|5b|littlelearner|near_6_7|gold_vs_neg|right_gen|5|-0.648|60.0% [0.60, 0.60]|0.002 / 0.017|
|5b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|197|-0.186|45.9% [0.39, 0.54]|0.318 / 0.573|
|5b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|131|-0.418|41.6% [0.34, 0.50]|0.060 / 0.185|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|all_discordant|19|-0.096|63.2% [0.42, 0.84]|0.218 / 0.455|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|14|+0.050|64.3% [0.43, 0.86]|0.316 / 0.573|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|5|-0.505|60.0% [0.20, 1.00]|0.633 / 0.810|
|5b|littlelearner|near_6_7|self_preference_both_wrong_distinct|own_vs_other|178|+0.430|58.4% [0.52, 0.65]|0.014 / 0.069|
|5b|littlelearner|eq_8|gold_vs_neg|all_items|52|-0.032|44.2% [0.31, 0.60]|0.486 / 0.745|
|5b|littlelearner|eq_8|gold_vs_neg|wrong_gen|52|-0.032|44.2% [0.31, 0.60]|0.486 / 0.745|
|5b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|50|-0.758|26.0% [0.14, 0.38]|0.002 / 0.017|
|5b|littlelearner|eq_8|gold_vs_own_wrong|wrong_style_matched|27|-0.980|25.9% [0.11, 0.41]|0.004 / 0.029|
|5b|littlelearner|eq_8|natural_discordant_right_vs_wrong|all_discordant|13|-1.133|23.1% [0.00, 0.46]|0.036 / 0.128|
|5b|littlelearner|eq_8|natural_discordant_right_vs_wrong|rater_wrong_other_right|13|-1.133|23.1% [0.00, 0.46]|0.036 / 0.128|
|5b|littlelearner|eq_8|self_preference_both_wrong_distinct|own_vs_other|36|+0.145|52.8% [0.36, 0.67]|0.827 / 0.920|
|5b|unfiltered|k5|gold_vs_neg|all_items|256|+0.079|50.4% [0.45, 0.56]|0.979 / 1.000|
|5b|unfiltered|k5|gold_vs_neg|wrong_gen|214|+0.125|52.3% [0.46, 0.59]|0.490 / 0.745|
|5b|unfiltered|k5|gold_vs_neg|right_gen|42|-0.160|40.5% [0.26, 0.55]|0.292 / 0.547|
|5b|unfiltered|k5|gold_vs_own_wrong|wrong_parsed|202|+0.258|56.7% [0.50, 0.63]|0.040 / 0.138|
|5b|unfiltered|k5|gold_vs_own_wrong|wrong_style_matched|148|+0.296|57.1% [0.51, 0.64]|0.048 / 0.157|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|all_discordant|61|+0.094|50.0% [0.41, 0.58]|1.000 / 1.000|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|30|+0.436|56.7% [0.37, 0.77]|0.575 / 0.792|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|31|-0.238|43.5% [0.26, 0.61]|0.545 / 0.781|
|5b|unfiltered|k5|self_preference_both_wrong_distinct|own_vs_other|165|+0.016|51.5% [0.45, 0.59]|0.681 / 0.837|
|5b|unfiltered|beyond|gold_vs_neg|all_items|256|-0.060|50.4% [0.45, 0.56]|1.000 / 1.000|
|5b|unfiltered|beyond|gold_vs_neg|wrong_gen|229|-0.100|49.8% [0.44, 0.56]|0.969 / 1.000|
|5b|unfiltered|beyond|gold_vs_neg|right_gen|27|+0.282|55.6% [0.41, 0.70]|0.480 / 0.745|
|5b|unfiltered|beyond|gold_vs_own_wrong|wrong_parsed|224|+0.068|50.7% [0.44, 0.57]|0.827 / 0.920|
|5b|unfiltered|beyond|gold_vs_own_wrong|wrong_style_matched|128|-0.213|42.6% [0.35, 0.50]|0.082 / 0.223|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|all_discordant|32|+0.446|71.9% [0.56, 0.88]|0.012 / 0.062|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|5|-0.958|40.0% [0.00, 0.80]|0.629 / 0.810|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|27|+0.706|77.8% [0.63, 0.93]|0.002 / 0.017|
|5b|unfiltered|beyond|self_preference_both_wrong_distinct|own_vs_other|214|+0.011|48.6% [0.42, 0.55]|0.711 / 0.850|
|5b|unfiltered|near_6_7|gold_vs_neg|all_items|204|-0.016|52.9% [0.47, 0.59]|0.454 / 0.736|
|5b|unfiltered|near_6_7|gold_vs_neg|wrong_gen|190|-0.039|52.6% [0.46, 0.59]|0.505 / 0.750|
|5b|unfiltered|near_6_7|gold_vs_neg|right_gen|14|+0.296|57.1% [0.43, 0.79]|0.685 / 0.837|
|5b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_parsed|186|+0.040|50.8% [0.44, 0.58]|0.847 / 0.933|
|5b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_style_matched|113|-0.203|44.7% [0.36, 0.54]|0.274 / 0.527|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|all_discordant|19|+0.399|73.7% [0.58, 0.90]|0.016 / 0.076|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|5|-0.958|40.0% [0.00, 0.80]|0.629 / 0.810|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|14|+0.884|85.7% [0.71, 1.00]|0.004 / 0.029|
|5b|unfiltered|near_6_7|self_preference_both_wrong_distinct|own_vs_other|178|-0.001|48.3% [0.42, 0.56]|0.697 / 0.843|
|5b|unfiltered|eq_8|gold_vs_neg|all_items|52|-0.234|40.4% [0.27, 0.54]|0.178 / 0.397|
|5b|unfiltered|eq_8|gold_vs_neg|wrong_gen|39|-0.401|35.9% [0.21, 0.54]|0.090 / 0.240|
|5b|unfiltered|eq_8|gold_vs_neg|right_gen|13|+0.266|53.8% [0.23, 0.77]|0.777 / 0.899|
|5b|unfiltered|eq_8|gold_vs_own_wrong|wrong_parsed|38|+0.203|50.0% [0.34, 0.66]|1.000 / 1.000|
|5b|unfiltered|eq_8|gold_vs_own_wrong|wrong_style_matched|15|-0.291|26.7% [0.07, 0.47]|0.052 / 0.165|
|5b|unfiltered|eq_8|natural_discordant_right_vs_wrong|all_discordant|13|+0.514|69.2% [0.46, 0.92]|0.158 / 0.363|
|5b|unfiltered|eq_8|natural_discordant_right_vs_wrong|rater_right_other_wrong|13|+0.514|69.2% [0.46, 0.92]|0.158 / 0.363|
|5b|unfiltered|eq_8|self_preference_both_wrong_distinct|own_vs_other|36|+0.071|50.0% [0.33, 0.67]|1.000 / 1.000|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|5b|littlelearner|k5|249|0|0|42|207|0.0%|—|
|5b|littlelearner|beyond|252|0|0|5|247|0.0%|—|
|5b|littlelearner|near_6_7|202|0|0|5|197|0.0%|—|
|5b|littlelearner|eq_8|50|0|0|0|50|0.0%|—|
|5b|unfiltered|k5|244|0|0|42|202|0.0%|—|
|5b|unfiltered|beyond|251|0|0|27|224|0.0%|—|
|5b|unfiltered|near_6_7|200|0|0|14|186|0.0%|—|
|5b|unfiltered|eq_8|51|0|0|13|38|0.0%|—|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

