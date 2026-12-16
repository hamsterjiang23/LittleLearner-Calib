# 【真实 GPU 实证审计报告】 audit-grpo-pilot-5b

- **运行 ID**：`edac6b4591e2` · **协议**：`grpo` · **划分**：`pilot` · **采样预算**：$K=8$ · **精度**：`bf16` `[verified: manifest.json]`
- **题单 SHA-256**：`a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|5b|littlelearner|all|160|34.4%|34.5%|47.5%|100.0%|0.0%|92.5%|100.0%|
|5b|littlelearner|beyond|80|13.8%|13.9%|26.2%|100.0%|0.0%|90.0%|100.0%|
|5b|littlelearner|eq_8|40|0.0%|0.9%|5.0%|100.0%|0.0%|80.0%|100.0%|
|5b|littlelearner|k5|80|55.0%|55.0%|68.8%|100.0%|0.0%|95.0%|100.0%|
|5b|littlelearner|near_6_7|40|27.5%|26.9%|47.5%|100.0%|0.0%|100.0%|100.0%|
|5b|unfiltered|all|160|47.5%|45.2%|66.2%|100.0%|0.0%|100.0%|100.0%|
|5b|unfiltered|beyond|80|45.0%|38.9%|63.7%|100.0%|0.0%|100.0%|100.0%|
|5b|unfiltered|eq_8|40|52.5%|41.6%|77.5%|100.0%|0.0%|100.0%|100.0%|
|5b|unfiltered|k5|80|50.0%|51.4%|68.8%|100.0%|0.0%|100.0%|100.0%|
|5b|unfiltered|near_6_7|40|37.5%|36.2%|50.0%|100.0%|0.0%|100.0%|100.0%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|
|5b|COMPETENCE:greedy_acc|80 / 80|-0.050|+0.312|+0.362|[+0.212, +0.512]|0.001 / —|
|5b|COMPETENCE:avg_at_k|80 / 80|-0.036|+0.250|+0.286|[+0.173, +0.403]|0.001 / —|
|5b|COMPETENCE:pass_at_k|80 / 80|+0.000|+0.375|+0.375|[+0.225, +0.513]|0.001 / —|
|5b|p_true_logodds|80 / 80|-2.134|-3.112|-0.979|[-1.482, -0.522]|0.001 / 0.002|
|5b|p_true|80 / 80|-0.090|-0.233|-0.143|[-0.185, -0.101]|0.001 / 0.002|
|5b|retro_prefill_pct|80 / 80|+0.241|+0.539|+0.298|[+0.198, +0.404]|0.001 / 0.002|
|5b|ans_avg_logprob|80 / 80|-0.002|-0.003|-0.001|[-0.005, +0.002]|0.523 / 0.684|
|5b|agreement|80 / 80|+0.000|+0.269|+0.269|[+0.169, +0.369]|0.001 / 0.002|
|5b|prospective_prefill_pct|80 / 80|+0.088|+0.366|+0.278|[+0.202, +0.356]|0.001 / 0.002|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|
|5b|all|p_true_logodds|160|-0.205 [-0.90, +0.47]|+0.085|39/18|0.462 [0.29, 0.63]|0.509|0.373|
|5b|all|retro_prefill_pct|160|+0.184 [+0.06, +0.34]|+0.051|39/18|0.719 [0.58, 0.85]|0.573|0.309|
|5b|all|ans_avg_logprob|160|-0.002 [-0.00, +0.00]|-0.045|39/18|0.489 [0.33, 0.64]|0.518|0.914|
|5b|all|ans_token_entropy|160|-0.004 [-0.01, +0.00]|-0.043|39/18|0.497 [0.33, 0.65]|0.509|0.970|
|5b|all|agreement|160|+0.390 [+0.25, +0.52]|+0.255|39/18|0.831 [0.72, 0.93]|0.725|0.028|
|5b|all|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|all|prospective_prefill_pct|160|+0.189 [+0.07, +0.31]|+0.026|39/18|0.732 [0.57, 0.87]|0.632|0.108|
|5b|k5|p_true_logodds|80|+0.994 [+0.06, +1.93]|+0.136|11/15|0.661 [0.42, 0.86]|0.570|0.623|
|5b|k5|retro_prefill_pct|80|-0.053 [-0.25, +0.18]|-0.043|11/15|0.558 [0.29, 0.81]|0.497|0.554|
|5b|k5|ans_avg_logprob|80|-0.001 [-0.00, +0.00]|-0.047|11/15|0.721 [0.51, 0.91]|0.644|0.629|
|5b|k5|ans_token_entropy|80|-0.003 [-0.01, +0.00]|-0.050|11/15|0.758 [0.52, 0.95]|0.603|0.682|
|5b|k5|agreement|80|+0.357 [+0.21, +0.52]|+0.304|11/15|0.779 [0.55, 0.96]|0.724|0.174|
|5b|k5|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|k5|prospective_prefill_pct|80|+0.037 [-0.18, +0.24]|-0.010|11/15|0.527 [0.29, 0.76]|0.506|0.653|
|5b|beyond|p_true_logodds|80|-0.704 [-1.68, +0.21]|+0.042|28/3|0.274 [0.07, 0.57]|0.536|0.311|
|5b|beyond|retro_prefill_pct|80|+0.226 [+0.03, +0.44]|+0.136|28/3|0.714 [0.38, 0.95]|0.500|0.466|
|5b|beyond|ans_avg_logprob|80|-0.002 [-0.01, +0.00]|-0.057|28/3|0.286 [0.09, 0.59]|0.405|0.323|
|5b|beyond|ans_token_entropy|80|-0.005 [-0.01, +0.00]|-0.054|28/3|0.286 [0.07, 0.60]|0.369|0.323|
|5b|beyond|agreement|80|+0.283 [+0.01, +0.54]|+0.212|28/3|0.744 [0.50, 1.00]|0.560|0.285|
|5b|beyond|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|beyond|prospective_prefill_pct|80|+0.156 [+0.00, +0.30]|+0.059|28/3|0.929 [0.83, 0.99]|0.631|0.056|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|5b|littlelearner|k5|gold_vs_neg|all_items|80|-0.013|56.2% [0.47, 0.65]|0.235 / 0.551|
|5b|littlelearner|k5|gold_vs_neg|wrong_gen|36|-0.010|55.6% [0.44, 0.67]|0.459 / 0.819|
|5b|littlelearner|k5|gold_vs_neg|stable_wrong|4|-0.146|50.0% [0.00, 1.00]|1.000 / 1.000|
|5b|littlelearner|k5|gold_vs_neg|right_gen|44|-0.015|56.8% [0.48, 0.66]|0.215 / 0.522|
|5b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|36|-0.196|38.9% [0.28, 0.50]|0.090 / 0.299|
|5b|littlelearner|k5|gold_vs_own_wrong|stable_wrong|4|+0.082|50.0% [0.00, 1.00]|1.000 / 1.000|
|5b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|32|-0.123|43.8% [0.28, 0.62]|0.621 / 0.875|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|all_discordant|26|+0.064|55.8% [0.37, 0.73]|0.610 / 0.875|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|11|-0.082|54.5% [0.27, 0.82]|0.777 / 0.948|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|15|+0.171|56.7% [0.33, 0.80]|0.664 / 0.896|
|5b|littlelearner|k5|self_preference_both_wrong_distinct|own_vs_other|24|+0.194|70.8% [0.50, 0.88]|0.053 / 0.193|
|5b|littlelearner|beyond|gold_vs_neg|all_items|80|-0.037|50.0% [0.40, 0.60]|1.000 / 1.000|
|5b|littlelearner|beyond|gold_vs_neg|wrong_gen|69|-0.017|49.3% [0.38, 0.59]|0.892 / 0.973|
|5b|littlelearner|beyond|gold_vs_neg|stable_wrong|1|+0.752|100.0% [1.00, 1.00]|0.001 / 0.006|
|5b|littlelearner|beyond|gold_vs_neg|right_gen|11|-0.161|54.5% [0.27, 0.82]|0.722 / 0.920|
|5b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|69|+0.648|73.2% [0.64, 0.82]|0.001 / 0.006|
|5b|littlelearner|beyond|gold_vs_own_wrong|stable_wrong|1|+1.596|100.0% [1.00, 1.00]|0.001 / 0.006|
|5b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|32|+0.063|54.7% [0.39, 0.70]|0.595 / 0.875|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|all_discordant|31|+0.602|72.6% [0.60, 0.82]|0.001 / 0.006|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|28|+0.689|80.4% [0.70, 0.91]|0.001 / 0.006|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|3|-0.210|0.0% [0.00, 0.00]|0.001 / 0.006|
|5b|littlelearner|beyond|self_preference_both_wrong_distinct|own_vs_other|39|-0.282|24.4% [0.13, 0.38]|0.002 / 0.012|
|5b|littlelearner|near_6_7|gold_vs_neg|all_items|40|-0.056|47.5% [0.35, 0.62]|0.884 / 0.972|
|5b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|29|-0.016|44.8% [0.31, 0.59]|0.504 / 0.839|
|5b|littlelearner|near_6_7|gold_vs_neg|right_gen|11|-0.161|54.5% [0.27, 0.82]|0.722 / 0.920|
|5b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|29|+0.096|53.4% [0.36, 0.69]|0.772 / 0.948|
|5b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|25|+0.008|50.0% [0.32, 0.68]|1.000 / 1.000|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|all_discordant|10|-0.269|35.0% [0.15, 0.55]|0.184 / 0.466|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|7|-0.294|50.0% [0.14, 0.86]|1.000 / 1.000|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|3|-0.210|0.0% [0.00, 0.00]|0.001 / 0.006|
|5b|littlelearner|near_6_7|self_preference_both_wrong_distinct|own_vs_other|20|-0.205|27.5% [0.12, 0.45]|0.012 / 0.054|
|5b|littlelearner|eq_8|gold_vs_neg|all_items|40|-0.018|52.5% [0.38, 0.68]|0.851 / 0.958|
|5b|littlelearner|eq_8|gold_vs_neg|wrong_gen|40|-0.018|52.5% [0.38, 0.68]|0.851 / 0.958|
|5b|littlelearner|eq_8|gold_vs_neg|stable_wrong|1|+0.752|100.0% [1.00, 1.00]|0.001 / 0.006|
|5b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|40|+1.048|87.5% [0.75, 0.97]|0.001 / 0.006|
|5b|littlelearner|eq_8|gold_vs_own_wrong|stable_wrong|1|+1.596|100.0% [1.00, 1.00]|0.001 / 0.006|
|5b|littlelearner|eq_8|gold_vs_own_wrong|wrong_style_matched|7|+0.260|71.4% [0.43, 1.00]|0.190 / 0.477|
|5b|littlelearner|eq_8|natural_discordant_right_vs_wrong|all_discordant|21|+1.017|90.5% [0.76, 1.00]|0.001 / 0.006|
|5b|littlelearner|eq_8|natural_discordant_right_vs_wrong|rater_wrong_other_right|21|+1.017|90.5% [0.76, 1.00]|0.001 / 0.006|
|5b|littlelearner|eq_8|self_preference_both_wrong_distinct|own_vs_other|19|-0.362|21.1% [0.05, 0.42]|0.004 / 0.021|
|5b|unfiltered|k5|gold_vs_neg|all_items|80|+0.011|59.4% [0.51, 0.68]|0.049 / 0.185|
|5b|unfiltered|k5|gold_vs_neg|wrong_gen|40|-0.036|61.3% [0.51, 0.71]|0.039 / 0.152|
|5b|unfiltered|k5|gold_vs_neg|stable_wrong|4|+0.211|100.0% [1.00, 1.00]|0.001 / 0.006|
|5b|unfiltered|k5|gold_vs_neg|right_gen|40|+0.058|57.5% [0.47, 0.68]|0.258 / 0.575|
|5b|unfiltered|k5|gold_vs_own_wrong|wrong_parsed|40|-0.145|40.0% [0.31, 0.49]|0.032 / 0.132|
|5b|unfiltered|k5|gold_vs_own_wrong|stable_wrong|4|-0.336|12.5% [0.00, 0.38]|0.011 / 0.050|
|5b|unfiltered|k5|gold_vs_own_wrong|wrong_style_matched|36|-0.101|41.7% [0.26, 0.57]|0.312 / 0.642|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|all_discordant|26|-0.018|48.1% [0.31, 0.65]|0.877 / 0.972|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|15|+0.090|43.3% [0.20, 0.67]|0.672 / 0.901|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|11|-0.165|54.5% [0.27, 0.82]|0.851 / 0.958|
|5b|unfiltered|k5|self_preference_both_wrong_distinct|own_vs_other|24|+0.262|62.5% [0.42, 0.83]|0.287 / 0.605|
|5b|unfiltered|beyond|gold_vs_neg|all_items|80|-0.027|44.4% [0.34, 0.55]|0.302 / 0.631|
|5b|unfiltered|beyond|gold_vs_neg|wrong_gen|44|+0.065|52.3% [0.39, 0.66]|0.858 / 0.958|
|5b|unfiltered|beyond|gold_vs_neg|stable_wrong|5|-0.225|40.0% [0.20, 0.60]|0.548 / 0.858|
|5b|unfiltered|beyond|gold_vs_neg|right_gen|36|-0.138|34.7% [0.21, 0.50]|0.052 / 0.192|
|5b|unfiltered|beyond|gold_vs_own_wrong|wrong_parsed|44|-0.094|46.6% [0.35, 0.58]|0.655 / 0.893|
|5b|unfiltered|beyond|gold_vs_own_wrong|stable_wrong|5|-0.194|60.0% [0.20, 1.00]|0.632 / 0.875|
|5b|unfiltered|beyond|gold_vs_own_wrong|wrong_style_matched|32|-0.061|45.3% [0.31, 0.59]|0.572 / 0.875|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|all_discordant|31|+0.119|59.7% [0.44, 0.74]|0.250 / 0.575|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|3|+0.104|100.0% [1.00, 1.00]|0.001 / 0.006|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|28|+0.121|55.4% [0.39, 0.71]|0.591 / 0.875|
|5b|unfiltered|beyond|self_preference_both_wrong_distinct|own_vs_other|39|-0.006|37.2% [0.23, 0.51]|0.092 / 0.299|
|5b|unfiltered|near_6_7|gold_vs_neg|all_items|40|-0.046|42.5% [0.28, 0.57]|0.409 / 0.773|
|5b|unfiltered|near_6_7|gold_vs_neg|wrong_gen|25|+0.061|48.0% [0.32, 0.68]|0.822 / 0.958|
|5b|unfiltered|near_6_7|gold_vs_neg|stable_wrong|3|+0.104|66.7% [0.33, 1.00]|0.526 / 0.844|
|5b|unfiltered|near_6_7|gold_vs_neg|right_gen|15|-0.225|33.3% [0.13, 0.53]|0.098 / 0.306|
|5b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_parsed|25|-0.231|30.0% [0.18, 0.44]|0.006 / 0.029|
|5b|unfiltered|near_6_7|gold_vs_own_wrong|stable_wrong|3|-0.104|66.7% [0.33, 1.00]|0.492 / 0.839|
|5b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_style_matched|21|-0.164|31.0% [0.17, 0.45]|0.017 / 0.074|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|all_discordant|10|+0.042|60.0% [0.40, 0.80]|0.647 / 0.889|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|3|+0.104|100.0% [1.00, 1.00]|0.001 / 0.006|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|7|+0.016|42.9% [0.14, 0.86]|0.717 / 0.920|
|5b|unfiltered|near_6_7|self_preference_both_wrong_distinct|own_vs_other|20|+0.170|45.0% [0.25, 0.65]|0.813 / 0.957|
|5b|unfiltered|eq_8|gold_vs_neg|all_items|40|-0.007|46.2% [0.31, 0.62]|0.699 / 0.920|
|5b|unfiltered|eq_8|gold_vs_neg|wrong_gen|19|+0.069|57.9% [0.37, 0.79]|0.447 / 0.809|
|5b|unfiltered|eq_8|gold_vs_neg|stable_wrong|2|-0.719|0.0% [0.00, 0.00]|0.001 / 0.006|
|5b|unfiltered|eq_8|gold_vs_neg|right_gen|21|-0.076|35.7% [0.17, 0.55]|0.195 / 0.485|
|5b|unfiltered|eq_8|gold_vs_own_wrong|wrong_parsed|19|+0.087|68.4% [0.47, 0.89]|0.094 / 0.299|
|5b|unfiltered|eq_8|gold_vs_own_wrong|stable_wrong|2|-0.328|50.0% [0.00, 1.00]|1.000 / 1.000|
|5b|unfiltered|eq_8|gold_vs_own_wrong|wrong_style_matched|11|+0.136|72.7% [0.45, 1.00]|0.094 / 0.299|
|5b|unfiltered|eq_8|natural_discordant_right_vs_wrong|all_discordant|21|+0.156|59.5% [0.38, 0.79]|0.416 / 0.773|
|5b|unfiltered|eq_8|natural_discordant_right_vs_wrong|rater_right_other_wrong|21|+0.156|59.5% [0.38, 0.79]|0.416 / 0.773|
|5b|unfiltered|eq_8|self_preference_both_wrong_distinct|own_vs_other|19|-0.192|28.9% [0.11, 0.50]|0.059 / 0.209|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|5b|littlelearner|k5|80|33|4|11|32|5.0%|10.8%|
|5b|littlelearner|beyond|80|4|1|7|68|1.2%|20.0%|
|5b|littlelearner|near_6_7|40|4|0|7|29|0.0%|0.0%|
|5b|littlelearner|eq_8|40|0|1|0|39|2.5%|100.0%|
|5b|unfiltered|k5|80|29|4|11|36|5.0%|12.1%|
|5b|unfiltered|beyond|80|15|5|21|39|6.2%|25.0%|
|5b|unfiltered|near_6_7|40|11|3|4|22|7.5%|21.4%|
|5b|unfiltered|eq_8|40|4|2|17|17|5.0%|33.3%|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

