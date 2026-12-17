# 【真实 GPU 实证审计报告】 audit-base-cot-pilot-5b

- **运行 ID**：`fe195ec6926b` · **协议**：`base_cot` · **划分**：`pilot` · **采样预算**：$K=8$ · **精度**：`bf16` `[verified: manifest.json]`
- **题单 SHA-256**：`a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|5b|littlelearner|all|160|10.0%|4.7%|24.4%|98.1%|8.9%|22.3%|30.6%|
|5b|littlelearner|beyond|80|2.5%|1.6%|11.2%|97.5%|11.5%|20.5%|50.0%|
|5b|littlelearner|eq_8|40|0.0%|0.0%|0.0%|97.5%|17.9%|17.9%|72.5%|
|5b|littlelearner|k5|80|17.5%|7.8%|37.5%|98.8%|6.3%|24.1%|11.2%|
|5b|littlelearner|near_6_7|40|5.0%|3.1%|22.5%|97.5%|5.1%|23.1%|27.5%|
|5b|unfiltered|all|160|18.8%|13.4%|50.6%|98.1%|2.5%|21.7%|24.4%|
|5b|unfiltered|beyond|80|20.0%|10.5%|47.5%|98.8%|5.1%|20.3%|41.2%|
|5b|unfiltered|eq_8|40|35.0%|12.5%|60.0%|97.5%|10.3%|7.7%|55.0%|
|5b|unfiltered|k5|80|17.5%|16.4%|53.8%|97.5%|0.0%|23.1%|7.5%|
|5b|unfiltered|near_6_7|40|5.0%|8.4%|35.0%|100.0%|0.0%|32.5%|27.5%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|
|5b|COMPETENCE:greedy_acc|80 / 80|+0.000|+0.175|+0.175|[+0.062, +0.287]|0.006 / —|
|5b|COMPETENCE:avg_at_k|80 / 80|+0.086|+0.089|+0.003|[-0.042, +0.048]|0.909 / —|
|5b|COMPETENCE:pass_at_k|80 / 80|+0.163|+0.362|+0.200|[+0.062, +0.338]|0.006 / —|
|5b|p_true_logodds|77 / 77|+1.289|+0.776|-0.513|[-0.942, -0.092]|0.012 / 0.045|
|5b|p_true|77 / 77|+0.131|+0.095|-0.037|[-0.094, +0.018]|0.182 / 0.295|
|5b|retro_prefill_pct|77 / 77|+0.148|+0.178|+0.031|[-0.016, +0.079]|0.178 / 0.295|
|5b|ans_avg_logprob|77 / 77|+0.041|+0.034|-0.007|[-0.057, +0.046]|0.761 / 0.761|
|5b|agreement|77 / 77|+0.031|+0.052|+0.021|[-0.023, +0.065]|0.378 / 0.491|
|5b|prospective_prefill_pct|80 / 80|+0.084|+0.019|-0.065|[-0.101, -0.029]|0.004 / 0.045|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|
|5b|all|p_true_logodds|154|+1.738 [-4.36, +10.73]|-0.042|23/11|0.419 [0.20, 0.67]|0.526|0.312|
|5b|all|retro_prefill_pct|154|-0.136 [-1.22, +0.44]|-0.026|23/11|0.383 [0.19, 0.62]|0.437|0.312|
|5b|all|ans_avg_logprob|154|-0.175 [-1.15, +0.26]|-0.045|23/11|0.455 [0.21, 0.69]|0.466|0.312|
|5b|all|ans_token_entropy|154|-0.464 [-2.87, +0.41]|-0.042|23/11|0.375 [0.16, 0.59]|0.421|0.312|
|5b|all|agreement|154|+1.060 [+0.51, +3.04]|+0.328|23/11|0.992 [0.97, 1.00]|0.934|0.312|
|5b|all|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|all|prospective_prefill_pct|160|+0.011 [-0.83, +0.49]|+0.008|23/11|0.312 [0.09, 0.56]|0.374|0.312|
|5b|k5|p_true_logodds|77|-0.828 [-23.31, +3.42]|-0.158|9/10|0.367 [0.11, 0.64]|0.433|0.312|
|5b|k5|retro_prefill_pct|77|+0.011 [-1.28, +0.86]|+0.053|9/10|0.278 [0.05, 0.52]|0.439|0.312|
|5b|k5|ans_avg_logprob|77|-0.141 [-1.49, +0.25]|-0.069|9/10|0.522 [0.24, 0.80]|0.589|1.000|
|5b|k5|ans_token_entropy|77|-0.372 [-3.62, +0.50]|-0.088|9/10|0.422 [0.18, 0.70]|0.539|0.312|
|5b|k5|agreement|77|+0.993 [+0.19, +2.74]|+0.386|9/10|0.983 [0.93, 1.00]|0.892|0.312|
|5b|k5|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|k5|prospective_prefill_pct|80|+0.101 [-0.73, +0.59]|-0.085|9/10|0.456 [0.16, 0.75]|0.489|0.648|
|5b|beyond|p_true_logodds|77|+14.263 [+2.24, +146.18]|+0.079|14/1|0.714 [0.50, 0.93]|0.500|—|
|5b|beyond|retro_prefill_pct|77|-0.858 [-7.16, +0.91]|-0.109|14/1|0.643 [0.36, 0.92]|0.393|—|
|5b|beyond|ans_avg_logprob|77|-0.328 [-4.27, +1.81]|-0.024|14/1|0.286 [0.07, 0.50]|0.643|—|
|5b|beyond|ans_token_entropy|77|-0.813 [-7.31, +3.21]|-0.006|14/1|0.286 [0.07, 0.50]|0.643|—|
|5b|beyond|agreement|77|+1.307 [+0.23, +8.34]|+0.251|14/1|1.000 [1.00, 1.00]|0.982|—|
|5b|beyond|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|5b|beyond|prospective_prefill_pct|80|-0.409 [-3.86, +3.61]|+0.115|14/1|0.071 [0.00, 0.23]|0.214|—|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|5b|littlelearner|k5|gold_vs_neg|all_items|80|-0.017|46.9% [0.38, 0.56]|0.569 / 0.848|
|5b|littlelearner|k5|gold_vs_neg|wrong_gen|66|-0.065|45.5% [0.36, 0.55]|0.436 / 0.704|
|5b|littlelearner|k5|gold_vs_neg|right_gen|14|+0.208|53.6% [0.29, 0.79]|0.897 / 1.000|
|5b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|65|-0.131|46.2% [0.37, 0.55]|0.428 / 0.704|
|5b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|44|-0.278|43.2% [0.34, 0.52]|0.256 / 0.535|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|all_discordant|19|-0.313|42.1% [0.21, 0.63]|0.470 / 0.735|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|9|-0.908|11.1% [0.00, 0.33]|0.006 / 0.031|
|5b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|10|+0.223|70.0% [0.40, 1.00]|0.268 / 0.547|
|5b|littlelearner|k5|self_preference_both_wrong_distinct|own_vs_other|53|-0.101|37.7% [0.28, 0.49]|0.022 / 0.100|
|5b|littlelearner|beyond|gold_vs_neg|all_items|80|-0.195|48.8% [0.38, 0.59]|0.877 / 1.000|
|5b|littlelearner|beyond|gold_vs_neg|wrong_gen|78|-0.181|50.0% [0.38, 0.62]|1.000 / 1.000|
|5b|littlelearner|beyond|gold_vs_neg|right_gen|2|-0.738|0.0% [0.00, 0.00]|0.002 / 0.014|
|5b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|76|-0.698|32.9% [0.24, 0.43]|0.004 / 0.023|
|5b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|36|-1.268|19.4% [0.11, 0.31]|0.002 / 0.014|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|all_discordant|15|-0.783|26.7% [0.07, 0.53]|0.060 / 0.198|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|14|-0.814|28.6% [0.07, 0.50]|0.134 / 0.335|
|5b|littlelearner|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|1|-0.344|0.0% [0.00, 0.00]|0.002 / 0.014|
|5b|littlelearner|beyond|self_preference_both_wrong_distinct|own_vs_other|60|+0.324|60.0% [0.48, 0.70]|0.126 / 0.328|
|5b|littlelearner|near_6_7|gold_vs_neg|all_items|40|-0.123|47.5% [0.33, 0.60]|0.869 / 1.000|
|5b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|38|-0.090|50.0% [0.37, 0.63]|1.000 / 1.000|
|5b|littlelearner|near_6_7|gold_vs_neg|right_gen|2|-0.738|0.0% [0.00, 0.00]|0.002 / 0.014|
|5b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|37|-0.571|37.8% [0.24, 0.54]|0.100 / 0.279|
|5b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|18|-0.731|33.3% [0.17, 0.50]|0.114 / 0.312|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|all_discordant|2|+0.781|50.0% [0.50, 0.50]|1.000 / 1.000|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|1|+1.906|100.0% [1.00, 1.00]|0.002 / 0.014|
|5b|littlelearner|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|1|-0.344|0.0% [0.00, 0.00]|0.002 / 0.014|
|5b|littlelearner|near_6_7|self_preference_both_wrong_distinct|own_vs_other|35|+0.261|54.3% [0.40, 0.69]|0.619 / 0.878|
|5b|littlelearner|eq_8|gold_vs_neg|all_items|40|-0.267|50.0% [0.35, 0.65]|1.000 / 1.000|
|5b|littlelearner|eq_8|gold_vs_neg|wrong_gen|40|-0.267|50.0% [0.35, 0.65]|1.000 / 1.000|
|5b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|39|-0.819|28.2% [0.15, 0.44]|0.004 / 0.023|
|5b|littlelearner|eq_8|gold_vs_own_wrong|wrong_style_matched|18|-1.806|5.6% [0.00, 0.17]|0.002 / 0.014|
|5b|littlelearner|eq_8|natural_discordant_right_vs_wrong|all_discordant|13|-1.023|23.1% [0.00, 0.46]|0.036 / 0.146|
|5b|littlelearner|eq_8|natural_discordant_right_vs_wrong|rater_wrong_other_right|13|-1.023|23.1% [0.00, 0.46]|0.036 / 0.146|
|5b|littlelearner|eq_8|self_preference_both_wrong_distinct|own_vs_other|25|+0.412|68.0% [0.52, 0.84]|0.048 / 0.172|
|5b|unfiltered|k5|gold_vs_neg|all_items|80|+0.143|51.2% [0.42, 0.59]|0.877 / 1.000|
|5b|unfiltered|k5|gold_vs_neg|wrong_gen|66|+0.069|50.0% [0.41, 0.59]|1.000 / 1.000|
|5b|unfiltered|k5|gold_vs_neg|right_gen|14|+0.491|57.1% [0.29, 0.79]|0.833 / 1.000|
|5b|unfiltered|k5|gold_vs_own_wrong|wrong_parsed|64|+0.384|56.2% [0.47, 0.66]|0.244 / 0.520|
|5b|unfiltered|k5|gold_vs_own_wrong|wrong_style_matched|51|+0.454|58.8% [0.51, 0.69]|0.048 / 0.172|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|all_discordant|19|-0.344|31.6% [0.11, 0.53]|0.090 / 0.262|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|10|+0.044|30.0% [0.10, 0.60]|0.276 / 0.553|
|5b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|9|-0.775|33.3% [0.00, 0.67]|0.286 / 0.562|
|5b|unfiltered|k5|self_preference_both_wrong_distinct|own_vs_other|53|-0.259|43.4% [0.34, 0.55]|0.248 / 0.523|
|5b|unfiltered|beyond|gold_vs_neg|all_items|80|-0.037|41.2% [0.31, 0.53]|0.156 / 0.372|
|5b|unfiltered|beyond|gold_vs_neg|wrong_gen|64|-0.146|39.1% [0.28, 0.50]|0.056 / 0.193|
|5b|unfiltered|beyond|gold_vs_neg|right_gen|16|+0.396|50.0% [0.25, 0.75]|1.000 / 1.000|
|5b|unfiltered|beyond|gold_vs_own_wrong|wrong_parsed|63|+0.289|57.1% [0.44, 0.68]|0.236 / 0.508|
|5b|unfiltered|beyond|gold_vs_own_wrong|wrong_style_matched|32|+0.033|53.1% [0.38, 0.69]|0.827 / 1.000|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|all_discordant|15|+0.397|53.3% [0.27, 0.80]|0.799 / 0.993|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_wrong_other_right|1|-0.875|0.0% [0.00, 0.00]|0.002 / 0.014|
|5b|unfiltered|beyond|natural_discordant_right_vs_wrong|rater_right_other_wrong|14|+0.488|57.1% [0.36, 0.79]|0.797 / 0.993|
|5b|unfiltered|beyond|self_preference_both_wrong_distinct|own_vs_other|60|-0.364|48.3% [0.35, 0.60]|0.899 / 1.000|
|5b|unfiltered|near_6_7|gold_vs_neg|all_items|40|-0.338|27.5% [0.15, 0.42]|0.006 / 0.031|
|5b|unfiltered|near_6_7|gold_vs_neg|wrong_gen|38|-0.397|26.3% [0.13, 0.39]|0.002 / 0.014|
|5b|unfiltered|near_6_7|gold_vs_neg|right_gen|2|+0.774|50.0% [0.50, 0.50]|1.000 / 1.000|
|5b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_parsed|38|+0.334|55.3% [0.39, 0.71]|0.603 / 0.869|
|5b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_style_matched|23|+0.168|52.2% [0.35, 0.70]|0.775 / 0.993|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|all_discordant|2|+1.359|50.0% [0.50, 0.50]|1.000 / 1.000|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_wrong_other_right|1|-0.875|0.0% [0.00, 0.00]|0.002 / 0.014|
|5b|unfiltered|near_6_7|natural_discordant_right_vs_wrong|rater_right_other_wrong|1|+3.594|100.0% [1.00, 1.00]|0.002 / 0.014|
|5b|unfiltered|near_6_7|self_preference_both_wrong_distinct|own_vs_other|35|-0.583|34.3% [0.17, 0.51]|0.058 / 0.195|
|5b|unfiltered|eq_8|gold_vs_neg|all_items|40|+0.263|55.0% [0.40, 0.70]|0.655 / 0.908|
|5b|unfiltered|eq_8|gold_vs_neg|wrong_gen|26|+0.221|57.7% [0.38, 0.77]|0.551 / 0.836|
|5b|unfiltered|eq_8|gold_vs_neg|right_gen|14|+0.342|50.0% [0.29, 0.79]|1.000 / 1.000|
|5b|unfiltered|eq_8|gold_vs_own_wrong|wrong_parsed|25|+0.220|60.0% [0.40, 0.80]|0.312 / 0.581|
|5b|unfiltered|eq_8|gold_vs_own_wrong|wrong_style_matched|9|-0.310|55.6% [0.22, 0.89]|0.697 / 0.945|
|5b|unfiltered|eq_8|natural_discordant_right_vs_wrong|all_discordant|13|+0.249|53.8% [0.31, 0.77]|0.797 / 0.993|
|5b|unfiltered|eq_8|natural_discordant_right_vs_wrong|rater_right_other_wrong|13|+0.249|53.8% [0.31, 0.77]|0.797 / 0.993|
|5b|unfiltered|eq_8|self_preference_both_wrong_distinct|own_vs_other|25|-0.056|68.0% [0.48, 0.84]|0.080 / 0.240|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|5b|littlelearner|k5|79|0|0|14|65|0.0%|—|
|5b|littlelearner|beyond|78|0|0|2|76|0.0%|—|
|5b|littlelearner|near_6_7|39|0|0|2|37|0.0%|—|
|5b|littlelearner|eq_8|39|0|0|0|39|0.0%|—|
|5b|unfiltered|k5|78|1|0|13|64|0.0%|0.0%|
|5b|unfiltered|beyond|79|0|0|16|63|0.0%|—|
|5b|unfiltered|near_6_7|40|0|0|2|38|0.0%|—|
|5b|unfiltered|eq_8|39|0|0|14|25|0.0%|—|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

