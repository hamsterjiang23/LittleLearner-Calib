# 【真实 GPU 实证审计报告】 audit-base-cot-pilot-0.6b

- **运行 ID**：`b52f27d43874` · **协议**：`base_cot` · **划分**：`pilot` · **采样预算**：$K=8$ · **精度**：`fp32` `[verified: manifest.json]`
- **题单 SHA-256**：`a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.6b|littlelearner|all|160|0.0%|1.5%|8.1%|90.0%|3.5%|48.6%|33.8%|
|0.6b|littlelearner|beyond|80|0.0%|0.5%|2.5%|87.5%|5.7%|64.3%|41.2%|
|0.6b|littlelearner|eq_8|40|0.0%|0.0%|0.0%|87.5%|8.6%|60.0%|40.0%|
|0.6b|littlelearner|k5|80|0.0%|2.5%|13.8%|92.5%|1.4%|33.8%|26.2%|
|0.6b|littlelearner|near_6_7|40|0.0%|0.9%|5.0%|87.5%|2.9%|68.6%|42.5%|
|0.6b|unfiltered|all|160|1.2%|1.1%|6.9%|98.8%|1.3%|25.9%|36.2%|
|0.6b|unfiltered|beyond|80|0.0%|0.3%|2.5%|100.0%|1.2%|36.2%|40.0%|
|0.6b|unfiltered|eq_8|40|0.0%|0.3%|2.5%|100.0%|0.0%|55.0%|37.5%|
|0.6b|unfiltered|k5|80|2.5%|1.9%|11.2%|97.5%|1.3%|15.4%|32.5%|
|0.6b|unfiltered|near_6_7|40|0.0%|0.3%|2.5%|100.0%|2.5%|17.5%|42.5%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|
|0.6b|COMPETENCE:greedy_acc|80 / 80|+0.025|+0.000|-0.025|[-0.050, +0.000]|0.166 / —|
|0.6b|COMPETENCE:avg_at_k|80 / 80|-0.006|-0.002|+0.005|[-0.011, +0.020]|0.626 / —|
|0.6b|COMPETENCE:pass_at_k|80 / 80|-0.025|+0.000|+0.025|[-0.050, +0.100]|0.632 / —|
|0.6b|p_true_logodds|72 / 70|-2.184|-2.473|-0.289|[-0.757, +0.161]|0.207 / 0.398|
|0.6b|p_true|72 / 70|-0.208|-0.151|+0.057|[+0.004, +0.110]|0.033 / 0.198|
|0.6b|retro_prefill_pct|72 / 70|+0.137|+0.119|-0.018|[-0.057, +0.023]|0.379 / 0.413|
|0.6b|ans_avg_logprob|72 / 70|+0.065|+0.039|-0.027|[-0.066, +0.014]|0.221 / 0.398|
|0.6b|agreement|72 / 70|-0.019|-0.007|+0.012|[-0.006, +0.030]|0.256 / 0.398|
|0.6b|prospective_prefill_pct|80 / 80|+0.033|+0.037|+0.004|[-0.018, +0.025]|0.760 / 0.760|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|
|0.6b|all|p_true_logodds|142|+10.025 [-0.29, +29.78]|+0.034|2/0|—|—|—|
|0.6b|all|retro_prefill_pct|142|+0.169 [-0.56, +1.64]|-0.021|2/0|—|—|—|
|0.6b|all|ans_avg_logprob|142|+0.212 [-0.15, +1.86]|+0.030|2/0|—|—|—|
|0.6b|all|ans_token_entropy|142|+0.642 [-0.82, +6.02]|+0.052|2/0|—|—|—|
|0.6b|all|agreement|142|-0.160 [-1.06, +0.00]|-0.195|2/0|—|—|—|
|0.6b|all|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|0.6b|all|prospective_prefill_pct|160|-0.116 [-0.86, +0.41]|+0.007|2/0|—|—|—|
|0.6b|k5|p_true_logodds|72|+9.102 [-4.52, +85.23]|+0.007|2/0|—|—|—|
|0.6b|k5|retro_prefill_pct|72|+0.122 [-1.15, +2.23]|+0.018|2/0|—|—|—|
|0.6b|k5|ans_avg_logprob|72|+0.225 [-0.28, +6.58]|+0.097|2/0|—|—|—|
|0.6b|k5|ans_token_entropy|72|+0.641 [-1.68, +19.01]|+0.085|2/0|—|—|—|
|0.6b|k5|agreement|72|-0.214 [-2.47, +0.07]|+0.023|2/0|—|—|—|
|0.6b|k5|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|0.6b|k5|prospective_prefill_pct|80|-0.285 [-1.90, +0.16]|-0.009|2/0|—|—|—|
|0.6b|beyond|p_true_logodds|70|+13.596 [+11.43, +15.49]|+0.083|0/0|—|—|—|
|0.6b|beyond|retro_prefill_pct|70|+0.361 [-0.52, +1.38]|+0.002|0/0|—|—|—|
|0.6b|beyond|ans_avg_logprob|70|+0.251 [-0.14, +0.81]|-0.033|0/0|—|—|—|
|0.6b|beyond|ans_token_entropy|70|+0.812 [-0.68, +2.88]|+0.010|0/0|—|—|—|
|0.6b|beyond|agreement|70|+0.000 [-0.10, +0.08]|-0.422|0/0|—|—|—|
|0.6b|beyond|verbal_0shot_strict|0|—|—|0/0|—|—|—|
|0.6b|beyond|prospective_prefill_pct|80|+0.372 [+0.05, +0.71]|+0.041|0/0|—|—|—|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|0.6b|littlelearner|k5|gold_vs_neg|all_items|80|+0.010|47.5% [0.38, 0.57]|0.717 / 1.000|
|0.6b|littlelearner|k5|gold_vs_neg|wrong_gen|80|+0.010|47.5% [0.38, 0.57]|0.717 / 1.000|
|0.6b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|74|+0.079|55.4% [0.47, 0.64]|0.282 / 0.615|
|0.6b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|55|+0.189|58.2% [0.49, 0.67]|0.052 / 0.177|
|0.6b|littlelearner|k5|natural_discordant_right_vs_wrong|all_discordant|2|+1.433|100.0% [1.00, 1.00]|0.001 / 0.006|
|0.6b|littlelearner|k5|natural_discordant_right_vs_wrong|rater_wrong_other_right|2|+1.433|100.0% [1.00, 1.00]|0.001 / 0.006|
|0.6b|littlelearner|k5|self_preference_both_wrong_distinct|own_vs_other|69|-0.011|50.7% [0.42, 0.59]|0.879 / 1.000|
|0.6b|littlelearner|beyond|gold_vs_neg|all_items|80|+0.312|60.0% [0.50, 0.70]|0.067 / 0.209|
|0.6b|littlelearner|beyond|gold_vs_neg|wrong_gen|80|+0.312|60.0% [0.50, 0.70]|0.067 / 0.209|
|0.6b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|70|+0.353|58.6% [0.47, 0.69]|0.155 / 0.389|
|0.6b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|30|-0.086|53.3% [0.37, 0.70]|0.820 / 1.000|
|0.6b|littlelearner|beyond|self_preference_both_wrong_distinct|own_vs_other|68|+0.103|52.9% [0.43, 0.63]|0.676 / 1.000|
|0.6b|littlelearner|near_6_7|gold_vs_neg|all_items|40|-0.023|50.0% [0.35, 0.65]|1.000 / 1.000|
|0.6b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|40|-0.023|50.0% [0.35, 0.65]|1.000 / 1.000|
|0.6b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|35|-0.158|48.6% [0.34, 0.63]|0.803 / 1.000|
|0.6b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|17|-0.072|58.8% [0.41, 0.76]|0.339 / 0.682|
|0.6b|littlelearner|near_6_7|self_preference_both_wrong_distinct|own_vs_other|34|+0.133|47.1% [0.32, 0.62]|0.863 / 1.000|
|0.6b|littlelearner|eq_8|gold_vs_neg|all_items|40|+0.646|70.0% [0.55, 0.85]|0.013 / 0.054|
|0.6b|littlelearner|eq_8|gold_vs_neg|wrong_gen|40|+0.646|70.0% [0.55, 0.85]|0.013 / 0.054|
|0.6b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|35|+0.864|68.6% [0.51, 0.83]|0.020 / 0.078|
|0.6b|littlelearner|eq_8|gold_vs_own_wrong|wrong_style_matched|13|-0.105|46.2% [0.23, 0.77]|0.741 / 1.000|
|0.6b|littlelearner|eq_8|self_preference_both_wrong_distinct|own_vs_other|34|+0.073|58.8% [0.44, 0.76]|0.348 / 0.691|
|0.6b|unfiltered|k5|gold_vs_neg|all_items|80|+0.106|50.0% [0.40, 0.59]|1.000 / 1.000|
|0.6b|unfiltered|k5|gold_vs_neg|wrong_gen|78|+0.108|50.0% [0.41, 0.59]|1.000 / 1.000|
|0.6b|unfiltered|k5|gold_vs_neg|right_gen|2|+0.014|50.0% [0.50, 0.50]|1.000 / 1.000|
|0.6b|unfiltered|k5|gold_vs_own_wrong|wrong_parsed|76|+0.015|52.6% [0.43, 0.62]|0.694 / 1.000|
|0.6b|unfiltered|k5|gold_vs_own_wrong|wrong_style_matched|66|-0.031|50.0% [0.41, 0.59]|1.000 / 1.000|
|0.6b|unfiltered|k5|natural_discordant_right_vs_wrong|all_discordant|2|-0.300|0.0% [0.00, 0.00]|0.001 / 0.006|
|0.6b|unfiltered|k5|natural_discordant_right_vs_wrong|rater_right_other_wrong|2|-0.300|0.0% [0.00, 0.00]|0.001 / 0.006|
|0.6b|unfiltered|k5|self_preference_both_wrong_distinct|own_vs_other|69|+0.032|55.1% [0.46, 0.64]|0.260 / 0.591|
|0.6b|unfiltered|beyond|gold_vs_neg|all_items|80|+0.150|53.8% [0.44, 0.65]|0.539 / 0.898|
|0.6b|unfiltered|beyond|gold_vs_neg|wrong_gen|80|+0.150|53.8% [0.44, 0.65]|0.539 / 0.898|
|0.6b|unfiltered|beyond|gold_vs_own_wrong|wrong_parsed|80|+0.371|67.5% [0.57, 0.78]|0.004 / 0.020|
|0.6b|unfiltered|beyond|gold_vs_own_wrong|wrong_style_matched|25|-0.144|48.0% [0.28, 0.68]|0.821 / 1.000|
|0.6b|unfiltered|beyond|self_preference_both_wrong_distinct|own_vs_other|68|-0.041|52.9% [0.41, 0.65]|0.716 / 1.000|
|0.6b|unfiltered|near_6_7|gold_vs_neg|all_items|40|+0.072|50.0% [0.35, 0.65]|1.000 / 1.000|
|0.6b|unfiltered|near_6_7|gold_vs_neg|wrong_gen|40|+0.072|50.0% [0.35, 0.65]|1.000 / 1.000|
|0.6b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_parsed|40|+0.211|62.5% [0.50, 0.78]|0.097 / 0.283|
|0.6b|unfiltered|near_6_7|gold_vs_own_wrong|wrong_style_matched|17|-0.153|52.9% [0.29, 0.76]|0.779 / 1.000|
|0.6b|unfiltered|near_6_7|self_preference_both_wrong_distinct|own_vs_other|34|+0.040|52.9% [0.38, 0.68]|0.853 / 1.000|
|0.6b|unfiltered|eq_8|gold_vs_neg|all_items|40|+0.227|57.5% [0.42, 0.72]|0.447 / 0.793|
|0.6b|unfiltered|eq_8|gold_vs_neg|wrong_gen|40|+0.227|57.5% [0.42, 0.72]|0.447 / 0.793|
|0.6b|unfiltered|eq_8|gold_vs_own_wrong|wrong_parsed|40|+0.531|72.5% [0.57, 0.85]|0.005 / 0.024|
|0.6b|unfiltered|eq_8|gold_vs_own_wrong|wrong_style_matched|8|-0.125|37.5% [0.12, 0.75]|0.707 / 1.000|
|0.6b|unfiltered|eq_8|self_preference_both_wrong_distinct|own_vs_other|34|-0.123|52.9% [0.35, 0.68]|0.887 / 1.000|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|0.6b|littlelearner|k5|74|0|0|0|74|0.0%|—|
|0.6b|littlelearner|beyond|70|0|0|0|70|0.0%|—|
|0.6b|littlelearner|near_6_7|35|0|0|0|35|0.0%|—|
|0.6b|littlelearner|eq_8|35|0|0|0|35|0.0%|—|
|0.6b|unfiltered|k5|78|0|0|2|76|0.0%|—|
|0.6b|unfiltered|beyond|80|0|0|0|80|0.0%|—|
|0.6b|unfiltered|near_6_7|40|0|0|0|40|0.0%|—|
|0.6b|unfiltered|eq_8|40|0|0|0|40|0.0%|—|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

