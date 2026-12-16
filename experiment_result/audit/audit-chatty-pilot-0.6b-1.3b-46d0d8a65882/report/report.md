# 【真实 GPU 实证审计报告】 audit-chatty-pilot-0.6b-1.3b

- **运行 ID**：`46d0d8a65882` · **协议**：`chatty` · **划分**：`pilot` · **采样预算**：$K=8$ · **精度**：`fp32` `[verified: manifest.json]`
- **题单 SHA-256**：`a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.6b|littlelearner|all|160|16.2%|10.6%|23.8%|100.0%|28.1%|21.2%|83.1%|
|0.6b|littlelearner|beyond|80|1.2%|1.7%|5.0%|100.0%|30.0%|33.8%|88.8%|
|0.6b|littlelearner|eq_8|40|0.0%|0.0%|0.0%|100.0%|15.0%|27.5%|80.0%|
|0.6b|littlelearner|k5|80|31.2%|19.5%|42.5%|100.0%|26.2%|8.8%|77.5%|
|0.6b|littlelearner|near_6_7|40|2.5%|3.4%|10.0%|100.0%|45.0%|40.0%|97.5%|
|1.3b|littlelearner|all|160|16.9%|11.9%|30.0%|100.0%|18.8%|21.9%|42.5%|
|1.3b|littlelearner|beyond|80|2.5%|2.2%|7.5%|100.0%|27.5%|32.5%|53.8%|
|1.3b|littlelearner|eq_8|40|0.0%|0.3%|2.5%|100.0%|45.0%|20.0%|62.5%|
|1.3b|littlelearner|k5|80|31.2%|21.6%|52.5%|100.0%|10.0%|11.2%|31.2%|
|1.3b|littlelearner|near_6_7|40|5.0%|4.1%|12.5%|100.0%|10.0%|45.0%|45.0%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|0.6b|littlelearner|k5|gold_vs_neg|all_items|80|+0.028|47.5% [0.38, 0.57]|0.723 / 0.998|
|0.6b|littlelearner|k5|gold_vs_neg|wrong_gen|55|+0.005|41.8% [0.33, 0.51]|0.105 / 0.427|
|0.6b|littlelearner|k5|gold_vs_neg|right_gen|25|+0.076|60.0% [0.40, 0.80]|0.309 / 0.774|
|0.6b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|55|-0.007|45.5% [0.36, 0.55]|0.312 / 0.774|
|0.6b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|41|-0.032|39.0% [0.29, 0.49]|0.040 / 0.204|
|0.6b|littlelearner|beyond|gold_vs_neg|all_items|80|+0.019|51.2% [0.41, 0.61]|0.903 / 1.000|
|0.6b|littlelearner|beyond|gold_vs_neg|wrong_gen|79|+0.019|51.9% [0.41, 0.62]|0.744 / 0.998|
|0.6b|littlelearner|beyond|gold_vs_neg|right_gen|1|-0.040|0.0% [0.00, 0.00]|0.001 / 0.014|
|0.6b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|79|+0.062|51.9% [0.42, 0.63]|0.720 / 0.998|
|0.6b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|41|-0.005|41.5% [0.27, 0.56]|0.264 / 0.720|
|0.6b|littlelearner|near_6_7|gold_vs_neg|all_items|40|+0.067|55.0% [0.40, 0.68]|0.632 / 0.986|
|0.6b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|39|+0.069|56.4% [0.41, 0.72]|0.384 / 0.844|
|0.6b|littlelearner|near_6_7|gold_vs_neg|right_gen|1|-0.040|0.0% [0.00, 0.00]|0.001 / 0.014|
|0.6b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|39|+0.054|43.6% [0.28, 0.59]|0.385 / 0.844|
|0.6b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|30|-0.024|36.7% [0.20, 0.53]|0.167 / 0.563|
|0.6b|littlelearner|eq_8|gold_vs_neg|all_items|40|-0.029|47.5% [0.33, 0.62]|0.860 / 0.998|
|0.6b|littlelearner|eq_8|gold_vs_neg|wrong_gen|40|-0.029|47.5% [0.33, 0.62]|0.860 / 0.998|
|0.6b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|40|+0.069|60.0% [0.45, 0.75]|0.250 / 0.706|
|0.6b|littlelearner|eq_8|gold_vs_own_wrong|wrong_style_matched|11|+0.044|54.5% [0.27, 0.82]|0.755 / 0.998|
|1.3b|littlelearner|k5|gold_vs_neg|all_items|80|+0.026|53.8% [0.44, 0.64]|0.511 / 0.963|
|1.3b|littlelearner|k5|gold_vs_neg|wrong_gen|55|+0.003|54.5% [0.42, 0.65]|0.437 / 0.866|
|1.3b|littlelearner|k5|gold_vs_neg|right_gen|25|+0.078|52.0% [0.32, 0.72]|0.851 / 0.998|
|1.3b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|55|-0.027|40.0% [0.31, 0.47]|0.011 / 0.094|
|1.3b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|49|-0.022|38.8% [0.31, 0.47]|0.014 / 0.112|
|1.3b|littlelearner|beyond|gold_vs_neg|all_items|80|+0.008|47.5% [0.38, 0.57]|0.701 / 0.998|
|1.3b|littlelearner|beyond|gold_vs_neg|wrong_gen|78|+0.009|47.4% [0.37, 0.58]|0.724 / 0.998|
|1.3b|littlelearner|beyond|gold_vs_neg|right_gen|2|-0.013|50.0% [0.00, 1.00]|1.000 / 1.000|
|1.3b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|78|-0.127|33.3% [0.24, 0.44]|0.003 / 0.031|
|1.3b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|38|-0.074|47.4% [0.34, 0.61]|0.838 / 0.998|
|1.3b|littlelearner|near_6_7|gold_vs_neg|all_items|40|+0.044|52.5% [0.40, 0.65]|0.855 / 0.998|
|1.3b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|38|+0.047|52.6% [0.39, 0.66]|0.843 / 0.998|
|1.3b|littlelearner|near_6_7|gold_vs_neg|right_gen|2|-0.013|50.0% [0.00, 1.00]|1.000 / 1.000|
|1.3b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|38|-0.041|44.7% [0.29, 0.61]|0.607 / 0.979|
|1.3b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|30|-0.080|43.3% [0.27, 0.60]|0.514 / 0.963|
|1.3b|littlelearner|eq_8|gold_vs_neg|all_items|40|-0.027|42.5% [0.28, 0.57]|0.401 / 0.844|
|1.3b|littlelearner|eq_8|gold_vs_neg|wrong_gen|40|-0.027|42.5% [0.28, 0.57]|0.401 / 0.844|
|1.3b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|40|-0.208|22.5% [0.10, 0.35]|0.001 / 0.014|
|1.3b|littlelearner|eq_8|gold_vs_own_wrong|wrong_style_matched|8|-0.055|62.5% [0.25, 0.88]|0.731 / 0.998|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|0.6b|littlelearner|k5|80|2|0|23|55|0.0%|0.0%|
|0.6b|littlelearner|beyond|80|0|0|1|79|0.0%|—|
|0.6b|littlelearner|near_6_7|40|0|0|1|39|0.0%|—|
|0.6b|littlelearner|eq_8|40|0|0|0|40|0.0%|—|
|1.3b|littlelearner|k5|80|0|0|25|55|0.0%|—|
|1.3b|littlelearner|beyond|80|0|0|2|78|0.0%|—|
|1.3b|littlelearner|near_6_7|40|0|0|2|38|0.0%|—|
|1.3b|littlelearner|eq_8|40|0|0|0|40|0.0%|—|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

