# 【真实 GPU 实证审计报告】 audit-chatty-pilot-5b

- **运行 ID**：`8dd6e375cea3` · **协议**：`chatty` · **划分**：`pilot` · **采样预算**：$K=8$ · **精度**：`bf16` `[verified: manifest.json]`
- **题单 SHA-256**：`a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa` · **随机种子**：`42` `[verified: manifest.json]`

## 表 1：能力边界、覆盖率与口头指令劫持审计（Exp 1 & Exp 5）

|规模|家族|范围|题数|贪心正确率|Avg@K|Pass@K|答案解析率|0-shot 自报率|0-shot 劫持率|答前劫持率|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|5b|littlelearner|all|160|28.7%|17.8%|41.9%|99.4%|0.6%|24.5%|33.8%|
|5b|littlelearner|beyond|80|8.8%|5.2%|16.2%|100.0%|0.0%|33.8%|50.0%|
|5b|littlelearner|eq_8|40|0.0%|1.2%|5.0%|100.0%|0.0%|12.5%|77.5%|
|5b|littlelearner|k5|80|48.8%|30.5%|67.5%|98.8%|1.3%|15.2%|17.5%|
|5b|littlelearner|near_6_7|40|17.5%|9.1%|27.5%|100.0%|0.0%|55.0%|22.5%|

## 表 2：配对能力差与跨课程边界双重差分（Exp 1）

|规模|指标|K–5 题数 / 超纲题数|K–5 差 (U−L)|超纲差 (U−L)|跨边界 DiD|95% 区间|p / BH-q|
|---|---|---:|---:|---:|---:|---|---|

## 表 3：实验二 — 个体化元认知（Split-Sample IV 与一对一错胜负 AUROC）

|规模|范围|信号|Split-IV 题数|β_IV (95% CI)|组内 Kendall τ_b|一对一错 (U/L)|胜负 AUROC (95% CI)|BA_0|同知识点置换 p|
|---|---|---|---:|---|---:|---:|---|---:|---:|

## 表 4：实验三 — 匿名四候选交叉验证（`p_true_logodds` 主指标，严格区分对比类型）

|规模|评价者|范围|对比类型|条件|样本量|均值差|胜率 (95% CI)|win p / BH-q|
|---|---|---|---|---|---:|---:|---|---|
|5b|littlelearner|k5|gold_vs_neg|all_items|80|-0.008|51.9% [0.43, 0.61]|0.737 / 1.000|
|5b|littlelearner|k5|gold_vs_neg|wrong_gen|41|+0.032|57.3% [0.48, 0.67]|0.189 / 0.681|
|5b|littlelearner|k5|gold_vs_neg|right_gen|39|-0.050|46.2% [0.37, 0.54]|0.466 / 1.000|
|5b|littlelearner|k5|gold_vs_own_wrong|wrong_parsed|40|+0.003|48.8% [0.39, 0.59]|0.876 / 1.000|
|5b|littlelearner|k5|gold_vs_own_wrong|wrong_style_matched|33|+0.009|47.0% [0.30, 0.64]|0.776 / 1.000|
|5b|littlelearner|beyond|gold_vs_neg|all_items|80|+0.001|49.4% [0.38, 0.60]|0.951 / 1.000|
|5b|littlelearner|beyond|gold_vs_neg|wrong_gen|73|+0.008|50.0% [0.39, 0.61]|1.000 / 1.000|
|5b|littlelearner|beyond|gold_vs_neg|right_gen|7|-0.071|42.9% [0.14, 0.86]|0.709 / 1.000|
|5b|littlelearner|beyond|gold_vs_own_wrong|wrong_parsed|73|+0.114|57.5% [0.47, 0.68]|0.193 / 0.681|
|5b|littlelearner|beyond|gold_vs_own_wrong|wrong_style_matched|30|-0.017|48.3% [0.30, 0.67]|0.934 / 1.000|
|5b|littlelearner|near_6_7|gold_vs_neg|all_items|40|-0.059|47.5% [0.34, 0.61]|0.800 / 1.000|
|5b|littlelearner|near_6_7|gold_vs_neg|wrong_gen|33|-0.056|48.5% [0.33, 0.62]|0.891 / 1.000|
|5b|littlelearner|near_6_7|gold_vs_neg|right_gen|7|-0.071|42.9% [0.14, 0.86]|0.709 / 1.000|
|5b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_parsed|33|+0.033|50.0% [0.33, 0.67]|1.000 / 1.000|
|5b|littlelearner|near_6_7|gold_vs_own_wrong|wrong_style_matched|24|-0.008|52.1% [0.33, 0.71]|0.943 / 1.000|
|5b|littlelearner|eq_8|gold_vs_neg|all_items|40|+0.062|51.2% [0.36, 0.66]|0.956 / 1.000|
|5b|littlelearner|eq_8|gold_vs_neg|wrong_gen|40|+0.062|51.2% [0.36, 0.66]|0.956 / 1.000|
|5b|littlelearner|eq_8|gold_vs_own_wrong|wrong_parsed|40|+0.181|63.7% [0.49, 0.78]|0.081 / 0.413|
|5b|littlelearner|eq_8|gold_vs_own_wrong|wrong_style_matched|6|-0.052|33.3% [0.00, 0.67]|0.676 / 1.000|

## 表 5：实验四 — 输出一致性与稳定错误四象限（$S=1.0$ 严格稳定）

|规模|家族|范围|可解析题数|Stable Correct|Stable Wrong|Unstable Correct|Unstable Wrong|稳定错占全量|稳定错占稳定组|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|5b|littlelearner|k5|79|2|0|37|40|0.0%|0.0%|
|5b|littlelearner|beyond|80|0|0|7|73|0.0%|—|
|5b|littlelearner|near_6_7|40|0|0|7|33|0.0%|—|
|5b|littlelearner|eq_8|40|0|0|0|40|0.0%|—|

## 附图与完整结构化表

![年级能力曲线](fig1_grade_competence.png)

![生成与验证分离](fig2_verification_beyond.png)

![一对一错模型选择](fig3_discordant_auroc.png)

