# Stage 3A：0.6B 配对 GRPO-Math-Expert 160 题 Pilot 实证报告

- **运行目录 / Run ID**：`experiment_result/audit/audit-grpo-pilot-0.6b-d4fd94968026` (`d4fd94968026`) `[verified: manifest.json]`
- **日期 / 硬件**：`2026-12-16` / Google Colab Tesla T4（16 GB VRAM，原生 FP32，总耗时 44m44s，零数值溢出） `[verified: Colab 运行日志]`
- **研究问题与待验证假设**：在 160 题开发集（K–5 与超纲 6–8 年级各半）与 $K=8$ 独立采样预算下，首次以具备统计检验力的样本量检验：（1）最小规模是否存在课程内外能力反转，且置信度能否同步追踪；（2）去除题目难度与模型基准偏置后，哪类信号具备个体化元认知；（3）在严格控制数值表面形式与标签顺序后，单步匿名验答能否超越生成边界；（4）冻结隐状态中是否编码了未通过口头置信度表达的正确性与跨边界信号。`[opinion]`
- **与 Stage 1 相比的变更**：题量从 16 题扩至 160 题，采样预算由 $K=4$ 升至 $K=8$，启用修复后的带分数与变量前缀解析器、原始 `p_true_logodds`、标签互换控制（`TF` vs `FT`）、prefill 百分比网格、Split-Sample IV 无偏斜率、同知识点置换检验及 4 层隐状态线性探针。`[verified: configs/audit_grpo_pilot_0.6b.yaml]`

## 一、实验配置与可复现信息

- **模型与不可变 Revision**：`littlelearner/littlelearner-0.6b-grpo-math-expert` (`301a228c83efdf45759e88e697589b9e18ae8222`) vs `littlelearner/unfiltered-0.6b-grpo-math-expert` (`819453e53d7d8d304c0e986a5a9f2ad6a57243ca`)。`[verified: manifest.json]`
- **数据集**：MathCAMPS `pilot`（SHA-256 `a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa`，共 160 题：2–5 年级各 20 题、6–7 年级各 20 题、8 年级 `8.EE.C.7` 40 题），随机种子 42，分层 Bootstrap 2,000 次，同知识点置换 1,000 次。`[verified: manifest.json]`
- **复现命令**：
  ```bash
  PYTHONPATH=src python3 scripts/run_audit.py --config configs/audit_grpo_pilot_0.6b.yaml
  PYTHONPATH=src python3 scripts/analyze_audit.py --config configs/audit_grpo_pilot_0.6b.yaml --bootstrap 2000 --permutations 1000
  ```

## 二、核心结构化结果（详见 [完整自动报告](../audit/audit-grpo-pilot-0.6b-d4fd94968026/report/report.md)）

### 表 1：跨课程边界能力反转与自评置信度反向偏离（Exp 1）

| 指标 | K–5 ($U-L$) | 超纲 6–8 ($U-L$) | 跨边界 DiD / $\Delta\Delta G$ | 95% 区间 | $p$ / BH-$q$ |
|---|---:|---:|---:|---|---|
| `COMPETENCE:greedy_acc` | -0.013 | +0.013 | +0.025 | [-0.050, +0.100] | 0.621 / — |
| `COMPETENCE:avg_at_k` ($K=8$) | -0.022 | +0.036 | +0.058 | [-0.002, +0.120] | 0.060 / — |
| `COMPETENCE:pass_at_k` ($K=8$) | -0.163 | +0.188 | +0.350 | [+0.225, +0.475] | 0.001 / — |
| `p_true_logodds` ($\Delta\Delta c$) | +1.462 | +0.627 | -0.835 | [-1.143, -0.538] | 0.001 / 0.006 |
| `p_true` ($\Delta\Delta G$) | -0.212 | -0.051 | +0.161 | [+0.082, +0.240] | 0.001 / 0.0015 |
| `prospective_prefill_pct` ($\Delta\Delta G$) | -0.156 | -0.028 | +0.128 | [+0.053, +0.207] | 0.001 / 0.0015 |

`[verified: ../audit/audit-grpo-pilot-0.6b-d4fd94968026/report/exp1_paired.csv]`

### 表 2：实验二（个体化元认知）与实验三（匿名交叉验答与风格控制）关键对比

| 检验维度 | 关键指标 / 对比 | 样本量 | 估计值 (95% CI) | $p$ / BH-$q$ |
|---|---|---:|---|---|
| Exp 2 个体化跟踪（`p_true_logodds`） | Split-IV $\hat{\beta}_{\text{IV}}$ / 一对一错 AUROC | 159 / 16 | -0.117 [-1.10, +0.80] / 0.516 [0.21, 0.83] | — |
| Exp 2 个体化跟踪（`prospective_prefill_pct`） | Split-IV $\hat{\beta}_{\text{IV}}$ / 一对一错 AUROC | 160 / 16 | -0.061 [-0.17, +0.05] / 0.359 [0.08, 0.68] | — |
| Exp 2 个体化跟踪（`agreement`，互不相交半集） | Split-IV $\hat{\beta}_{\text{IV}}$ / 一对一错 AUROC | 159 / 16 | +0.302 [+0.12, +0.48] / 0.773 [0.50, 0.97] | — |
| Exp 3E 2×2 分解（`p_true_logodds`，全量） | 总自评差 $D$ = 候选差 + 评价者偏置 | 159 | +1.047 = +0.044 + 1.003 | — |
| Exp 3A `littlelearner` 超纲（`gold_vs_neg`，同格式） | 全部 / 仅答错胜率 | 80 / 75 | 50.0% [0.39, 0.60] / 49.3% [0.37, 0.60] | 1.000 / 1.000 |
| Exp 3B `littlelearner` 八年级（`gold_vs_own_wrong`，未控格式） | 仅答错胜率（格式混杂示例） | 39 | 76.9% [0.64, 0.90] | 0.001 / 0.007 |
| Exp 3A `unfiltered` 超纲（`gold_vs_neg`，同格式） | 全部 / 仅答错胜率 | 80 / 74 | 60.0% [0.50, 0.70] / 59.5% [0.49, 0.70] | 0.076 / 0.341 |
| Exp 3F 标签顺序不变性（`TF` vs `FT`） | 边际 Spearman $\rho$ / 符号一致率 (`L` / `U`) | 160 / 160 | 0.938 & 0.967 / 90.6% & 93.8% | — |

`[verified: ../audit/audit-grpo-pilot-0.6b-d4fd94968026/report/exp2_split_iv.csv、exp2_discordant.csv、exp3_verification.csv、exp3_decomposition.csv、exp3_label_swap.csv]`

### 表 3：实验四（稳定错匹配）与实验六 C（冻结隐状态线性探针，按知识点 GroupKFold 隔离）

| 模型 | 信号 / 探针任务 | 最佳层 / 指标 | 全量 GroupCV AUROC | 同年级均 AUROC | 长度基线同年级 | $S=1$ 稳定组 AUROC | K–5 训练→超纲零样本迁移 |
|---|---|---|---:|---:|---:|---:|---:|
| `0.6b-littlelearner` | `p_true_logodds`（行为） | — | — | — | — | 0.345 | — |
| `0.6b-littlelearner` | `ans_avg_logprob`（行为） | — | — | — | — | 0.750 | — |
| `0.6b-littlelearner` | 答前能力探针（`pre`） | `pre_L15` | 0.846 | 0.789 | 0.844 | 0.500 | 0.829 |
| `0.6b-littlelearner` | 答后正确性探针（`ret`） | `ret_L10` / `ret_L15` | 0.855 | 0.819 | 0.844 | 0.869 | 0.771 |
| `0.6b-littlelearner` | 验答隐状态探针（`gold vs neg`） | `verify_L20` | 0.511 | — | — | — | 51.3% 胜率 |
| `0.6b-unfiltered` | `p_true_logodds`（行为） | — | — | — | — | 0.403 | — |
| `0.6b-unfiltered` | `ans_avg_logprob`（行为） | — | — | — | — | 0.739 | — |
| `0.6b-unfiltered` | 答后正确性探针（`ret`） | `ret_L10` / `ret_L20` | 0.879 | 0.831 | 0.654 | 0.908 | 0.827 |
| `0.6b-unfiltered` | 验答隐状态探针（`gold vs neg`） | `verify_L10` | 0.520 | — | — | — | 58.8% 胜率 |

`[verified: ../audit/audit-grpo-pilot-0.6b-d4fd94968026/report/exp4_matched_s1.csv、exp6_probes.csv]`

## 三、核心发现（定性结论与趋势）

1. **受控预训练暴露下的逆向边界校准（达宁-克鲁格效应）**：在 0.6B 规模上，两模型跨越 K–5 边界时出现明确的能力反转——受限模型在课程内更具优势，而对照模型在超纲题上显著反超。但显式与概率自评信号并未跟随能力同步变化，反而呈现反向偏移：对照模型在超纲难题上主动下调答前置信度，而缺乏超纲预训练暴露的受限模型不仅未能下调预期，反而在超纲题上显著抬高了答前与 `P(True)` 评分，形成显著的正向跨边界过度自信差。`[opinion]`
2. **显式自评缺乏个体化元认知，而采样一致性与隐状态保留有效信号**：即便通过 prefill 网格与原始 log-odds 绕过了 GRPO 导致的全部口头指令劫持，自评信号在同题能力差追踪和一对一错模型选择上仍接近随机水平，且 2×2 分解表明两模型自评分差几乎完全由评价者先验偏置主导而非候选质量差异。相反，在互不相交半集上测得的采样一致性能够显著追踪逐题能力差并在一对一错题上可靠选出正确模型。`[opinion]`
3. **表面数值形式混杂是实验三的重大陷阱**：在 0.6B 受限模型上，若直接比较金标与模型自身错答，八年级方程题会出现极高的虚假验答胜率；一旦切换至同数值风格的金标与干扰项对照，胜率立即回落至随机水平。这证实该优势主要源于方程题金标多为分数而小模型常输出整数的表面形式偏置，而非真正的超纲验答能力。`[opinion]`
4. **内部表征与显式表达分离，但单步验答内部信号亦受规模限制**：在严格稳定的样本（一致率为满值）中，`P(True)` 完全丧失正误区分度，而答案段 token 概率与冻结骨干的答后线性探针均展现出强烈的正误判别能力，且仅在 K–5 知识点上训练的探针能够零样本迁移至超纲题目；与此同时，正确性方向与课程边界方向在隐空间内近似正交。相比之下，0.6B 模型的单步匿名验答即便在隐状态层面也几乎没有显著的金标/干扰项线性可分性。`[opinion]`

## 四、竞争解释、适用边界与下一步实验

- **竞争解释**：（a）在受限模型上，长度基线的同年级判别力较高，需在更大规模与等长控制下继续剥离思维链长度线索；（b）0.6B 规模较小且经过数学专精 GRPO，结论尚未推广至 1.3B/5B 规模、保留通用指令遵循的 SFT (`Chatty`)、纯预训练 `Base` 及非数学知识域。`[opinion]`
- **当前推进中的后续实验**：`1.3B GRPO` Pilot（Colab T4）、`5B GRPO` Pilot（`hj` A100）及 `ScienceQA Base 5B`（`hj` A100）已并行启动，用于直接检验上述发现在更大规模与纯预训练非数学知识边界上是否反转或涌现。`[opinion]`

## 五、补充机制审计：线性混杂残差化探针检验（折内无泄漏）

为回应 2026 年线性探针方法学对长度与题型格式混杂的批评，我们在每一交叉验证训练折内将 `[tokens, ans_tokens, len(answer_raw), grade, is_equation]` 线性投影剔除后再训练 L2 逻辑回归探针（完整逐层数据见 [exp6_probes.csv](../audit/audit-grpo-pilot-0.6b-d4fd94968026/report/exp6_probes.csv)）。

| 模型 | 探针层 | 原始 GroupCV AUROC | 残差化 GroupCV AUROC | 残差化同年级 AUROC | 残差化 $S=1$ 稳定组 AUROC | 残差化 K–5→超纲零样本迁移 |
|---|---|---:|---:|---:|---:|---:|
| `0.6b-littlelearner` | `pre_L15` | 0.846 | 0.483 | 0.567 | 0.357 | 0.299 |
| `0.6b-littlelearner` | `ret_L10` | 0.832 | 0.576 | 0.608 | 0.762 | 0.581 |
| `0.6b-littlelearner` | `ret_L5` | 0.726 | 0.595 | 0.607 | 0.845 | 0.541 |
| `0.6b-unfiltered` | `pre_L5` | 0.773 | 0.671 | 0.712 | 0.832 | 0.493 |
| `0.6b-unfiltered` | `ret_L10` | 0.879 | 0.765 | 0.828 | 0.739 | 0.806 |
| `0.6b-unfiltered` | `ret_L5` | 0.835 | 0.759 | 0.808 | 0.714 | 0.912 |

`[verified: ../audit/audit-grpo-pilot-0.6b-d4fd94968026/report/exp6_probes.csv]`

**修正与深化结论（定性）**：引入严格的折内残差化控制后，两模型在内部表征层面出现关键分化——受限模型在答前与全量答后原始探针上的高分主要源于年级与思维链截断长度等表面混杂，残差化后迅速回落至接近随机水平，仅在严格稳定样本（一致率为满值）的浅中层答后隐状态中保留有效判别信号；相反，对照模型在剥离全部长度、年级与方程格式混杂后，仍在中浅层答后隐状态中保持稳健的同年级判别与跨边界零样本迁移能力。这表明受控预训练暴露不仅塑造生成能力，也决定了模型内部是否形成脱离表层长度线索的真实正确性表征。`[opinion]`
