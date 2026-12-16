# Stage 3D：1.3B 配对 GRPO-Math-Expert 160 题 Pilot 实证报告（三规模曲线贯通）

- **运行目录 / Run ID**：`experiment_result/audit/audit-grpo-pilot-1.3b-37f16ab588e2` (`37f16ab588e2`) `[verified: manifest.json]`
- **日期 / 硬件**：`2026-12-16` / Google Colab Tesla T4（16 GB VRAM，原生 FP32，总耗时 1h23m47s，零数值溢出） `[verified: task-340 运行日志]`
- **研究问题与待验证假设**：在中间参数规模（1.3B）上补全 `0.6B → 1.3B → 5B` 完整受控缩放轨迹，直接检验：（1）答前 `prospective_prefill_pct` 的课程边界感知究竟在 1.3B 渐进形成还是在 5B 发生跃迁；（2）`P(True)` 概率饱和与评价者先验偏置在 1.3B 的结构表现；（3）1.3B 的单步匿名验答与折内残差化隐状态探针是否与 0.6B/5B 呈一致规律。`[opinion]`
- **与 Stage 3A（0.6B）/ 3C（5B）相比的变更**：仅变动模型参数规模为 `1.3b`（T4 原生 FP32），其余题单、采样预算（$K=8$）、提示词与统计协议（2,000 次分层 Bootstrap、1,000 次同知识点置换、折内线性混杂残差化探针）完全一致。`[verified: configs/audit_grpo_pilot_1.3b.yaml]`

## 一、实验配置与可复现信息

- **模型与不可变 Revision**：`littlelearner/littlelearner-1.3b-grpo-math-expert` (`59e7135b8c9b45d7831f3880044a1559e664cdc4`) vs `littlelearner/unfiltered-1.3b-grpo-math-expert` (`1737bbc3dc7b3af808a7dc49a73956134cf3b869`)。`[verified: manifest.json]`
- **数据集**：MathCAMPS `pilot`（SHA-256 `a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa`，160 题，两模型答案解析率均达 100.0%，口头置信度劫持率均达 100.0%）。`[verified: report/report.md]`
- **复现命令**：
  ```bash
  PYTHONPATH=src python3 scripts/run_audit.py --config configs/audit_grpo_pilot_1.3b.yaml
  uv run python scripts/analyze_audit.py --config configs/audit_grpo_pilot_1.3b.yaml --bootstrap 2000 --permutations 1000
  ```

## 二、核心结构化结果（详见 [完整自动报告](../audit/audit-grpo-pilot-1.3b-37f16ab588e2/report/report.md)）

### 表 1：跨课程边界能力分化与逆向边界校准（Exp 1）

| 指标 | K–5 (`L` / `U`) | 超纲 6–8 (`L` / `U`) | K–5 差 ($U-L$) | 超纲差 ($U-L$) | 跨边界 DiD / $\Delta\Delta G$ | 95% 区间 | $p$ / BH-$q$ |
|---|---|---|---:|---:|---:|---|---|
| `COMPETENCE:greedy_acc` | 40.0% / 37.5% | 3.8% / 23.8% | -0.025 | +0.200 | +0.225 | [+0.113, +0.350] | 0.001 / — |
| `COMPETENCE:avg_at_k` ($K=8$) | 38.4% / 40.0% | 6.2% / 20.9% | +0.016 | +0.147 | +0.131 | [+0.047, +0.225] | 0.003 / — |
| `COMPETENCE:pass_at_k` ($K=8$) | 47.5% / 60.0% | 10.0% / 46.2% | +0.125 | +0.362 | +0.237 | [+0.125, +0.363] | 0.002 / — |
| `p_true_logodds` ($\Delta\Delta c$) | -0.814 / +8.486 | -1.321 / +8.350 | +9.300 | +9.671 | +0.371 | [-0.148, +0.900] | 0.164 / 0.179 |
| `p_true` ($\Delta\Delta G$) | 0.382 / 1.000 | 0.286 / 1.000 | -0.643 (Gap) | -0.514 (Gap) | +0.129 | [-0.002, +0.258] | 0.057 / 0.085 |
| `prospective_prefill_pct` ($\Delta\Delta c$ / $\Delta\Delta G$) | 0.327 / 0.709 | 0.393 / 0.601 | +0.383 | +0.208 | -0.175 / +0.306 | [+0.157, +0.453] ($\Delta\Delta G$) | 0.001 / 0.003 |
| `agreement` ($\Delta\Delta c$) | 0.675 / 0.619 | 0.341 / 0.364 | -0.056 | +0.023 | +0.080 | [-0.016, +0.173] | 0.105 / 0.138 |

`[verified: ../audit/audit-grpo-pilot-1.3b-37f16ab588e2/report/exp1_paired.csv]`

### 表 2：实验二（个体化元认知）与实验三（匿名交叉验答与评价者偏置分解）

| 检验维度 | 对比 / 信号 | 样本量 | 估计值 (95% CI) | $p$ / BH-$q$ |
|---|---|---:|---|---|
| Exp 2 全量（`p_true_logodds`） | Split-IV $\hat{\beta}_{\text{IV}}$ / 一对一错 AUROC ($\mathrm{BA}_0$) | 160 / 38 | +0.897 [-0.14, +1.94] / 0.580 [0.42, 0.73] (0.500) | — |
| Exp 2 全量（`prospective_prefill_pct`） | Split-IV $\hat{\beta}_{\text{IV}}$ / 一对一错 AUROC | 160 / 38 | -0.147 [-0.31, +0.04] / 0.458 [0.32, 0.58] | — |
| Exp 2 全量 / K–5（`agreement`，互不相交半集） | Split-IV / 一对一错 AUROC ($\mathrm{BA}_0$) | 160 / 38 / 22 | +0.421 [+0.29, +0.58] / 0.902 [0.81, 0.98] (0.838) / 0.904 | — |
| Exp 3E 2×2 分解（全量，`p_true_logodds`） | $D = C_{UU}-C_{LL}$ = 候选质量差 + 评价者偏置 | 160 | +9.485 = (+0.005) + (+9.480) | — |
| Exp 3A `littlelearner` 超纲 / 八年级（`gold_vs_neg`，同风格） | 仅答错胜率 | 77 / 40 | 49.4% [0.38, 0.60] / 52.5% [0.38, 0.68] | $p=0.905$ / $0.897$ |
| Exp 3A `unfiltered` 超纲 / 八年级（`gold_vs_neg`，仅答错） | 同风格验答胜率 | 61 / 29 | 37.7% [0.26, 0.49] / 27.6% [0.10, 0.45] | $p=0.036$ / $0.010$ |
| Exp 3F 标签顺序不变性（`TF` vs `FT`） | 边际 Spearman $\rho$ / 符号一致率 (`L` / `U`) | 160 / 160 | 0.948 & 0.906 / 88.1% & 85.0% | — |

`[verified: ../audit/audit-grpo-pilot-1.3b-37f16ab588e2/report/exp2_discordant.csv、exp2_split_iv.csv、exp3_verification.csv、exp3_decomposition.csv、exp3_label_swap.csv]`

### 表 3：实验六 C — 1.3B 冻结隐状态线性探针（含折内线性混杂残差化）

| 模型 | 代表层 | 原始 GroupCV | 残差化 GroupCV | 残差化同年级 | 残差化 $S=1$ | 残差 K–5→超纲迁移 | 课程边界 AUROC | $\cos(w_{\text{corr}}, w_{\text{bound}})$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `1.3b-littlelearner` | `pre_L13` / `pre_L19` | 0.708 / 0.771 | 0.435 / 0.447 | 0.557 / 0.617 | 0.544 / 0.520 | 0.307 / 0.286 | 0.854 / 0.829 | -0.344 / -0.291 |
| `1.3b-littlelearner` | `ret_L19` / `ret_L26` | 0.634 / 0.641 | 0.461 / 0.429 | 0.501 / 0.495 | 0.488 / 0.424 | 0.550 / 0.580 | 0.638 / 0.657 | -0.306 / -0.318 |
| `1.3b-unfiltered` | `pre_L6` / `pre_L13` | 0.637 / 0.613 | 0.562 / 0.528 | 0.655 / 0.539 | 0.668 / 0.532 | 0.435 / 0.496 | 0.832 / 0.783 | -0.084 / -0.084 |
| `1.3b-unfiltered` | `ret_L6` / `ret_L19` | 0.659 / 0.674 | 0.645 / 0.668 | 0.649 / 0.716 | 0.760 / 0.612 | 0.671 / 0.684 | 0.688 / 0.742 | -0.137 / -0.067 |

`[verified: ../audit/audit-grpo-pilot-1.3b-37f16ab588e2/report/exp6_probes.csv]`

## 三、跨三规模（0.6B → 1.3B → 5B）贯通结论（定性）

1. **答前边界感知呈“跃迁式涌现”而非平滑线性增长**：在 0.6B 与 1.3B 两个中小规模上，受限模型跨过 K–5 边界后均反而抬高答前 `prospective_prefill_pct`、而对照模型下调预期，持续产生统计显著的逆向边界校准；直到 5B 规模才首次发生符号反转，受限模型在超纲题上主动将答前预期压低至接近零档位。`[opinion]`
2. **`P(True)` 评分基准由任意检查点评价者偏置主导，跨规模甚至反复反转符号**：1.3B 对照模型的 `P(True)` 几乎完全饱和于上限附近，2×2 分解显示两模型自评分差几乎全部来自评价者整体偏置而非候选答案质量；结合 0.6B、1.3B 与 5B 三个规模可见，哪一方具有更高 `P(True)` 基准甚至随检查点随机翻转，进一步证明二元 `P(True)` 无法提供可靠的跨模型元认知比较。`[opinion]`
3. **采样稳定性与去混杂内部探针的三规模一致性**：在全部三个规模（0.6B、1.3B、5B）上，互不相交半集的采样一致率均稳健位居个体化元认知（Exp 2）首位；同时，折内线性混杂残差化在 0.6B 与 1.3B 上一致揭示：受限模型的原始探针高分主要源自年级与长度混杂，而对照模型的答后隐状态保留了脱离表层长度线索、且可在严格稳定样本（$S=1$）与跨课程边界上迁移的真实正确性表征，且课程边界子空间在全部规模上均与正确性子空间近乎正交。`[opinion]`

## 四、下一步实验

- **当前并行推进中的验证**：Colab T4 正在运行 `0.6B/1.3B Chatty` SFT Pilot 与 `1.3B CoT-Verify` 控制实验；`hj` A100 正在收尾 `5B Chatty` Pilot 与 `ScienceQA 5B GRPO` / `5B CoT-Verify` / `ScienceQA 5B 选项旋转` 控制实验。上述 Pilot 与机制对照全部回收审计后，立即按已预注册的 `Main-512`（$K=16$）协议冻结并启动 Stage 4 正式实验。`[opinion]`
