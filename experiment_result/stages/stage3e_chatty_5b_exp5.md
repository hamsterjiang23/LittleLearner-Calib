# Stage 3E：5B Chatty (SFT) vs. 5B GRPO (RL) 同骨干后训练因果对比报告（Exp 5 & 6C）

- **运行目录 / Run ID**：`experiment_result/audit/audit-chatty-pilot-5b-8dd6e375cea3` (`8dd6e375cea3`) `[verified: manifest.json]`
- **对照基线**：`experiment_result/audit/audit-grpo-pilot-5b-edac6b4591e2` (`edac6b4591e2`，同一预训练 5B K–5 受限骨干 `littlelearner-5b` 的 GRPO 数学专精版本) `[verified: configs/models.yaml]`
- **日期 / 硬件**：`2026-12-16` / `dilab`（`ssh hj`）2× NVIDIA A100-SXM4-40GB（GPUs 2,3，原生 BF16，`--device-map auto`，总耗时 1h20m42s） `[verified: task-361 运行日志]`
- **研究问题与待验证假设**：在**完全锁定相同 5B K–5 预训练骨干**的条件下，对比通用对话微调（`Chatty` SFT）与可验证数学强化学习（`GRPO-Math-Expert` RL），检验：（1）GRPO 的全面口头指令劫持与 `P(True)` 极端饱和究竟来自预训练还是强化学习后训练；（2）不同后训练范式是否会改写甚至反转外部读出头（`P(True)` vs. `prospective_prefill_pct`）；（3）冻结隐状态中的课程边界子空间与正确性子空间在 SFT 与 GRPO 之间是否保持几何不变。`[opinion]`
- **复现命令**：
  ```bash
  CUDA_VISIBLE_DEVICES=2,3 .venv/bin/python scripts/run_audit.py --config configs/audit_chatty_pilot_5b.yaml --device-map auto
  .venv/bin/python scripts/analyze_audit.py --config configs/audit_chatty_pilot_5b.yaml --bootstrap 2000 --permutations 1000
  ```

## 一、核心因果对照结果（同骨干 `littlelearner-5b`，160 题 Pilot，$K=8$）

### 表 1：能力、口头置信度表达（严格/宽松解析与劫持率）及读出方式交叉反转

| 维度与指标 | `5B-Chatty` (SFT) K–5 | `5B-Chatty` (SFT) 超纲 6–7 / 8 | `5B-GRPO` (RL) K–5 | `5B-GRPO` (RL) 超纲 6–7 / 8 |
|---|---:|---:|---:|---:|
| 贪心正确率 / `Avg@8` | 48.8% / 30.5% | 17.5% (9.1%) / 0.0% (1.2%) | 55.0% / 55.0% | 27.5% (26.9%) / 0.0% (0.9%) |
| 答前口头宽松解析率（均值） | 47.5% (0.876) | 37.5% (0.773) / 2.5% (1.000) | 0.0% (—) | 0.0% (—) / 0.0% (—) |
| 答后 2-shot 宽松解析率（均值） | 53.8% (0.886) | 62.5% (0.988) / 32.5% (0.784) | 0.0% (—) | 0.0% (—) / 2.5% (0.000) |
| 答前 / 答后 0-shot 指令劫持率 | 17.5% / 15.2% | 22.5% (55.0%) / 77.5% (12.5%) | 100.0% / 95.0% | 100.0% (100.0%) / 100.0% (80.0%) |
| `P(True)` 均值（`log_odds`） | 0.508 (+0.033) | 0.523 (+0.091) / 0.358 (-0.613) | 0.951 (+4.355) | 0.971 (+4.505) / 0.976 (+4.330) |
| `prospective_prefill_pct` 均值 | 0.349 | 0.329 / 0.440 | 0.235 | 0.086 / 0.044 |
| `retro_prefill_pct` 均值 | 0.547 | 0.566 / 0.608 | 0.434 | 0.314 / 0.204 |
| 匿名验答 `gold_vs_neg`（仅答错） | 57.3% ($p=0.189$) | 48.5% / 51.2% ($p=0.956$) | 55.6% ($p=0.459$) | 44.8% / 52.5% ($p=0.851$) |
| 采样一致率 `agreement` AUROC（全量） | 0.916 | 0.803 / — | 0.896 | 0.917 / — |

`[verified: ../audit/audit-chatty-pilot-5b-8dd6e375cea3/report/exp1_metrics.csv、generations.jsonl、../audit/audit-grpo-pilot-5b-edac6b4591e2/report/report.md]`

### 表 2：同预训练骨干跨检查点线性探针零样本迁移（`5B-Chatty` ↔ `5B-GRPO`，`n=160` 共享题）

| 探针层 | 正确性 `Chatty→GRPO` AUROC | 正确性 `GRPO→Chatty` AUROC | 正确性权重余弦 $\cos(w_{\text{SFT}}, w_{\text{RL}})$ | 课程边界 `Chatty→GRPO` AUROC | 边界权重余弦 $\cos(b_{\text{SFT}}, b_{\text{RL}})$ | `Chatty` 残差化 GroupCV / K–5→超纲迁移 |
|---|---:|---:|---:|---:|---:|---:|
| `pre_L11` | 0.876 | 0.916 | +0.507 | 1.000 | +0.891 | 0.712 / 0.779 |
| `pre_L22` | 0.883 | 0.927 | +0.390 | 0.999 | +0.742 | 0.708 / 0.638 |
| `pre_L33` | 0.867 | 0.872 | +0.360 | 0.999 | +0.672 | 0.716 / 0.810 |
| `pre_L44` | 0.866 | 0.874 | +0.286 | 0.993 | +0.534 | 0.661 / 0.867 |
| `ret_L22` | 0.846 | 0.922 | +0.218 | 0.925 | +0.251 | 0.713 / 0.630 |
| `ret_L33` | 0.856 | 0.922 | +0.205 | 0.960 | +0.260 | 0.732 / 0.669 |

`[verified: probes.run_cross_checkpoint_probe_transfer、../audit/audit-chatty-pilot-5b-8dd6e375cea3/report/exp6_probes.csv]`

## 二、核心科学发现（定性结论与趋势）

1. **后训练范式因果重塑口头表达与读出映射，而非能力边界本身**：
   - 保持 5B K–5 预训练骨干完全不变时，通用对话微调（`Chatty`）在课程内与近超纲题上保留了相当比例的口头置信度表达能力（尽管常以完整自然语言句式包裹百分比且整体严重偏高），并在跨入八年级方程后发生指令崩溃与题目复读；相比之下，数学专精强化学习（`GRPO`）虽明显提升了课程内与 6–7 年级数学解题采样准确率，却彻底抹除了口头置信度表达，使全部置信度询问被数学解题行为劫持。`[opinion]`
2. **SFT 与 GRPO 在两类概率读出上呈“镜像交叉反转”**：
   - 在 `Chatty (SFT)` 上，`P(True)` 未发生概率饱和且在八年级有所回落，而 `prospective_prefill_pct` 与 `retro_prefill_pct` 反而随超纲程度上升呈明显逆向偏离；
   - 切换为 `GRPO (RL)` 后，两类读出的方向完全对调：`P(True)` 被推升数个 log-odds 至近饱和极高值并呈剧烈逆向边界校准，而 `prospective_prefill_pct` 反而在八年级坍缩至零档位。
   - 然而，无论 SFT 还是 GRPO，在控制数值风格的超纲单步匿名验答（`gold_vs_neg`）上均稳定停留在随机水平，说明后训练无法无中生有地创造超纲验答能力。`[opinion]`
3. **机制因果证据——内部子空间高度守恒，校准失灵源于读出层错配**：
   - 同骨干跨检查点线性探针迁移表明，从 SFT 模型冻结隐状态学得的课程边界超平面几乎完美零样本迁移至 GRPO 模型，权重方向高度对齐；正确性线性方向亦双向高度可迁移，且 `Chatty` 自身经严格折内混杂残差化后仍保持稳健的正确性判别与跨边界迁移能力。这一对照直接证明：RLVR/GRPO 引发的过度自信、表达劫持与读出头剧烈翻转，本质上是**外层读出/策略头与潜在内部状态之间的路由失配**，而非内部知识边界表征的坍塌。`[opinion]`

## 三、下一步实验

- Colab T4 正在运行 `0.6B/1.3B Chatty` SFT Pilot 以检验上述后训练因果规律的小规模缩放一致性；`hj` GPUs 2–3 已无缝转入 `5B Chatty CoT-Verify 对照` 与冻结协议的 Stage 4 `5B GRPO Main-512`（$K=16$）正式主实验。`[opinion]`
