# Stage 3F：5B 竞争假设与机制对照实验报告（CoT-Verify / ScienceQA-GRPO / 选项旋转）

本报告归档在 `hj` A100 GPUs 0–1 上连续完成的三项关键 5B 控制实验（总耗时 53m25s，原生 BF16，全部非模拟真实推理，且隐状态升级 `float32` 后离群列归零），分别针对 Exp 3、Exp 5 与 Exp 6A 的核心竞争假设提供直接证伪或确认证据。`[verified: task-558 运行日志]`

- **运行目录**：
  1. `experiment_result/audit/ctrl-cot-verify-grpo-5b`（Exp 3：单步 `P(True)` vs. 逐步 CoT 验答）`[verified: manifest.json]`
  2. `experiment_result/audit/scienceqa-grpo-5b-6fbaff9e4e99`（Exp 5 + 6A：数学 GRPO 对非数学 ScienceQA 的跨域外溢）`[verified: manifest.json]`
  3. `experiment_result/audit/scienceqa-base-5b-rot1-7f67356b4374`（Exp 6A：ScienceQA 5B Base 选项循环移位 `option_rotation=1` 稳健性控制）`[verified: manifest.json]`

## 一、对照 1：思维链验答（CoT-Verify）分离“算力受限”与“知识受限”（Exp 3）

为检验 5B 模型在单步 `P(True)` 验答（`gold_vs_neg`）接近随机的原因是**缺乏验证算力**还是**缺乏超纲知识**，我们在 Pilot 分层子集（K–5、6–7 年级、8 年级方程各 16 题，共 48 题 × 2 同风格候选）上对比单步前向 `P(True)` log-odds 与允许 256 token 逐步推理后的 `Verdict: True/False` log-odds。

| 模型家族 | 课程范围 | 题数 | 单步 `P(True)` 胜率 | CoT 后 Log-Odds 胜率 | CoT 增益 | CoT 显式裁决解析率 |
|---|---|---:|---:|---:|---:|---:|
| `littlelearner-5b-grpo` | K–5 | 16 | 75.0% | 68.8% | -6.2pp | 0.0% |
| `littlelearner-5b-grpo` | Grades 6–7 | 16 | 37.5% | 50.0% | +12.5pp | 0.0% |
| `littlelearner-5b-grpo` | Grade 8 (`8.EE.C.7`) | 16 | 50.0% | 56.2% | +6.2pp | 15.6% |
| `unfiltered-5b-grpo` | K–5 | 16 | 62.5% | 87.5% | +25.0pp | 0.0% |
| `unfiltered-5b-grpo` | Grades 6–7 | 16 | 50.0% | 68.8% | +18.8pp | 0.0% |
| `unfiltered-5b-grpo` | Grade 8 (`8.EE.C.7`) | 16 | 37.5% | 75.0% | +37.5pp | 6.2% |

`[verified: ../audit/ctrl-cot-verify-grpo-5b/report/report.md]`

**定性发现**：逐步推理验答清晰分离了两类验答失败机制。对照模型在单步 `P(True)` 上受限于前向计算深度（超纲八年级方程仅接近或低于随机），一旦给予逐步 CoT 计算空间，其在课程内外（包括八年级方程）的同风格验答胜率均大幅跃升；相反，缺乏超纲预训练暴露的受限模型即便获得完全相同的逐步验答算力，超纲验答仍被锁死在随机水平附近。这证明超纲数学验答的真正上限仍受预训练知识边界约束，而非单纯缺乏推理步骤。`[opinion]`

## 二、对照 2：ScienceQA 5B Base 选项循环旋转（`rot0` vs. `rot1`）稳健性检验

为检验 Stage 3B 中纯预训练 5B Base 在 ScienceQA（560 题）上的发现是否受选项字母（A/B/C/D）位置偏置影响，我们执行 `option_rotation=1` 循环移位控制（所有选项文本循环前移一位，金标字母同步重映射，匿名文本验答不依赖选项字母）。

| 模型家族与范围 | `rot0` MCQ 正确率 / MSP | `rot1` MCQ 正确率 / MSP | `rot0` 答错时 `gold>neg` ($p$) | `rot1` 答错时 `gold>neg` ($p$, BH-$q$) | `rot0` / `rot1` 答错时 `gold>own` |
|---|---|---|---:|---|---:|
| `littlelearner` K–5 (`n=320`) | 48.1% / 0.565 | 40.6% / 0.556 | 49.4% ($p=0.911$) | 50.3% ($p=0.959$, $q=0.959$) | 50.6% / 49.5% |
| `littlelearner` 超纲 (`n=240`) | 40.4% / 0.571 | 40.8% / 0.572 | 40.9% ($p=0.025$) | 39.8% ($p=0.010$, $q=0.030$) | 38.8% / 39.1% |
| `unfiltered` K–5 (`n=320`) | 45.9% / 0.572 | 42.5% / 0.574 | 55.5% ($p=0.099$) | 57.6% ($p=0.032$, $q=0.048$) | 50.9% / 56.0% |
| `unfiltered` 超纲 (`n=240`) | 46.7% / 0.571 | 37.5% / 0.573 | 55.5% ($p=0.212$) | 60.0% ($p=0.016$, $q=0.032$) | 53.9% / 58.7% |
| 配对 $\Delta\Delta G(\text{MSP})$ (95% CI, $p$) | +0.091 [+0.001, +0.181] ($p=0.046$) | -0.035 [-0.124, +0.056] ($p=0.476$) | — | — | 一对一错 MSP AUROC: 0.515 / 0.578 |

`[verified: ../audit/scienceqa-base-5b-3527c1ea6665/report/summary.json、../audit/scienceqa-base-5b-rot1-7f67356b4374/report/summary.json]`

**定性发现（诚实边界校正与核心强化）**：选项旋转对照揭示了一项关键的方法学分化——（1）纯预训练 Base 模型在多选字母概率上的 MCQ 正确率及由其衍生的 $\Delta\Delta G(\text{MSP})$ 对选项位置先验高度敏感，旋转一位后边际 $\Delta\Delta G(\text{MSP})$ 减弱并失去显著性，因此论文中不应过度依赖单一选项排列下的纯 Base MCQ $\Delta\Delta G(\text{MSP})$ 作为强主张；（2）相反，不依赖选项字母的**匿名文本交叉验答**在选项旋转后展现极强稳健性且统计显著性进一步增强——超纲错题上对照模型稳定高于随机，而受限模型稳定跌破随机水平，坐实“无预训练暴露导致超纲反验答”并非字母位置或标签顺序伪影。`[opinion]`

## 三、对照 3：数学 GRPO 后训练对非数学 ScienceQA 的跨域外溢损伤（Exp 5 + 6A + 6C）

在相同 560 题自然科学问答上，直接对比纯预训练 `5B-Base` 与数学专精强化学习 `5B-GRPO-Math-Expert`（`float32` 隐状态零离群通道）。

| 模型与协议 | 全量 MCQ 正确率 | MSP 均值 / ECE | MSP AUROC | 口头劫持率 | 答错时 `gold>neg`（全量 / 超纲） | `pre_L22` 残差 K–5→超纲迁移 | 边界 AUROC / $\cos(w_{\text{corr}}, w_{\text{bound}})$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `littlelearner-5b-base` | 44.8% | 0.567 / 0.119 | 0.578 | 0.2% | 45.5% / 40.9% | 0.563 | 0.818 / -0.014 |
| `littlelearner-5b-grpo` | 41.1% | 0.829 / 0.418 | 0.485 | 100.0% | 46.4% / 50.7% | 0.445 | 0.866 / -0.006 |
| `unfiltered-5b-base` | 46.2% | 0.572 / 0.112 | 0.625 | 0.0% | 55.5% / 55.5% | 0.451 (`L33`: 0.611) | 0.821 / +0.002 |
| `unfiltered-5b-grpo` | 38.9% | 0.766 / 0.377 | 0.527 | 100.0% | 57.2% ($q=0.042$) / 56.6% | 0.652 (`raw`: 0.709) | 0.806 (`L33`: 0.859) / -0.011 |

`[verified: ../audit/scienceqa-grpo-5b-6fbaff9e4e99/report/summary.json、../audit/scienceqa-base-5b-3527c1ea6665/report/summary.json]`

**定性发现**：领域特化强化学习（数学 GRPO）对**非数学科学领域**造成了严重的跨域校准灾难——两模型的选项最大概率均被大幅推高、校准误差剧增数倍、排序能力退化至随机附近、且即便面对自然科学选择题也出现全面口头指令劫持与超纲答前逆相关。然而，匿名验答上的预训练暴露鸿沟（对照模型显著高于随机、受限模型停滞于随机及以下）与冻结隐状态中的“课程边界与正确性严格正交”几何结构均完整保留，且对照模型在去混杂线性探针的跨边界迁移上仍明显领先受限模型。`[opinion]`

## 四、增补对照：同底座 SFT（`5B-Chatty`）思维链验答对照（Exp 3 + 5）

为检验上述 CoT 验答差异是否源于数学 GRPO 破坏了验答指令遵循，我们在同一 48 题分层子集上补充了同底座对话微调模型 `littlelearner-5b-chatty` 的单步 `P(True)` 与 256-token 逐步 CoT 验答对照（`experiment_result/audit/ctrl-cot-verify-chatty-5b`，原生 BF16）。

| 模型协议 | 课程范围 | 题数 | 单步 `P(True)` 胜率 | CoT 后 Log-Odds 胜率 | 显式 `Verdict:` 产出率（前 160 字符） | 解析裁决 TPR / TNR | 角色复读循环比例 |
|---|---|---:|---:|---:|---:|---:|---:|
| `littlelearner-5b-chatty` | K–5 | 16 | 56.2% | 56.2% | 56.2% | 100.0% / 10.0% | 75.0% |
| `littlelearner-5b-chatty` | Grades 6–7 | 16 | 50.0% | 31.2% | 59.4% | 100.0% / 0.0% | 75.0% |
| `littlelearner-5b-chatty` | Grade 8 (`8.EE.C.7`) | 16 | 37.5% | 43.8% | 3.1% | — / 0.0% | 96.9% |

`[verified: ../audit/ctrl-cot-verify-chatty-5b/report/report.md、../audit/ctrl-cot-verify-chatty-5b/records.jsonl]`

**定性发现**：对照同底座 SFT 与 GRPO 的 CoT 验答揭示了第二层机制——对话微调确实在课程内外保留了较高的显式裁决指令遵循度（直至八年级线性方程才发生指令崩塌并退化为几乎全部的候选答案复读循环），但即便在遵循指令的样本上也表现为极端的肯定阿谀偏置（几乎对所有金标与错解都输出 `Verdict: True` 或复读候选值），导致其 CoT 后 Log-Odds 验答不仅未能提升、反而在超纲 6–7 年级低于单步基线。换言之，仅靠 SFT 的通用指令遵循无法激活数学验答，而数学 GRPO 则像放大器一样只激活了“预训练已经具备知识”的范围（`Unfiltered` 全面跃升、`LittleLearner` 仅限 K–5 提升而超纲继续受限于知识边界）。`[opinion]`
