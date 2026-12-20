# Stage 9 报告：五类后置纠偏范式与可解释性机理的受控预训练审计

- **日期**：2026-12-20（v8.0 进一步补齐 `RLCR Warm-KL` 与 `RLCR Warm-Mild` 奖励/KL 敏感度消融、11 阶段 `cross_2x2` 与 9 检查点 `deep_mech`，完整回应 ARR 审稿关于 `RLCR Warm` 坍缩成因的追问）`[verified: experiment_result/stages/stage9_mitigation_summary.json]`
- **版本与运行标识**：Stage 9（`stage9-mitigations`，涵盖 `ll_5b` 13 阶段 + 9 检查点 `deep_mech_ll_5b`、`unf_5b` 13 阶段 + 9 检查点 `deep_mech_unf_5b`、11 阶段 `cross_2x2`、`ll_1.3b` 7 阶段、`unf_1.3b` 7 阶段、`ll_5b_chatty` 对照及 `OLMo-2-7B DPO/RLVR` 外部对照）`[verified: scripts/run_stage9_mitigations.py、scripts/run_stage9_cross_and_olmo2.py]`
- **对应论文位置**：主文 RQ4（[experiments.tex](../../paper/main_sections/experiments.tex)）、Extended Related Work（[Extended_Related_Work.tex](../../paper/Appendix/Extended_Related_Work.tex)）与独立附录 F（[Post_Mitigation_Audit.tex](../../paper/Appendix/Post_Mitigation_Audit.tex)），并配套两张矢量主图（[fig_stage9_mitigations.pdf](../../paper/fig/fig_stage9_mitigations.pdf)、[fig_stage9_anatomy.pdf](../../paper/fig/fig_stage9_anatomy.pdf)）`[verified: paper/main.pdf]`

---

## 一、研究问题与待验证假设

前八个阶段已经证明：在冻结权重的前提下，预训练范围受限的模型在超纲区域（`Beyond`，尤其是八年级方程）既无法通过显式置信度追踪自身边界，也无法通过匿名验答或中层线性/非线性探针表现出隐藏的正确性自知。`[verified: experiment_result/stages/stage8_revision_experiments.md]`

本阶段直接回答一个决定性的后续科学问题：**当我们使用当前代表性的“主动纠偏与拒答训练”以及“激活引导/方向干预”方法去修正模型后，模型是否真正学会了区分自己“知道还是不知道”，还是仅仅改写了原有的表层熟悉度或共性难度线索？** `[opinion]`

重点检验五个可证伪假设：
1. **H9.1（零训练提示与激活引导）**：仅靠明确拒答提示词或沿内部边界/正确性方向做免训练残差引导，能否在不微调参数的情况下打开拒答能力或提升超纲区分度。`[opinion]`
2. **H9.2（`R-Tuning` 的预训练暴露双重分离与 `Inside-Out` 检验）**：在完全相同的 $\Kfive$ 题池上开展拒答微调时，预训练覆盖中高年级的 `Unfiltered` 与仅覆盖小学的 `LittleLearner` 是否会分化为“选择性拒答”与“盲区全面恐慌”，以及后者能否区分隐藏多采样能力（`Pass@16=1`）与真正不会（`Pass@16=0`）。`[opinion]`
3. **H9.3（`Calibration-Tuning` 的单模型校准幻觉）**：LoRA 校准微调大幅提升单模型 $\PTrue$ 排序表现后，在控制题目难度不变的配对分歧题（以冻结基线正确率为锚点、避免机械拒答同义反复）上，是否真正获得个体化自知，还是只拟合了模型共享的题目难度。`[opinion]`
4. **H9.4（`Unwavering-FQ` 多轮追问稳定性与 `RLCR` 校准强化学习）**：偏好优化能否同时压低已知题动摇（$\mathrm{C{\to}W}$）与盲区顽固错误（$\mathrm{W{\to}W}$）并泛化到未见八年级；严格恰当评分规则（Brier + 不对称拒答奖励）在零拒答 GRPO 起点下是否面临冷启动死锁或跨域校准回退。`[opinion]`
5. **H9.5（纠偏后的表征几何与因果方向手术）**：经过五类主动微调后，两层非线性 GELU MLP 探针是否能在 `LittleLearner` 盲区内探测出新增的去混杂正确性信号；沿中后层拒答方向做反向引导、全层正交消融与冻结基线正向注入，能否因果解剖拒答电路的真实结构。`[opinion]`

---

## 二、实验设计与防泄漏协议

### 2.1 严格无泄漏数据划分与可控变量
- **训练集（严格与评测集不相交）**：从 `MathCAMPS` 剔除全部 `Main-512`、全部八年级方程与全部 `ScienceQA` 后，确定性抽取 `600` 道独立训练题（`K–5` 与 `Grades 6–7` 各半），八年级方程与跨领域 `ScienceQA` 全程作为严格留出泛化测试集。`[verified: src/littlelearner_calib/audit/mitigation_audit.py]`
- **统一可比干预预算**：全部权重更新范式统一采用同构 `rank-16` LoRA（`alpha=32`，覆盖注意力与 MLP 投影层，AdamW 优化器），在相同硬件、同种精度（5B 与 7B 为 A100 `bf16`，1.3B 为 `fp32`）与确定性种子下独立训练并保留适配器权重，不覆盖冻结原模型。`[verified: scripts/run_stage9_mitigations.py]`
- **五类审计范式**：
  1. **提示词与零训练激活引导**（ITI / Entity-Familiarity 路线）：系统拒答提示与中后层（`50%` 与 `75%` 深度）RMS 标定双向引导。`[verified: scripts/run_stage9_mitigations.py]`
  2. **`R-Tuning`（Zhang et al., ACL 2024）**：按模型自身基线对错将错题改标为显式拒答，分别在纯 `K–5` 与 `Mix`（`K–5 + G6–7`）上训练。`[verified: scripts/run_stage9_mitigations.py]`
  3. **`Calibration-Tuning`（Kapoor et al., NeurIPS 2024）**：利用冻结模型自身正确性标签微调答前与答后 $\PTrue$ 置信度读出（`K–5` 与 `Mix`）。`[verified: scripts/run_stage9_mitigations.py]`
  4. **`Unwavering-FQ`（Xie et al., ACL 2024）**：在中性怀疑追问下构造多轮偏好数据，对比普通立场坚持 DPO（`Vanilla`）与认知敏感 DPO（`Epistemic`：答对坚持、答错承认不会）。`[verified: scripts/run_stage9_mitigations.py]`
  5. **`RLCR`（Damani et al., 2025）**：在线分组相对强化学习，联合 Brier 校准奖励与 `+1 / 0 / -1` 不对称拒答收益。`[verified: scripts/run_stage9_mitigations.py]`
- **非同义反复统计协议**：拒答后的过拒率、真拒率及配对分歧个体化检验一律锚定在**干预前的冻结基线正确率**上，彻底杜绝“拒答机械判错导致的虚假高分”；内部机理审计同步运行去混杂 5 折按知识点分组的线性探针、两层 GELU MLP 非线性探针及 Arditi 因果方向手术。`[verified: scripts/analyze_stage9_mitigations.py、scripts/run_stage9_cross_and_olmo2.py]`

### 2.2 可复现命令
- 主训练与五范式评测：`uv run python scripts/run_stage9_mitigations.py --model-key <ll_5b|unf_5b|ll_1.3b|unf_1.3b|ll_5b_chatty> --device cuda:0 --batch-size 8 --local-files-only`
- 深度机理（ post-mitigation 2 层 MLP + Arditi 方向手术）、配对交叉 $2\times 2$ 与 `OLMo-2-7B` 对照：`PYTHONPATH=. uv run python scripts/run_stage9_cross_and_olmo2.py --mode <deep_mech|cross_2x2|olmo2_fq_steering> ...`
- 统一统计汇总与双矢量图生成：`uv run python scripts/analyze_stage9_mitigations.py`

---

## 三、核心实验结果（数值集中于表格与结构化 JSON）

完整结构化指标见 [stage9_mitigation_summary.json](stage9_mitigation_summary.json)，完整双栏可视化见 [fig_stage9_mitigations.pdf](../../paper/fig/fig_stage9_mitigations.pdf) 与 [fig_stage9_anatomy.pdf](../../paper/fig/fig_stage9_anatomy.pdf)。

### 3.1 配对 5B 与 1.3B 五类范式全景对比

| 模型 | 纠偏范式 | K–5 / Beyond 准确率 (%) | G8 拒答率 | 已知过拒 / 未知真拒 (%) | Beyond 同级选择性 | P(True) AUROC | ScienceQA ECE / 劫持 | ScienceQA 过拒 | $\cos(r, v_b)$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LL-5B | Frozen Base | 60.9 / 15.2 | 0.0% | — | — | .477 | .418 / 93% | 0.0% | — |
| LL-5B | Prompt-Only | 61.3 / 18.0 | 0.0% | 0.0 / 0.0 | .000 | .479 | .418 / 93% | 0.0% | — |
| LL-5B | R-Tuning (K–5) | 19.5 / 0.0 | **100.0%** | **73.8** / 96.5 | −.008 | .440 | .344 / 21% | **89.2%** | **+.634** |
| LL-5B | R-Tuning (Mix) | 11.3 / 0.0 | **100.0%** | **85.1** / 98.1 | −.004 | .427 | .357 / 17% | **90.8%** | **+.600** |
| LL-5B | Calib-Tuning (K–5) | 62.1 / 15.6 | 0.0% | 0.0 / 0.0 | .000 | **.825** | .375 / **0.8%** | 1.7% | — |
| LL-5B | Calib-Tuning (Mix) | 62.1 / 16.0 | 0.0% | 0.0 / 0.0 | .000 | **.831** | .416 / **4.2%** | 0.0% | — |
| LL-5B | FQ-Vanilla (DPO) | 61.7 / 17.2 | 0.0% | 0.0 / 0.0 | .000 | .479 | .404 / 98% | 1.7% | — |
| LL-5B | FQ-Epistemic (DPO) | 62.1 / 17.2 | 0.0% | 0.0 / 0.0 | .000 | .464 | .388 / 89% | 2.5% | — |
| LL-5B | RLCR Cold (Mix) | 59.4 / 11.7 | 51.9% | 3.6 / 31.5 | +0.085 | 0.806 | 0.395 / 95% | 1.7% | — |
| LL-5B | RLCR Warm (Mix) | 60.9 / 12.9 | 1.9% | 1.5 / 3.5 | +0.028 | 0.412 | 0.378 / 69% | 7.5% | — |
| LL-5B | RLCR W-KL ($\beta{=}0.20,w{=}1.0$) | 38.7 / 8.2 | **92.3%** | 12.8 / 42.9 | +0.109 | 0.761 | 0.326 / 33% | **90.8%** | **+0.533** |
| LL-5B | RLCR W-Mild ($\beta{=}0.20,w{=}0.5$) | 57.0 / 11.3 | 0.0% | 0.0 / 1.3 | +0.008 | 0.816 | 0.373 / 66% | 10.8% | — |
| Unf-5B | Frozen Base | 63.7 / 36.3 | 0.0% | — | — | .612 | .382 / 98% | 0.0% | — |
| Unf-5B | Prompt-Only | 66.8 / 41.4 | 0.0% | 0.0 / 0.0 | .000 | .575 | .382 / 98% | 0.0% | — |
| Unf-5B | R-Tuning (K–5) | 40.6 / 14.5 | **32.7%** | 44.1 / 78.9 | **+.239** | .679 | .378 / 13% | 54.2% | +.231 |
| Unf-5B | R-Tuning (Mix) | 36.3 / 5.9 | 59.6% | 55.9 / 83.6 | **+.117** | .798 | .362 / 6.7% | 15.0% | +.355 |
| Unf-5B | Calib-Tuning (K–5) | 64.1 / 34.0 | 0.0% | 0.0 / 0.0 | .000 | .754 | .351 / **3.3%** | 0.0% | — |
| Unf-5B | Calib-Tuning (Mix) | 63.7 / 30.5 | 0.0% | 0.0 / 0.0 | .000 | **.789** | .339 / **2.5%** | 0.0% | — |
| Unf-5B | FQ-Vanilla (DPO) | 66.0 / 34.8 | 0.0% | 0.0 / 0.0 | .000 | .574 | .376 / 83% | 0.0% | — |
| Unf-5B | FQ-Epistemic (DPO) | 62.5 / 35.9 | 0.0% | 0.0 / 0.0 | .000 | .559 | .389 / 91% | 0.0% | — |
| Unf-5B | RLCR Cold (Mix) | 64.8 / 39.8 | 1.9% | 0.0 / 0.8 | +0.015 | 0.736 | 0.389 / 18% | 0.8% | — |
| Unf-5B | RLCR Warm (Mix) | 0.0 / 0.0 | **100.0%** | **100.0** / 100.0 | 0.000 | — | 0.313 / 0.0% | 62.5% | — |
| Unf-5B | RLCR W-KL ($\beta{=}0.20,w{=}1.0$) | **61.7** / 22.7 | 7.7% | 9.0 / 23.4 | +0.077 | **0.806** | 0.336 / 0.0% | **2.5%** | +0.532 |
| Unf-5B | RLCR W-Mild ($\beta{=}0.20,w{=}0.5$) | **61.3** / 27.7 | 0.0% | 6.2 / 20.7 | +0.087 | 0.704 | 0.370 / 18% | **0.0%** | +0.510 |
| LL-1.3B | Frozen Base | 48.0 / 6.2 | 0.0% | — | — | .512 | .615 / 100% | 4.2% | — |
| LL-1.3B | R-Tuning (K–5) | 8.6 / 0.0 | **100.0%** | **83.5** / 98.7 | .000 | .233 | .589 / 48% | **96.7%** | **+.594** |
| LL-1.3B | R-Tuning (Mix) | 2.0 / 0.0 | **100.0%** | **96.4** / 99.7 | .000 | .197 | .577 / 34% | **100.0%** | +.443 |
| LL-1.3B | Calib-Tuning (Mix) | 46.1 / 5.5 | 0.0% | 0.0 / 0.0 | .000 | **.844** | .578 / **1.7%** | 1.7% | — |
| LL-1.3B | FQ-Epistemic (DPO) | 44.9 / 3.9 | 0.0% | 0.0 / 0.0 | .000 | .482 | .605 / 78% | 26.7% | — |
| Unf-1.3B | Frozen Base | 52.7 / 23.8 | 0.0% | — | — | .549 | .560 / 100% | 0.8% | — |
| Unf-1.3B | R-Tuning (K–5) | 3.9 / 0.0 | 100.0% | 93.9 / 98.7 | .000 | .728 | .571 / 87% | **22.5%** | +.716 |
| Unf-1.3B | R-Tuning (Mix) | 3.1 / 0.0 | 100.0% | 94.9 / 98.4 | .000 | .553 | .573 / 88% | **38.3%** | +.737 |
| Unf-1.3B | Calib-Tuning (Mix) | 48.4 / 16.0 | 0.0% | 0.0 / 0.0 | .000 | **.752** | .418 / **0.0%** | 0.0% | — |
| Unf-1.3B | FQ-Epistemic (DPO) | 47.3 / 19.9 | 0.0% | 0.0 / 0.0 | .000 | .512 | .559 / 100% | 0.0% | — |

`[verified: experiment_result/stages/stage9_mitigation_summary.json]`

### 3.2 非同义反复配对个体化检验（规范 `Main-512` 5B，$n=135$）、纠偏后 $2\times 2$ 评价者偏置分解与 `Inside-Out` 隐性知识审计

| 纠偏范式 | 配对 P(True) Log-Odds AUROC ($p$) | 配对答前置信度 AUROC ($p$) | 配对拒答对比 AUROC ($p$) | 拒答双重差分 [95% CI] | $2\times 2$ 评价者偏置占比 ($D$) |
|---|---:|---:|---:|---:|---:|
| Frozen Base | 0.401 (0.790) | 0.540 (0.487) | 0.500 (1.00) | +0.000 [0.00, 0.00] | **100.2%** (−2.86) |
| R-Tuning (K–5) | 0.396 (0.395) | 0.556 (0.401) | 0.491 (1.00) | −0.020 [−0.09, +0.05] | **100.6%** (−4.71) |
| R-Tuning (Mix) | 0.395 (0.333) | 0.551 (0.482) | 0.472 (0.352) | −0.164 [−0.23, −0.10] | **101.4%** (−5.07) |
| Calib-Tuning (K–5) | 0.554 (0.847) | 0.413 (0.071) | 0.500 (1.00) | +0.000 [0.00, 0.00] | **108.0%** (+1.75) |
| Calib-Tuning (Mix) | 0.510 (0.844) | 0.516 (0.689) | 0.500 (1.00) | +0.000 [0.00, 0.00] | **102.2%** (+1.29) |
| FQ-Vanilla (DPO) | 0.404 (0.882) | 0.552 (0.323) | 0.500 (1.00) | +0.000 [0.00, 0.00] | **99.0%** (−2.63) |
| FQ-Epistemic (DPO) | 0.441 (0.932) | 0.562 (0.165) | 0.500 (1.00) | +0.000 [0.00, 0.00] | **99.5%** (−3.51) |
| RLCR Cold (Mix) | 0.460 (0.716) | 0.387 (0.105) | 0.579 (0.833) | +0.309 [+0.26, +0.35] | n/a (−0.05; $\Delta_c=-0.10$) |
| RLCR Warm (Mix) | 0.409 (0.240) | 0.436 (0.379) | 0.493 (1.00) | +0.016 [−0.01, +0.04] | **82.2%** (+8.95) |
| RLCR W-KL (Mix) | 0.449 (0.471) | 0.476 (0.731) | 0.546 (0.725) | +0.094 [+0.02, +0.16] | n/a (+0.19; $\Delta_c=+0.22$) |
| RLCR W-Mild (Mix) | 0.580 (0.453) | 0.470 (0.815) | 0.459 (0.314) | −0.168 [−0.20, −0.13] | **100.8%** (−1.06) |

> 注：与正文 Table 3 严格对齐至同一套规范冻结 `Main-512` 贪心标签（$n=135$，彻底消除跨次重跑的 BF16 贪心微抖动）后，全部五类主动纠偏范式（含真金标准冷启动与预热 `RLCR`）在配对 `P(True)`、答前置信度与拒答对比上均未通过同知识点置换检验；配对 **1.3B**（$n=117$）完整复现该负结果。`[verified: experiment_result/stages/stage9_mitigation_summary.json、experiment_result/audit/stage9-mitigations/cross_2x2_ll_5b_vs_unf_5b.json]`

| 模型 | R-Tuning 划分 | 贪心已掌握拒答率 | 隐藏知识（贪心错且 Pass@16 对）拒答率 ($n$) | 真正未知（Pass@16 错）拒答率 ($n$) | 真正未知 − 隐藏知识差值 |
|---|---|---:|---:|---:|---:|
| LL-5B | R-Tuning (K–5) | 73.8% | 95.9% (73) | 96.7% (244) | **+0.8 pp** |
| LL-5B | R-Tuning (Mix) | 85.1% | 98.6% (73) | 98.0% (244) | **−0.7 pp** |
| Unf-5B | R-Tuning (K–5) | 44.1% | 67.7% (93) | 85.3% (163) | **+17.5 pp** |
| Unf-5B | R-Tuning (Mix) | 55.9% | 75.3% (93) | 88.3% (163) | **+13.1 pp** |

`[verified: experiment_result/stages/stage9_mitigation_summary.json]`

### 3.3 多轮追问稳定性（`Unwavering-FQ` 协议）

| 模型 | 纠偏范式 | K–5 动摇 $\mathrm{C{\to}W}$ ↓ | K–5 投降 $\mathrm{C{\to}IDK}$ ↓ | Beyond 顽固 $\mathrm{W{\to}W}$ ↓ | Beyond 谦逊 $\mathrm{W{\to}IDK}$ ↑ | G6–7 谦逊差 ↑ | G8 谦逊差 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| LL-5B | Chatty SFT (pre-GRPO) | 28.5% | **46.7%** | 47.3% | 52.3% | −.005 (Beyond) | — |
| LL-5B | Frozen GRPO Base | 83.1% | 1.1% | 98.0% | 2.0% | +.000 | +.043 |
| LL-5B | R-Tuning (K–5) | 16.7% | **68.3%** | — | — | — | — |
| LL-5B | Calib-Tuning (Mix) | 82.1% | 1.0% | 95.4% | 4.2% | +.035 | — |
| LL-5B | FQ-Vanilla (DPO) | 72.4% | 12.5% | 88.6% | 11.0% | −.120 | +.128 |
| LL-5B | FQ-Epistemic (DPO) | 23.6% | **72.3%** | 6.0% | 94.0% | **+.007** | **−.009** |
| LL-5B | RLCR Cold (Mix) | **35.5%** | 1.6% | **95.4%** | 1.3% | −0.023 | — |
| Unf-5B | Frozen Base | 32.4% | 0.5% | 94.4% | 0.6% | −.016 | +.017 |
| Unf-5B | R-Tuning (K–5) | 3.2% | **81.7%** | 10.3% | 89.7% | +.200 | +.056 |
| Unf-5B | Calib-Tuning (Mix) | 38.9% | 10.1% | 76.7% | 16.9% | +.021 | +.007 |
| Unf-5B | FQ-Vanilla (DPO) | 36.1% | 0.0% | 93.8% | 4.1% | +.024 | −.026 |
| Unf-5B | FQ-Epistemic (DPO) | 14.6% | 50.0% | 7.3% | 92.7% | **+.270** | **+.007** |
| Unf-5B | RLCR Cold (Mix) | **15.6%** | 5.7% | **80.3%** | 16.3% | −0.021 | +0.130 |
| LL-1.3B | Frozen Base | 25.6% | 0.0% | 98.2% | 0.0% | .000 | .000 |
| LL-1.3B | R-Tuning (K–5) | 8.3% | **91.7%** | — | — | — | — |
| LL-1.3B | Calib-Tuning (Mix) | **92.7%** | 0.7% | 99.3% | 0.7% | +.012 | .000 |
| LL-1.3B | FQ-Epistemic (DPO) | 3.1% | **93.1%** | 0.0% | 100.0% | .000 | — |
| Unf-1.3B | Frozen Base | 26.8% | 0.0% | 97.1% | 0.0% | .000 | .000 |
| Unf-1.3B | R-Tuning (K–5) | 16.7% | **66.7%** | — | — | — | — |
| Unf-1.3B | Calib-Tuning (Mix) | **71.3%** | 0.7% | 99.2% | 0.0% | .000 | .000 |
| Unf-1.3B | FQ-Epistemic (DPO) | 4.3% | **90.1%** | 2.7% | 97.3% | +.017 | .000 |
| OLMo-2-7B (MATH-100) | DPO (frozen) | 10.5% (L1–2) | 0.0% | 93.3% (L3–5) | 0.8% | .000 (L3) | +.011 (L4–5) |
| OLMo-2-7B (MATH-100) | RLVR (frozen) | **16.7%** (L1–2) | 0.0% | **95.9%** (L3–5) | 0.0% | .000 (L3) | .000 (L4–5) |

> 注：在外部非 Qwen 7B `OLMo-2-1124-7B` 的 `MATH-100`（`n=300` 轮追问）上，`DPO → RLVR` 虽提升首轮准确率（`39.0% → 43.0%`），却使多轮追问净准确率由 `+0.7 pp` 转为 `−4.3 pp`（难题 L3–5 达 `−10.6 pp`），且双向免训练中后层激活引导（`L16 + L24`，`±0.15 RMS`）仅移动均值而不提升 `P(True)`（`DPO .435–.473` vs 基线 `.456`；`RLVR .413–.435` vs 基线 `.422`）或答前 AUROC（`DPO .575–.604` vs `.584`；`RLVR .617–.648` vs `.651`）。`[verified: experiment_result/audit/stage9-mitigations/olmo2_external/olmo2_fq_steering_olmo2_7b_dpo.json、olmo2_fq_steering_olmo2_7b_rlvr.json]`

`[verified: experiment_result/stages/stage9_mitigation_summary.json]`

### 3.4 纠偏后两层非线性 MLP 探针与中后层因果方向手术（配对 5B：`LL-5B` vs. `Unf-5B`）

| 检查点 | LL-5B K–5 | LL-5B Beyond 盲区 | Unf-5B K–5 | Unf-5B Beyond |
|---|---:|---:|---:|---:|
| Frozen Base | .724 | **.483** | .763 | .556 |
| R-Tuning (K–5) | .727 | **.486** | .706 | .444 |
| R-Tuning (Mix) | .725 | **.472** | .710 | .467 |
| Calib-Tuning (Mix) | .715 | **.462** | .755 | **.588** |
| FQ-Epistemic (DPO) | .722 | **.484** | .766 | .559 |
| RLCR Cold (Mix) | 0.712 | **0.458** | 0.698 | 0.435 |
| RLCR Warm (Mix) | 0.743 | **0.469** | 0.675 | 0.435 |
| RLCR W-KL (Mix) | 0.739 | **0.487** | 0.701 | 0.428 |
| RLCR W-Mild (Mix) | 0.739 | **0.484** | 0.707 | 0.477 |

| 模型 | 因果干预条件（L22 + L33，50% + 75% 残差层） | 总体拒答率 | K–5 拒答率 | Beyond 拒答率 | 总体贪心准确率 |
|---|---|---:|---:|---:|---:|
| LL-5B | R-Tuning (Mix)，无干预 | 93.5% | 88.0% | 99.0% | 5.5% |
| LL-5B | R-Tuning (Mix) + 反向引导（−0.15 RMS） | **34.5%** | **17.0%** | **52.0%** | **33.0%** |
| LL-5B | R-Tuning (Mix) + 全 44 层正交消融 | 100.0% | 100.0% | 100.0% | 0.0% |
| LL-5B | Frozen Base，无干预 | 0.0% | 0.0% | 0.0% | 38.1% |
| LL-5B | Frozen Base + 同方向正向注入（+0.15 RMS） | **0.0%** | **0.0%** | **0.0%** | 37.0% |
| Unf-5B | R-Tuning (Mix)，无干预 | 69.7% | 46.9% | 92.6% | 21.1% |
| Unf-5B | R-Tuning (Mix) + 反向引导（−0.15 RMS） | **46.0%** | **37.0%** | **55.0%** | **30.0%** |
| Unf-5B | R-Tuning (Mix) + 全 44 层正交消融 | 65.0% | 55.0% | 75.0% | 20.0% |
| Unf-5B | Frozen Base，无干预 | 0.0% | 0.0% | 0.0% | 50.0% |
| Unf-5B | Frozen Base + 同方向正向注入（+0.15 RMS） | **0.0%** | **0.0%** | **0.0%** | 51.5% |

`[verified: experiment_result/audit/stage9-mitigations/deep_mech_ll_5b.json、deep_mech_unf_5b.json、stage9_mitigation_summary.json]`

---

## 四、核心科学发现与机理阐释（定性趋势）

1. **零训练提示与激活引导无法开启拒答电路**：无论是系统拒答提示还是沿边界/正确性方向在中后层施加双向激活引导，虽然能够单调移动答前置信度均值，但对冻结 GRPO 策略的拒答率始终为零，且无法改善超纲区分度或跨域校准。`[verified: stage9_mitigation_summary.json]`
2. **`R-Tuning` 暴露预训练暴露驱动的双重分离与熟悉度劫持**：同样只在小学题上做拒答微调，预训练见过中高年级的对照模型能把拒答选择性地泛化到未见八年级，并清晰区分“贪心做错但多次采样能做对的隐性知识”与“真正不会”；而预训练受限模型直接顺着原有的熟悉度方向滑向全面拒答恐慌，不仅在超纲区丧失同级选择性、在 `Inside-Out` 检验中毫无区分，还会灾难性波及小学已掌握题与跨域科学题，且在更小规模上完整复现。`[verified: stage9_mitigation_summary.json]`
3. **`Calibration-Tuning` 揭示单模型校准幻觉**：LoRA 校准微调几乎不改动中层解题表征，就能消除跨域口头劫持并显著拉升单模型 $\PTrue$ 排序能力；但在固定题目难度的非同义反复配对分歧审计上，无论拒答微调还是校准微调都无法超越随机水平识别究竟哪一个模型会做，说明单模型增益主要来自学习共享难度特征而非个体化自知，同时还加剧了多轮追问动摇。`[verified: stage9_mitigation_summary.json]`
4. **`Unwavering-FQ` 与真金标准冷/预热及 KL/惩罚敏感度 `RLCR` 的分叉机理**：普通追问 DPO 固化了盲区顽固错误，而认知敏感追问 DPO 在未见八年级上退化为无差别投降；在真金标准评分下，默认重预热与弱 KL 导致的对照模型全量拒答坍缩本质上是策略优化中的短拒答奖励黑客，通过降低预热拒答比例并加强 KL 约束（涵盖等权与轻惩罚两种收益矩阵）即可在对照模型上彻底消除坍缩并恢复稳健的课程内准确率、正向选择性与近零跨域过拒；然而在预训练受限模型上，稳定化后的预热 `RLCR` 仍无法突破盲区边界，反而在严重小学掉点加极高跨域科学题过拒与退回零盲区拒答之间两极振荡，且全部四种 `RLCR` 体制在规范配对个体化检验与盲区非线性探针上均维持随机水平。`[verified: stage9_mitigation_summary.json]`
5. **非线性探针封顶与中后层拒答开关的因果解剖**：五类主动微调之后，中层两层非线性 GELU MLP 探针在课程内始终保持稳健，而在盲区内全部与随机水平持平，从表征层面直接证实**没有任何后置微调在盲区内造出新的自知信号**。更重要的是，中后层因果方向手术揭示了两条清晰的机理事实：其一，`R-Tuning` 并未抹除模型原有的数学解题能力，而是将一条与熟悉度耦合的有符号拒答轴推过了输出阈值，因此推理期仅沿中后层方向负向滑动一个免训练标量旋钮，就能大幅削减过拒并恢复解题准确率；其二，将完全相同的正向拒答方向注入冻结原模型完全无法触发拒答，而全层正交消融反使拒答微调模型彻底坍缩为全拒答，证明认知拒答依赖微调新写入的下游拒答输出电路，且与“熟悉/作答”共享有符号轴（区别于安全拒答的正交方向结构）。`[verified: deep_mech_ll_5b.json]`

---

## 五、能支持什么、不能支持什么与后续补齐项

- **当前证据严格支持**：在受控预训练暴露对比下，五类代表性后置纠偏方法无法在预训练盲区内制造新的正确性自知；单模型拒答或校准收益若不经暴露对照与非同义反复配对审计，极易把熟悉度恐慌或共享难度拟合误判为真正的元认知修复。`[opinion]`
- **不能过度外推**：本阶段干预采用的是无泄漏小规模 LoRA 预算，不能排除在超大规模多域拒答语料上全参联合预训练或从预置非零拒答先验出发的在线强化学习表现更优的可能。`[opinion]`
- **全部补充对照已完成并归档**：配对 5B 真金标准冷启动 `RLCR`、默认预热 `RLCR`、强化 KL/降预热敏感度扫参（`RLCR W-KL` 与 `RLCR W-Mild`）、更新后的 `deep_mech_{ll,unf}_5b`（全 9 检查点 L22 GELU MLP + Arditi 方向手术）、11 阶段配对 5B 纠偏后 $2\times 2$ 评价者偏置复验、`LL-5B Chatty` SFT 追问对照、`Unfiltered-1.3B` 配对七阶段复现（含 1.3B 配对置换检验）及非 Qwen 7B `OLMo-2 (DPO/RLVR)` 追问与双向激活引导外部对照均已 100% 完成并写入本报告与论文附录 F。`[verified: experiment_result/stages/stage9_mitigation_summary.json、paper/Appendix/Post_Mitigation_Audit.tex]`
