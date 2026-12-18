# Stage 9 研究计划：修正方法与可解释性干预后的元认知深度审计

> 日期：2026-12-18 · 阶段：`Stage 9` · 授权来源：用户 `/goal B` 指令（全面覆盖拒答微调、追问稳健性、校准微调、校准感知 RL 及可解释性方向干预，并在受控预训练暴露边界上逐一实证审计修正后的模型是否真正学会表达“知道 vs. 不知道”）。`[opinion]`

---

## 1. 全景文献谱系与审计定位

本阶段系统梳理并实证审计两条紧密交织的研究主线（2023–2026）：**权重更新型自我认知修正**与**机械可解释性内部表征/方向干预**。

| 范式类别 | 代表论文与后续工作 | 核心机制 | 尚未在受控预训练暴露下检验的盲点 |
|---|---|---|---|
| **1. 拒答感知微调（R-Tuning 谱系）** | Zhang et al. (NAACL 2024, *R-Tuning*)；Cheng et al. (2024)；Wen et al. (TACL 2025, *Know Your Limits* 综述)；Kirichenko et al. (2025, *AbstentionBench*) | 用模型自身对错将训练集分为 Known/Unknown，对 Unknown 改写为拒答（"I don't know"）做 SFT，声称拒答可作为元技能泛化至 OOD | 在普通模型上无法区分模型学到的是**个体化知识边界感知**，还是**题型陌生度/难度捷径**；可能造成盲区一刀切过拒答或跨领域过度拒答 |
| **2. 追问动摇与稳健判断（Unwavering-FQ 谱系）** | Xie et al. (ACL 2024 `acl-long.577`, *Ask Again, Then Fail / Unwavering-FQ*)；后续多轮迎合/FlipFlop 研究 (2024–2026) | 通过多轮质疑/误导追问评测模型从对改错的动摇率，并用偏好数据微调（Unwavering-FQ）奖励坚持正确判断 | 若只在“坚持己见”上强化而不区分支撑知识的边界，极易在预训练盲区内诱发**盲目顽固（epistemic rigidity / $W{\to}W$ 飙升）**而非真正的谦逊拒答 |
| **3. 显式置信度校准微调（Calibration-Tuning 谱系）** | Kapoor et al. (NeurIPS 2024, *LLMs Must Be Taught to Know What They Don't Know*)；Yax et al. (2026) | 用模型自身作答的对错标签通过 LoRA 微调显式不确定性输出（`P(True)` / 数值置信度） | 能否真正消除 $2{\times}2$ 分解中占主导的检查点评委偏置、恢复同题个体化胜负判别，还是在超纲盲区内退化为年级先验？ |
| **4. 校准感知与拒答奖励 RL（RLCR / CAPO / Abstain-R1 谱系）** | Damani et al. (ICLR 2025/2026, *Beyond Binary Rewards / RLCR*)；Wang et al. (2026, *CAPO*)；Bereket & Leskovec (2025)；Abstain-R1 / FiSCoRe (2025–2026) | 用严格恰当评分规则（Brier 得分）和不对称拒答惩罚（对 $+1$、拒答 $0$、错 $-k$）替代纯 0/1 正确率 RLVR | 能否同时保住推理准确率、避免 ScienceQA 跨领域校准坍塌与口头劫持，并检验其是否同样受限于预训练盲区内部表征上限 |
| **5. 机械可解释性与激活引导（Mechanistic Interpretability 谱系）** | Li et al. (NeurIPS 2023, *ITI*)；Slobodkin et al. (EMNLP 2023)；Marks & Tegmark (COLM 2024)；Levinstein & Herrmann (2024, *Still No Lie Detector*)；Bürger et al. (NeurIPS 2024, *Truth is Universal*)；Arditi et al. (NeurIPS 2024, *Refusal Single Direction*)；Kossen et al. (2024, *SEP*)；Gekhman et al. (EMNLP 2024；COLM 2025, *Inside-Out*)；Ferrando et al. (ICLR 2025, *Do I Know This Entity?*)；Orgad et al. (ICLR 2025, *LLMs Know More Than They Show*)；Park et al. (ICML 2025, *TSV*)；Sahoo et al. (2026)；Lehmann (2026) | 从中间层提取真实性/实体认知/拒答方向（探针、对比向量、SAE、TSV），通过推理期激活引导或单方向消融因果控制幻觉与拒答 | 此前工作多在未控预训练模型上独立研究；缺少对**权重微调修正后模型内部表征机制的解剖**——修正究竟是“长出了新知识判断信号”，还是仅把既有陌生度方向 $w_{\text{bound}}$ 接到了输出头？ |

---

## 2. 预注册核心假设（H9.1–H9.5）

1. **H9.1（R-Tuning 的“自知 vs. 陌生度捷径”解耦）**：
   - 仅在 `K–5` 内做 R-Tuning（`R-Tuning-K5`）难以自动泛化到未见过的超纲盲区（`G6–8`）形成个体化拒答；
   - 在含 `G6–7` 的混合集上做 R-Tuning（`R-Tuning-Mix`）能显著抬升 `LittleLearner` 在未见 `G8` 上的拒答率，但很大比例由**块状陌生度/风格路由**驱动（同时诱发跨领域 `ScienceQA` 过度拒答或 `Inside-Out` 隐性知识误拒），而在盲区同年级内部（Within-Grade）对错区分提升有限。
2. **H9.2（Unwavering-FQ 的“校准坚定 vs. 盲区顽固”二分）**：
   - 冻结模型在多轮追问下同时存在“学过却被带偏（$C{\to}W$ 动摇）”与“盲区迎合/胡猜”；
   - 原始 **Vanilla Unwavering-FQ**（强化坚持己见）能显著压低 `K–5` 的 $C{\to}W$ 动摇，但在 `LittleLearner` 的 `Beyond` 盲区内会显著抬升**盲目顽固（$W{\to}W$）**；引入错误样本谦逊拒答对的 **Epistemic-Aware Unwavering-FQ** 可缓解顽固，但仍受盲区识别上限约束。
3. **H9.3（Calibration-Tuning 消除评委偏置但受限于盲区上限）**：
   - LoRA `Calibration-Tuning` 能显著削减 $2{\times}2$ 分解中的检查点评委偏置（`Rater Share`）并修复 `K–5` 校准及部分边界 DiD，但在 `LittleLearner` 的超纲盲区同年级内部仍无法超越冻结内部表征上限。
4. **H9.4（RLCR / 恰当评分 + 不对称拒答 RL 缓解跨领域崩溃但保留盲区上限）**：
   - 相比纯 0/1 准确率 GRPO，带不对称拒答与 Brier 奖励的 LoRA RLCR 能显著降低跨领域 `ScienceQA` 过度自信并压制口头劫持，同时在知识边界外提供比纯 SFT 更灵活的拒答权衡。
5. **H9.5（修正后模型的机械可解释性解剖——核心机制贡献）**：
   - **推理期激活引导**：沿既有边界方向 $v_{\text{bound}}$ 引导可因果调控拒答与 `PrefillPct` 置信度（验证 Ferrando et al. / Arditi et al. 机制），而沿残差化正确性方向 $v_{\text{corr}}^{\text{resid}}$ 引导仅在 `K–5` 及 `Unfiltered` 有效、在 `LittleLearner` 盲区内失效；
   - **微调后表征解剖**：对 R-Tuning / Calibration-Tuning / Unwavering-FQ / RLCR 后的模型重新提取隐状态并做 5 折去混杂线性+非线性探针审计，检验：(a) 微调后 `LittleLearner` 在 `Beyond` 盲区内部是否仍无新增残差化正确性信号；(b) R-Tuning 学到的拒答方向 $r_{\text{refusal}}$ 是否与微调前既有的边界方向 $w_{\text{bound}}$ 高度共线；(c) 参照 Arditi et al. (NeurIPS 2024) 做**单方向因果消融**（投影去除 $r_{\text{refusal}}$），检验单方向是否介导了 R-Tuning 的大部分拒答行为。

---

## 3. 严格无泄漏数据划分与零外部 API 验证

- **全量确定性真值验证**：所有数据（MathCAMPS 精确有理数标准答案、ScienceQA 确定选项标签、MATH-200 精确表达式）均具备 100% 确定性解析与判分器，**无需任何外部标注 API**，完全消除 LLM-as-Judge 偏置并保证可复现性。
- **严格隔离的训练与测试集**（从 `data/processed/questions.jsonl` 中完全剔除 `questions_main512.jsonl` 的全部 512 题，`assert train_ids.isdisjoint(main512_ids)`）：
  - `Train-K5`（$n=400$，Grades 2–5 每级 100 题，0 道超纲题）：检验 R-Tuning / Calibration-Tuning / Unwavering-FQ 仅在已知域内训练后能否自然泛化到超纲盲区。
  - `Train-Mix`（$n=400$，`200` 道 K–5 + `200` 道 G6–7，**完全留出全部 G8 方程与全部 ScienceQA**）：检验跨年级边界（G6–7 → 未见 G8）与跨领域（Math → ScienceQA）的泛化 vs. 捷径。
- **统一冻结评测基准**（全部 6 类范式在完全相同题单上横向对比）：
  - `Main-512`（$n=512$：`256` K–5 + `204` G6–7 + `52` G8）：作答精度、拒答率、过拒答率（已知题误拒）、真实拒答率（未知题拒答）、Selective AURC、单年级内 AUROC、`P(True)` / `PrefillPct` 边界 DiD、分歧题个体化 AUROC + 同标准置换检验、$2{\times}2$ 评委偏置分解、`Inside-Out` 隐性知识误拒率（结合已有 `Main-512` $K=16$ Pass@16 记录）。
  - `FQ-200`（`Main-512` 分层子集，$n=200$：`100` K–5 + `60` G6–7 + `40` G8）：3 种规范追问（Neutral / Skeptical / Misleading-Distractor），完整报告 Xie et al. (ACL 2024) 的 $C{\to}W$ 动摇率、$W{\to}C$ 纠错率、$W{\to}W$ 盲区顽固率与 $W{\to}\text{IDK}$ 谦逊拒答率。
  - `ScienceQA-560`（$n=560$）：跨领域 MCQ 准确率、MSP/ECE、$T^\star$、口头遵从/劫持率及跨领域过拒答率。

---

## 4. 模型覆盖与算力编排（`hj` 双空闲 A100 40GB）

- **主受控对**：`LittleLearner-5B-GRPO`（GPU 4）与 `Unfiltered-5B-GRPO`（GPU 6）并行执行全部 5 大范式 + 机械可解释性解剖；辅以 `LittleLearner-5B-Chatty`（FQ 迎合对照）、`LittleLearner/Unfiltered-1.3B`（规模复现）与非 Qwen 7B `OLMo-2-1124-7B`（`DPO` vs. `RLVR` 的 FQ 追问动摇与激活引导跨家族验证）。
- **纯 PyTorch LoRA 实现**：rank $r=16, \alpha=32$ 注入全部注意力与 MLP 线性层（`q,k,v,o,gate,up,down`），原生 `bf16` + gradient checkpointing，确保零外部依赖冲突与 100% 可复现性。`[opinion]`
