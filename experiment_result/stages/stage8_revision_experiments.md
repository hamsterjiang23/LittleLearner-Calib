# Stage 8：审稿意见回应补充实验、机制性修复与论文修订归档

> 日期：2026-12-17 · 版本：`v2.0` · 状态：全部真实 GPU 运行与离线统计审计完成 `[verified: experiment_result/audit/、experiment_result/stages/]`

## 1. 研究问题与审稿驱动动机

首轮盲审（P-Accept v3.0，ACL 2026 基准对比 10 篇 ACL 2025 官方主会 PDF，见 [p_accept_v1_baseline.md](p_accept_v1_baseline.md)）虽将稿件评为 `Accept`（$P(\text{Accept})=87.7\%$、3/3 双向两两胜出），但指出四项核心短板并触发 `fatal_flaw_severity: major` 与 `champion_strength: weak` 封顶：

1. **GRPO 混杂与 5B `PrefillPct`“规模相变”过度断言**：缺少与 GRPO 配对的纯 Base 数学对照及官方 RL 数据范围核查，且 5B `PrefillPct` 在同底座 `Chatty` SFT 上发生反转。
2. **探针方法歧义与层选择乐观偏差**：未区分 $\wbound$ 的原始特征与 $\wcorr$ 的残差特征、缺少经验置换零分布检验与固定中层/嵌套交叉验证，且存在 pre-gen 与 post-gen 迁移数值表面矛盾。
3. **Exp 3 表中混入原始 $p$ 值、$2\times 2$ 分解未区分分歧题，以及 5B 纯 Base ScienceQA 结论过泛**。
4. **Exp 2 缺少同算力多采样显式基线、正文纯观察而缺少可落地的机制修复方案，且部分主图缺少 95% 置信区间**。

本阶段围绕全部四项意见与四档训练免改/轻量级修复框架（零权重改动 $T^\star$/`DualGate`/一致性蒸馏 → 因果分层权重合并）完成 5 项新增真实 GPU 运行（累计 29 项真实 GPU 运行）与 2 套严格交叉验证离线审计。`[verified: experiment_result/stages/synthesis_index.md]`

## 2. 新增真实 GPU 与离线实验总览

|运行/产物目录|核心任务与控制变量|算力与精度|核心产物|
|---|---|---|---|
|`audit-base-cot-pilot-5b-fe195ec6926b`|5B 纯 Base 2-shot CoT 开放式数学对照（零 GRPO/SFT，`Pilot` $n=160, K=8$）|A100 40GB / `bf16`|[summary.json](../audit/audit-base-cot-pilot-5b-fe195ec6926b/report/summary.json)|
|`math-base-mcq-main512`|全三规模（0.6B/1.3B/5B）纯 Base 四选一 `Main-512` MCQ（`rot0`/`rot1`，6,144 次评测）|A100 40GB / `fp32`+`bf16`|[summary.json](../audit/math-base-mcq-main512/report/summary.json)|
|`ctrl-multisample-ptrue-main512`|同算力 $K/2=8$ 基线对比（`Mean-P(True)@8`、`Maj-LogOdds@8`、`Neg-Ent@8`、`Agreement@8`）|A100 40GB / `fp32`+`bf16`|[summary.json](../audit/ctrl-multisample-ptrue-main512/report/summary.json)|
|`ctrl-layerwise-merge-5b` & `1.3b`|同底座 `LittleLearner` GRPO$\leftrightarrow$Chatty 因果分层权重合并（`late25`/`gradual`/`uniform`）|A100 40GB / `bf16`+`fp32`|[5B](../audit/ctrl-layerwise-merge-5b/report/summary.json) · [1.3B](../audit/ctrl-layerwise-merge-1.3b/report/summary.json)|
|`revision_audits_summary.json`|7 子集 $2\times 2$ 分解、统一 BH-$q$、固定 50% 中层+嵌套 CV+经验置换零分布探针、OOF 跨检查点残差迁移、ScienceQA 单标量 $T^\star$|CPU / `fp64`|[revision_audits_summary.json](revision_audits_summary.json)|
|`dualgate_mitigation_summary.json`|零权重改动单次前向一致性蒸馏、正交 `DualGate` 选择性风险 AURC 及超纲盲区天花板量化（5 折标准分组 CV）|CPU / `fp64`|[dualgate_mitigation_summary.json](dualgate_mitigation_summary.json)|

## 3. 核心实验发现（定性汇总，精确数值见各 JSON 与论文表格）

- **零 GRPO 纯 Base 5B 完整复现核心能力沟壑与反向边界校准**：在未经过任何 SFT/RLVR 的 5B 纯 Base 2-shot CoT 上，两模型在 $\Kfive$ 内贪心准确率持平、超纲后 `Unfiltered` 显著拉大差距；与此同时 $\PTrue$ 与 $\Prefill$ 均出现显著反向边界校准，分歧题上 `Agreement` 遥遥领先而显式置信度低于随机，$2\times 2$ 评委偏置依旧主导；三规模纯 Base 四选一 MCQ 处于随机底线，且 5B 纯 Base 与 `Chatty` SFT 的 $\Prefill$ 均随超纲上升，因果证明 5B GRPO 的 $\Prefill$ 下降属于后训练读出旋转而非预训练规模相变。`[verified: audit-base-cot-pilot-5b-fe195ec6926b/report/summary.json、math-base-mcq-main512/report/summary.json]`
- **官方模型卡 RL 范围核查**：核实 Hugging Face 官方模型卡确认 `LittleLearner` 与 `Unfiltered` 两家族的 GRPO 阶段均使用严格的 $\Kfive$ 可验证数学题池，而前置 SFT 的对话范围与采样温度存在差异，论文与局限性已透明披露。`[verified: HF API README 核查、paper/Appendix/Experimental_Details.tex]`
- **同算力多采样显式基线依然失效**：在完全相同的 $K/2=8$ 采样预算下，对每个采样答案计算 $\PTrue$ 的均值或多数票 log-odds 在全三规模上均停留在随机或以下，而同预算行为离散度（`Agreement@8` 与 `Neg-Ent@8`）全面胜出并通过标准内分层置换检验。`[verified: ctrl-multisample-ptrue-main512/report/summary.json]`
- **统一 BH-$q$ 与分歧子集 $2\times 2$ 分解**：严格限定在分歧题子集时，评委偏置依旧主导 $\PTrue$ 跨模型差异；拆分 $U$ 胜与 $L$ 胜子集可见 $\Delta_{\mathrm{cand}}$ 符号正确但被大一个数量级的 $\Delta_{\mathrm{rater}}$ 淹没；统一 BH-$q$ 下 5B `G6–7` 上两模型风格匹配验证均未通过校正且表现一致。`[verified: revision_audits_summary.json]`
- **固定中层 + 嵌套 CV + 经验置换零分布彻底消除探针争议**：固定 50% 中层与嵌套内层 CV 消除层选择乐观偏差；残差化后 $|\cos(\wcorr^{\mathrm{resid}}, \wbound)|$ 在全部 6 个模型上严格落入 80 次随机标签经验置换零分布第 95 百分位以内，证实边界与对错方向正交；严格折外（OOF）残差化迁移调和了 pre-gen 可解性守恒与 post-gen 5B `LittleLearner` 坍塌。`[verified: revision_audits_summary.json]`
- **零权重改动修复与因果深度解耦**：ScienceQA 单标量温度缩放 $T^\star$ 在零准确率损失下大幅削减 GRPO 与 Qwen2.5-Instruct 的 ECE；MathCAMPS 上单次前向一致性蒸馏与正交 `DualGate` 在全部 6 个模型上以不重叠 95% 置信区间显著降低 ECE 与选择性风险 AURC，同时量化了超纲盲区天花板（Gate-1 拒答显著抬升保留准确率，但超纲盲区内单次前向探针衰减，多采样仍保持高区分度）；5B 与 1.3B 因果分层权重合并证明 5B logit 过锐化部分集中于末层读出（`late25`/`gradual` 可恢复大部分 SFT-GRPO ECE 差距且保住数学准确率），而口头指令劫持分布于中前层策略路由（仅均匀全层回滚可压低劫持并伴随显著数学退化）。`[verified: dualgate_mitigation_summary.json、ctrl-layerwise-merge-5b/report/summary.json、ctrl-layerwise-merge-1.3b/report/summary.json]`

## 4. 局限性与竞争解释

- 小规模纯 Base（0.6B CoT 与三规模 MCQ）在多步数学上处于随机底线，多规模主实验仍以配对 GRPO 为主并由 5B 纯 Base CoT、三路同底座对照和纯 Base ScienceQA 交叉支撑。
- ScienceQA 上近随机准确率的 GRPO 模型经单标量 $T^\star$ 缩放时，置信度压缩至选项数加权的随机期望水平而非凭空恢复缺失知识（高准确率 Qwen2.5-Instruct 上则收敛至内部最优标量）。
- 论文正文已按上述发现与严谨边界全面修订（v2.1：同步在表 2 公开 5B 纯 Base 的 Greedy 与 Avg@8 $\Delta\Delta p$、将监督式后处理头与无训练审计框架严格区分并如实报告 `DualGate` 在 `LittleLearner-5B` 上不优于单头蒸馏的盲区上限负结果、补充 `ret_L11–L44` 折外迁移弥合生成前后探针差异），完成 8.0 页严格排版、0 警告/0 越界编译与全页视觉核验。`[verified: paper/main.pdf]`

## 5. 三轮盲审对比验证（P-Accept v3.0 Standard Protocol）

全部三轮盲审均使用相同标准协议（`K=10` 篇 ACL 2025 官方主会 PDF、`M=3` 置换、视觉审查 ON、双向 A/B+B/A 成对验证 ON、严格防泄漏独立子代理）：

| 盲审轮次 | 对应稿件版本 | 定位与 $P(\text{Accept})$ | 相对 Z-Score（候选/基准均值） | 维度百分位（Meth / Exp / Clar / Veto / Overall） | 双向成对胜率（A/B+B/A 一致） | 归档路径 |
|---|---|---|---:|---|---|---|
| v1（基线） | 初稿 v1.0 | Accept · `87.7%` | `+1.72` (`8.07` / `5.12`) | `100%` 全五维（Novelty `93.3%`） | `3/3` (`100%`) | [p_accept_v1_baseline.md](p_accept_v1_baseline.md) |
| v2（首轮大改） | 补充 5 项 GPU 实验 + 图 5 + 因果合并 | Accept · `86.8%` | `+1.69` (`7.83` / `4.97`) | `100%` 全五维（Novelty `90.0%`） | `3/3` (`100%`) | [p_accept_v2_mid.md](p_accept_v2_mid.md) |
| v3（前两栏重构） | v2.1（消除指标切换/命名/正交过断言） | Accept · `86.8%` | `+1.93` (`8.17` / `4.91`) | `100%` 五维（Novelty `90.0%`） | `3/3` (`100%`) | [p_accept_v3_pre_refactor.md](p_accept_v3_pre_refactor.md) |
| **v4（最终 v3.1）** | **v3.1（两层主张 + OLMo-2-7B + 非线性 MLP + 官方双栏附录）** | **Strong Accept · `93.8%`** | **`+3.78` (`7.40` / `3.46`)** | **`100%` 全六维（含 Novelty `100%`）** | **`3/3` (`100%`, 均值 `+2.50`)** | [p_accept_v4_final.md](p_accept_v4_final.md) · [PDF](../../paper/p_accept_report.pdf) |

## 6. Stage 8.5 增补：外部效度闭环、非线性探针审计与官方 ACL 双栏重构（v3.0 → v3.1）

针对外部效度红队评审提出的核心质疑（受控对与 `Qwen2.5-1.5B` 均属 Qwen 谱系且参数较小、缺少通用多阶段同底座后训练链、缺少非线性探针对照、以及旧版附录排版不符合 ACL 双栏规范并含代码路径泄露），在 v2.1 基础上完成 5 项新增 `OLMo-2-1124-7B` GPU 运行（全项目增至 **34 项真实 GPU 运行**）、1 套全 6 模型两层非线性 GELU MLP 探针审计及全套论文重构：

| 新增运行/产物 | 核心任务与控制变量 | 算力与精度 | 结构化证据 |
|---|---|---|---|
| `mlp_probe_audit.json` | 全部 6 个 `Main-512` 冻结模型 50% 中层两层非线性 GELU MLP vs. 线性探针（含内层 CV 调参/选层与非线性边界泄漏审计） | A100 40GB / `fp32` | [mlp_probe_audit.json](mlp_probe_audit.json) |
| `external-olmo2-7b` Phase 1 | 非 Qwen 7B `OLMo-2-1124-7B` 四阶段同底座（`Base → SFT → DPO → Instruct/RLVR`）`MMLU-570`（全 57 学科）与 `ScienceQA-560` + `rot1` + 口头遵从/劫持 + 5 折 $T^\star$ | A100 40GB / `bf16` | [phase1_mcq_summary.json](../audit/external-olmo2-7b/phase1_mcq_summary.json) · [manifest.json](../audit/external-olmo2-7b/manifest.json) |
| `external-olmo2-7b` Phase 2 | 同底座 `DPO vs. RLVR` 竞赛级 `MATH-200`（难度 1–5 分层，$K=8$）：$2\times 2$ 评委偏置分解、同算力 `Agreement@8` vs. `Mean-P(True)@8`、格式匹配匿名验答 | A100 40GB / `bf16` | [phase2_math_summary.json](../audit/external-olmo2-7b/phase2_math_summary.json) · [phase2_math_within_and_disc.json](../audit/external-olmo2-7b/phase2_math_within_and_disc.json) |
| `external-olmo2-7b` Phase 3（3 项） | 三锚点因果分层权重合并（`RLVR → Base` / `RLVR → SFT` / `RLVR → DPO`，22 个独立合并检查点，联合评测 `MATH-200` + `MMLU-570` + `ScienceQA-560`） | A100 40GB / `bf16` | [Base](../audit/external-olmo2-7b/phase3_merge_base_summary.json) · [SFT](../audit/external-olmo2-7b/phase3_merge_sft_summary.json) · [DPO](../audit/external-olmo2-7b/phase3_merge_dpo_summary.json) |

### 关键新增发现（定性结论，精确数值见各 JSON 与论文表 3、表 4、表 17、表 21、表 25）

- **两层非线性 MLP 证实盲区上限并非线性读出瓶颈，并揭示 OLS 残差化下的非线性边界泄漏陷阱**：在全部 6 个 `Main-512` 冻结模型上，两层非线性 GELU MLP 在单年级内紧贴线性探针，在 `LittleLearner-5B` 的超纲盲区及高一致率分层内仍与随机无异；朴素跨边界汇总集上 MLP 看似高于线性探针的收益，源于非线性分类器从 OLS 线性残差化隐状态中重新解码出超纲边界特征，而非提取出真实的正确性表征。`[verified: mlp_probe_audit.json、paper/Appendix/Experimental_Details.tex]`
- **非 Qwen 7B 四阶段同底座完整复现全部可迁移后训练读出机制**：在独立 `OLMo-2-1124-7B` 链路上，跨领域 `MMLU-570` 校准误差随 `Base → SFT → DPO → RLVR` 单调恶化且在选项旋转下保持稳健，而通用多域 RLVR 在显著抬升口头格式遵从的同时保持零任务劫持，从而将口头指令劫持精确隔离为窄单域数学 RLVR 的特有病理；竞赛 `MATH-200` 完整复现评委偏置主导、同算力行为离散度压倒多采样显式 `P(True)` 与格式匹配错题验答坍塌至随机；单标量温度缩放 $T^\star$ 在零准确率损失下大幅恢复跨领域校准。`[verified: external-olmo2-7b/phase1_mcq_summary.json、phase2_math_within_and_disc.json]`
- **非 Qwen 7B 三锚点因果分层合并验证末层读出局域化**：因 SFT 与 DPO 阶段已累积注入大量过度自信，将 RLVR 末层回滚至 DPO 或 SFT 锚点仅能有限改善 `MMLU-570` 校准；相反，仅将末 25% 变换层与语言模型输出头回滚至未锐化的 Base 锚点（`late25`），可在保住竞赛数学准确率的同时将 `MMLU-570` 与 `ScienceQA-560` 的校准误差近乎减半，在帕累托前沿上严格占优于渐变与全层均匀回滚。`[verified: external-olmo2-7b/phase3_merge_base_summary.json、phase3_merge_sft_summary.json、phase3_merge_dpo_summary.json]`
- **两层主张叙事与官方 ACL 双栏成稿（v3.1）**：正文严格划分为 Tier 1（受控预训练暴露因果结论）与 Tier 2（跨家族后训练读出机制复现），移除全部 `Exp 1–6` 流水账编号、全部附录单栏/缩放表及内部代码路径，最终成稿正文精确 **8.0 页**、全稿 23 页官方双栏、0 错误/0 警告/0 越界，在 **P-Accept v4** 标准协议盲审中跃升至 **Strong Accept**（全六维 `#1.00/11`、双向成对全胜）。`[verified: paper/main.pdf、paper/p_accept_report.pdf、p_accept_v4_final.md]`
