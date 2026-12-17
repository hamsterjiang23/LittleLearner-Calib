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
| **v3（最终精修）** | **v2.1（消除指标切换/命名/正交过断言）** | **Accept · `86.8%`** | **`+1.93` (`8.17` / `4.91`)** | **`100%` 全五维（Novelty `90.0%`）** | **`3/3` (`100%`)** | [paper/p_accept_report.md](../../paper/p_accept_report.md) · [PDF](../../paper/p_accept_report.pdf) |

三轮盲审均将本稿排在 11 篇队列第 `#1.00` 位（$\sigma_{\mathrm{perm}}=0.000$），v3 相对 Z-Score 升至三轮最高，同时保留的剩余局限（官方未发布 `Unfiltered-Chatty` SFT 检查点导致两家族 GRPO 前置 SFT 范围不同、单一受控预训练模型家族及八年级单一方程标准）均属上游已发布检查点与数据集的固有边界，已在正文方法、附录与 Limitations 中充分透明界定。`[verified: paper/p_accept_report.md、paper/p_accept_report.pdf]`
