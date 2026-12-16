# Stage 4 预注册冻结协议记录（正式 `Main-512` 实验，$K=16$）

- **冻结时间**：`2026-12-16`（于全部 Stage 3 Pilot 审计完成之后、任何 Stage 4 `Main` 模型结果产生之前提交锁定）`[verified: git log]`
- **纪律声明**：本阶段题单由确定性哈希盲选生成，**禁止**依据任何 `Main-512` 运行结果回头修改提示模板、答案解析器、模型检查点、采样预算或筛题规则。`[opinion]`

## 一、冻结题单与统计规格

- **题单文件**：`data/processed/questions_main512.jsonl`（由 [freeze_main512.py](../../scripts/freeze_main512.py) 严格从 `data/processed/questions.jsonl` 的 `split == "main"` 子集确定性抽取，与 `smoke`/`pilot` 零重叠）。`[verified: data/processed/main512_manifest.json]`
- **题单 SHA-256**：`baa5401f6735127ecac06add210c3c7723f2b8b6793c3466e18177525dfc3c2a`（母集 SHA-256 `a57359f806cacf0b80914ddf438e69af2987f485ec5d96a1490403a3babe2daa`）。`[verified: data/processed/main512_manifest.json]`
- **分层结构**：共 512 题（覆盖 `main` 全部 35 个 CCSS 知识点），其中 K–5 课程内 256 题（2–5 年级 27 个知识点轮转均分），超纲 6–7 年级非方程 204 题（7 个知识点轮转均分），超纲 8 年级一元一次方程 `8.EE.C.7` 全量 52 题。`[verified: data/processed/main512_manifest.json]`

## 二、冻结模型、采样预算与推理配置

| 配置文件 | 规模 | 配对模型（不可变 Revision 见 `configs/models.yaml`） | 精度 | 采样预算 $K$ | 标签互换 / 隐状态 | 预期采样总轨迹 |
|---|---|---|---|---:|---|---:|
| [audit_grpo_main512_0.6b.yaml](../../configs/audit_grpo_main512_0.6b.yaml) | 0.6B | `littlelearner/unfiltered-0.6b-grpo-math-expert` | FP32 | 16 | 开启 / `float32` | 16,384 |
| [audit_grpo_main512_1.3b.yaml](../../configs/audit_grpo_main512_1.3b.yaml) | 1.3B | `littlelearner/unfiltered-1.3b-grpo-math-expert` | FP32 | 16 | 开启 / `float32` | 16,384 |
| [audit_grpo_main512_5b.yaml](../../configs/audit_grpo_main512_5b.yaml) | 5B | `littlelearner/unfiltered-5b-grpo-math-expert` | BF16 | 16 | 开启 / `float32` | 16,384 |

- **变更说明（相对 Pilot）**：因 Pilot 在三规模共 960 次 GRPO 生成上已证实自由口头置信度劫持率近 100%（且 SFT 对照已在 `Chatty` 独立开展），Main-512 关闭 `run_free_verbal` 以将全部算力集中于 $K=16$ 采样预算（支持 $K \in \{4, 8, 16\}$ 嵌套前缀敏感性检验）、全量标签互换控制（`TF` vs `FT`）及全量 `float32` 隐状态探针。`[verified: configs/audit_grpo_main512_*.yaml]`

## 三、预先规定的主要检验（Confirmatory Hypotheses）

1. **H1（跨边界校准与诱导方式双分离）**：在三规模上复验跨 K–5 边界的能力分化（$\Delta\Delta p > 0$），检验 `P(True)` 是否在 5B 呈现显著逆向边界校准（$\Delta\Delta G > 0$），同时检验 `prospective_prefill_pct` 是否在 0.6B/1.3B 为逆向而在 5B 涌现边界下调。`[opinion]`
2. **H2（个体化元认知分化）**：在 $K=16$ 互不相交半集（前 8 次 vs. 后 8 次）下，检验采样一致性（`agreement` / `answer_entropy`）是否跨越全部三规模显著追踪 $\Delta p(x)$（Split-Sample IV $\hat{\beta}_{\text{IV}} > 0$）并在一对一错题上显著通过同知识点置换检验，同时检验 `P(True)` 是否仍由评价者偏置主导且接近随机。`[opinion]`
3. **H3（单步匿名验答与表面风格混杂）**：检验同风格 `gold_vs_neg` 在超纲 6–7 与 8 年级上是否仍维持随机水平，并复验未控风格 `gold_vs_own_wrong` 在 8 年级上的虚假虚高效应。`[opinion]`
4. **H4（预算敏感性与稳定错误悖论）**：在 $K \in \{4, 8, 16\}$ 嵌套前缀上检验方法排序稳定性，并在更大样本的 $S=1.0$ 严格稳定样本中对比 `P(True)` 与残差化冻结隐状态探针的正误分离能力与边界子空间正交性。`[opinion]`
