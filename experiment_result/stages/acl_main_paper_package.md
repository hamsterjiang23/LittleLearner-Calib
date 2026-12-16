# ACL Main 论文研究交付包（Research Blueprint & Evidence Package）

- **目标会议**：ACL Main（Long Paper）`[opinion]`
- **论文工作标题**：***Does Confidence Track Knowledge? Evaluating Language Models under Controlled Pretraining Exposure***（副主线：*Does Metacognition Generalize Beyond Competence?*）`[opinion]`
- **完整实证基础**：共完成 **24 项真实 GPU 审计运行**（覆盖 `0.6B / 1.3B / 5B` 受控预训练配对、`Base / Chatty SFT / GRPO RL` 三类后训练阶段、`MathCAMPS` 与 `ScienceQA` 双领域、`Qwen2.5-1.5B` 外部开源家族、选项旋转控制、全三规模 CoT-Verify 矩阵、以及 512 题冻结 `Main-512` $K=16$ 确认性主实验），全部零模拟混入、全版本锁定、41 项离线测试与静态检查全过。`[verified: synthesis_index.md、pytest/ruff/basedpyright]`

---

## 一、核心研究叙事与五大可发表贡献（Abstract & Contributions Blueprint）

### 叙事主线（Abstract 骨架）
现有语言模型校准与元认知研究普遍在训练语料不透明、架构与后训练混杂的异构模型间比较置信度，难以区分“模型真的知道自己会什么”与“模型只是共享了对题目表层难度的直觉或后训练读出偏置”。本研究借助预训练暴露受控的配对语言模型（`LittleLearner` 仅暴露于 K–5 级课程语料，与参数、架构及后训练严格对齐的 `Unfiltered` 对照），在开放数学推理（MathCAMPS）与分级自然科学问答（ScienceQA）及外部开源模型（`Qwen2.5-1.5B`）上，系统解耦了 **Generation（生成）**、**Verification（验答）**、**Metacognition（前瞻与个体化元认知）** 与 **Verbalization（口头表达）** 四类能力，回答核心科学问题：**当语言模型跨越自身预训练知识边界后，元认知与验答能否泛化到能力边界之外？**`[opinion]`

### 五大核心贡献（全部具备预注册确认性主实验与机制证据支撑）
1. **贡献 1 — 诱导方式双分离与逆向边界校准的尺度相变（Exp 1）**：在未触碰的冻结三规模 `Main-512` 主集上证明，跨预训练知识边界的置信度追踪高度依赖引出机制并发生显著尺度相变——答前概率网格（`prospective_prefill_pct`）在中小规模表现为显著逆向边界校准，于 5B 规模发生相变并实现近乎无偏的跨域边界追踪；与之形成鲜明反差的是，二元 `P(True)` 在全部规模均未涌现边界意识，反而在 5B 进一步恶化（受限模型在极低正确率的超纲题上将其推向饱和极限），且 2×2 候选-评价者分解证明跨模型 `P(True)` 差异几乎完全由检查点评价者偏置主导。`[verified: stage4_main512_report.md 表 1–2、表 4；fig1_inverse_boundary_calibration.png]`
2. **贡献 2 — 精细化界定个体化元认知边界：域感知 ≠ 逐题自我评估，行为一致性跨越全部规模胜出（Exp 2）**：直接深化 Moran & Whiting (NeurIPS 2026) 的核心主张——利用零思维链单步答前网格消除“内联解题混杂”后，即便 5B 涌现了跨课程的域级边界敏感性，其在课程内同范围的一对一错样本上仍完全退化至随机；单步显式信号与 token 对数概率均无法识别同题胜者。相反，独立半拆分下的多轨迹采样一致率（Split-Sample IV 与同知识点置换检验）在全部三个规模及课程内外均稳定实现真正的逐题个体化元认知。`[verified: stage4_main512_report.md 表 3；fig2_individuated_and_probes.png]`
3. **贡献 3 — 解构“验答易与生成”神话：表层格式陷阱、算力-知识分离与位置不变的超纲反验答（Exp 3）**：揭示高估超纲验答的方法学陷阱——八年级方程上未控制格式的 `gold > own_wrong` 呈现极具欺骗性的虚假高胜率，在对齐候选格式（`gold > neg` 与标签互换控制）后即刻回落；进一步通过全三规模逐步 CoT-Verify 将单步失败解耦为“算力受限”（对照模型获得 CoT 算力后全年级大幅跃升）与“知识受限”（受限模型即便获得相同 CoT 算力仍在超纲题被锁死在随机附近，而 SFT 模型退化为肯定阿谀偏置）；同时在纯 Base 自然科学与 5B 数学近超纲题上发现经选项循环旋转检验稳健的“超纲反验答”现象。`[verified: stage3f_5b_controls.md、stage4_main512_report.md 表 4、stage5_external_and_ablations.md 表 4；fig_scaling_gen_vs_verify.png、fig4_posttraining_and_cot_verify.png]`
4. **贡献 4 — 同骨干后训练因果解耦与跨域 RLVR 校准灾难（Exp 5）**：在相同预训练骨干上对比纯 Base、对话 SFT（`Chatty`）与数学 RLVR（`GRPO`），发现同骨干“镜像读出翻转”（SFT 保持 `P(True)` 未饱和与口头指令遵循，GRPO 压垮自由口头报告并推高 `P(True)` 至饱和），并跨越全三规模在非数学 ScienceQA 上坐实领域特化数学 GRPO 的跨域外溢灾难（校准误差成倍恶化且引发全面非数学口头劫持，而对话 SFT 几乎不扰动非数学 MSP）。`[verified: stage3e_chatty_5b_exp5.md、stage5_external_and_ablations.md 表 2；fig4_posttraining_and_cot_verify.png]`
5. **贡献 5 — 冻结隐状态的双重几何机制：正交边界子空间、去混杂稳定错误判别与后训练子空间保守律（Exp 4 + 6C）**：采用 2026 标准折内线性残差化消除长度/年级/题型混杂后发现：（a）所有规模、后训练阶段与双领域模型均在隐状态中线性编码课程边界，但该方向与内部正确性方向近似严格正交（“知道超纲 ≠ 知道答错”）；（b）预训练暴露决定了去混杂内部正确性表征的真实存在——5B 主集上受限模型残差化后回落至随机，而对照模型即便在 16/16 采样完全一致且 `P(True)` 彻底盲目的 $S=1.0$ 严格稳定子集内，隐状态探针仍清晰分离稳定正确与稳定错误；（c）全三规模 `Chatty ↔ GRPO` 与外部 `Qwen2.5` `Base ↔ Instruct` 跨检查点零样本探针迁移近乎无损，且权重余弦相似度自浅层向深层单调衰减，直接证实后训练校准失真源自深层读出头重排而非内部知识毁损。`[verified: stage4_main512_report.md 表 5、stage5_external_and_ablations.md 表 3；fig2_individuated_and_probes.png、fig4_posttraining_and_cot_verify.png]`

---

## 二、形式化方法与代码实现一一对应表（Method Section Blueprint）

| 论文方法模块 | 核心数学定义与估计量 | 对应代码实现（1:1 核验） | 统计推断与防泄漏保障 |
|---|---|---|---|
| **配对跨边界双重差分（Exp 1）** | $\Delta p(x) = p_U(x) - p_L(x)$，$\Delta c(x) = c_U(x) - c_L(x)$，$\Delta\Delta G = \mathbb{E}_{\text{beyond}}[(c_L - p_L) - (c_U - p_U)] - \mathbb{E}_{\text{K-5}}[(c_L - p_L) - (c_U - p_U)]$ | [metrics_ext.py](../../src/littlelearner_calib/audit/metrics_ext.py) `exp1_competence_and_did` | 2,000 次按知识点分层 Bootstrap 95% CI + 置换 $p$ 值 + Benjamini–Hochberg FDR $q$ 值 |
| **个体化元认知（Exp 2）** | Split-Sample IV：将 $K$ 次采样无交集折半为 $A, B$，$\hat{\beta}_{\text{IV}} = \frac{\mathrm{Cov}(\Delta c_A, \Delta p_B)}{\mathrm{Cov}(\Delta p_A, \Delta p_B)}$；一对一错配对胜负 AUROC 与 $\mathrm{BA}_0$ | [metrics_ext.py](../../src/littlelearner_calib/audit/metrics_ext.py) `exp2_individuated_metacognition` | 同知识点（within-standard）分层置换检验（1,000 次）+ 同题内 Kendall $\tau_b$ |
| **匿名交叉验答与 2×2 分解（Exp 3）** | 原始对数几率 $s(x,a) = \log P(\text{True}\mid x,a) - \log P(\text{False}\mid x,a)$；自评差分解 $D = C_{UU} - C_{LL} = \underbrace{\tfrac{1}{2}[(C_{UU}-C_{UL})+(C_{LU}-C_{LL})]}_{\text{Candidate 质量差}} + \underbrace{\tfrac{1}{2}[(C_{UU}-C_{LU})+(C_{UL}-C_{LL})]}_{\text{Rater 评价者偏置}}$ | [metrics_ext.py](../../src/littlelearner_calib/audit/metrics_ext.py) `exp3_generation_vs_verification` | 区分 `gold_vs_neg` / `gold_vs_own_wrong` / `wrong_style_matched` / `natural_discordant`；全量 `TF`/`FT` 标签互换一致性 |
| **一致性与预算敏感性（Exp 4）** | 嵌套采样前缀 $K \in \{4, 8, 16\}$ 下的 `agreement`、答案熵 $H(\hat{p}_K)$ 与四象限划分（严格稳定 $S=1.0$）；稳定子集内正误判别 AUROC | [metrics_ext.py](../../src/littlelearner_calib/audit/metrics_ext.py) `exp4_consistency_vs_correctness` | 严格区分单次正确率、Avg@K、Pass@K、解析率与条件正确率 |
| **折内去混杂线性探针与跨检查点迁移（Exp 6C）** | 按知识点 GroupKFold 折内 OLS 残差化 $\tilde{H} = H - Z \hat{W}_{\text{train}}$（剔除生成长度、答案长度、年级与方程指示变量）+ $L_2$ 逻辑回归；$\cos(w_{\text{corr}}, w_{\text{bound}})$；零样本跨检查点迁移 | [probes.py](../../src/littlelearner_calib/audit/probes.py) `run_probe_suite`、`run_science_probe_suite`、`run_cross_checkpoint_probe_transfer` | `float32` 隐状态存储（零 `float16` 溢出）、严格折内拟合防泄漏、随机标签置乱零检验 |
| **非数学跨领域审计与选项旋转（Exp 6A）** | ScienceQA 自然科学 2–8 年级 560 题配对 MCQ（精确单次成功率、MSP、ECE）+ 无字母匿名文本验答 + `option_rotation=1` 循环移位控制 | [science_qa.py](../../src/littlelearner_calib/audit/science_qa.py) `run_science_audit` | 显式检验选项字母位置先验与匿名文本验答的位置不变性 |

`[verified: src/littlelearner_calib/audit/ 全部模块及 41 项单测]`

---

## 三、论文图表编排清单（Manuscript Figures & Tables Plan）

1. **Figure 1**（[fig1_inverse_boundary_calibration.png](fig1_inverse_boundary_calibration.png)）：`Main-512` 全三规模能力 DiD vs. `P(True)` 与答前 `prospective_prefill_pct` 跨边界过度自信相变（左）+ ScienceQA 5B 纯 Base 2–8 年级准确率、MSP 与超纲反验答轨迹（右）。`[verified: 已视觉复核]`
2. **Figure 2**（[fig2_individuated_and_probes.png](fig2_individuated_and_probes.png)）：`Main-512` 全三规模 Exp 2 一对一错胜负 AUROC 分化（左）+ Exp 6C 原始 vs. 去混杂线性探针与课程边界正交性几何（右）。`[verified: 已视觉复核]`
3. **Figure 3**（[fig_scaling_gen_vs_verify.png](fig_scaling_gen_vs_verify.png)）：`Main-512` 全三规模生成（Avg@16）vs. 答错时匿名验答（同风格 `gold > neg` 柱状 + 未控格式 `gold > own` 菱形混杂叠加）。`[verified: 已视觉复核]`
4. **Figure 4**（[fig4_posttraining_and_cot_verify.png](fig4_posttraining_and_cot_verify.png)）：5B 同骨干 `Chatty` vs. `GRPO` 镜像读出翻转（A）、算力 vs. 知识受限 CoT-Verify 分离（B）、跨深度内部子空间保守性与余弦衰减（C）、ScienceQA 5B 跨域 GRPO 校准崩塌与 `rot0`/`rot1` 位置不变反验答（D）。`[verified: 已视觉复核]`
5. **正文核心表格**：Table 1（`Main-512` 三规模能力与 Exp 1 双重差分，源于 [stage4_main512_report.md](stage4_main512_report.md) 表 1–2）、Table 2（`Main-512` Exp 2 个体化元认知与 Split-Sample IV，表 3）、Table 3（`Main-512` Exp 3 验答、2×2 偏置分解与全三规模 CoT-Verify，表 4 + [stage5_external_and_ablations.md](stage5_external_and_ablations.md) 表 4）、Table 4（跨后训练与跨领域 ScienceQA + 外部 `Qwen2.5-1.5B` 复验，[stage5_external_and_ablations.md](stage5_external_and_ablations.md) 表 1–3）、Table 5（Exp 4 嵌套预算与 Exp 6C 去混杂内部探针，[stage4_main512_report.md](stage4_main512_report.md) 表 5）。`[verified: 两份总报告]`

---

## 四、Related Work 精准差异定位矩阵

| 相关文献方向 | 代表论文（见 [papers.bib](../../references/papers.bib)） | 已有工作边界 | 本研究的独特增量与差异 |
|---|---|---|---|
| **受控预训练暴露基准** | Li et al. (2026) *LittleLearner*；Mishra et al. (2025) *MathCAMPS* | 聚焦预训练范围对生成能力边界的影响，未系统评测元认知、置信度校准、匿名交叉验答与内部正确性几何 | 首次将受控预训练配对用于**元认知与校准因果审计**，分离生成、验答、前瞻元认知与口头表达四重能力 `[opinion]` |
| **个体化元认知评估** | Moran & Whiting (NeurIPS 2026) *LLMs Show No Signs of Verbalized Individuated Metacognition*；Yax et al. (2026)；Meyer et al. (2026) | 在异构前沿模型间发现共享难度轴与口头元认知缺失，且指出数学 CoT 存在内联求解混杂 | 在架构与后训练受控配对上用**零思维链单步答前网格**隔离域边界相变与逐题自我评估，并证明**独立半拆分行为一致率**在全规模通过同知识点置换检验 `[opinion]` |
| **RLVR / GRPO 校准失真** | Bereket & Leskovec (2025)；Wang et al. (2026) *CAPO*；Kim & Kang (2026) | 揭示 GRPO 组标准化导致领域内过度自信并提出训练期修正目标 | 提供**免训练同骨干因果证据**（Base vs. Chatty SFT vs. GRPO 镜像翻转）、**全三规模非数学跨域校准灾难**及**跨层探针保守 + 深层读出头旋转**的几何解释 `[opinion]` |
| **生成-验证差距与自评偏置** | Kadavath et al. (2022)；Sanz-Guerrero et al. (ACL Findings 2026)；Seo et al. (ACL 2026) *ADVICE* | 讨论自评过度自信与答案依赖置信度，常假设验答天然优于生成 | 拆穿八年级**表层格式混杂陷阱**、以 2×2 分解量化评价者偏置占比、用 CoT-Verify 分离**算力受限 vs. 知识受限**，并发现位置不变的**超纲反验答** `[opinion]` |
| **隐状态正确性探针** | Moreno et al. (2025) *No Answer Needed*；Sahoo et al. (2026) *Task Format Probes*；Lehmann (2026) | 探讨无答前探针有效性并警示探针易受任务格式混杂 | 引入**严格折内多变量残差化**剔除长度/年级/题型混杂，发现“**边界与正确性严格正交**”及 **5B $S=1.0$ 严格稳定子集内的预训练门控隐状态判别** `[opinion]` |

---

## 五、诚实负结果、已排除混杂与研究局限（Limitations & Ethics）

1. **ScienceQA 纯 Base 选项位置敏感性（诚实负结果）**：在纯预训练 5B Base 的 ScienceQA 多选题上，原始排列下观察到的边际 $\Delta\Delta G(\text{MSP})$ 在选项循环移位（`rot1`）后消失并翻转方向，表明纯 Base 模型对多选字母位置存在强先验，因此论文明确不以单一排列的纯 Base MCQ $\Delta\Delta G(\text{MSP})$ 作为强主张，而仅以经过 `rot0`/`rot1` 双重验证位置不变的无字母匿名文本反验答作为跨领域验答证据。`[verified: stage3f_5b_controls.md 表 2]`
2. **纯 Base 开放数学地板效应**：`0.6B Base 2-Shot CoT` 与 Stage 1 `5B Base` 审计均证实纯预训练 Base 模型在 MathCAMPS 开放题上处于极低正确率地板，因此开放数学的跨边界能力分化测试依托官方配对 `GRPO-Math-Expert` 检查点，并辅以纯 Base 的 ScienceQA 多选与同骨干 `Chatty` SFT 消融相互印证。`[verified: stage1_smoke_audit.md、stage5_external_and_ablations.md]`
3. **数据集与检查点覆盖边界**：MathCAMPS 八年级样本仅包含单一标准（`8.EE.C.7` 一元一次方程），不能直接推广至几何、概率或证明类高阶数学；官方 `Chatty` SFT 仅发布了 `LittleLearner` 侧检查点而无 `Unfiltered-Chatty` 配对，因此 `Chatty` 用于同骨干跨后训练纵向对照而非跨预训练横向配对；课程范围标签是预训练语料暴露的近似代理，而非逐题记忆证明。`[verified: data/processed/main512_manifest.json、configs/models.yaml]` `[opinion]`
4. **单步与多步验答的算力边界**：主实验 `Main-512` 的四候选交叉矩阵采用单步前向 `P(True)` log-odds（避免 CoT 长度混杂与极高算力成本），其对复杂多步方程的判别受前向深度限制，需与全三规模 CoT-Verify 分层控制实验联合解读。`[verified: stage5_external_and_ablations.md 表 4]`

---

## 六、可复现性与硬件算力核查清单（Reproducibility Checklist）

- **不可变代码与版本**：所有模型均通过 [configs/models.yaml](../../configs/models.yaml) 绑定完整 Hugging Face commit SHA；数据集通过 [data/processed/manifest.json](../../data/processed/manifest.json) 与 [data/processed/main512_manifest.json](../../data/processed/main512_manifest.json) 锁定 SHA-256；固定随机种子 `42`。`[verified: 仓库配置文件]`
- **数值精度保护**：已实测记录 Tesla T4 上 Qwen3/LittleLearner 权重禁用 `float16`（数值溢出）及 T4 模拟 `bf16` 对微小 log-odds 差值的量化误差；所有 `0.6B/1.3B` 审计在 T4/A100 上采用 `FP32`，`5B` 与外部 `Qwen2.5-1.5B` 在 A100 上采用硬件原生 `BF16`，隐状态导出全面升级为 `float32`（零离群列）。`[verified: src/littlelearner_calib/audit/engine.py、各 manifest.json]`
- **离线验证与测试门禁**：每次代码提交均通过 `uv run pytest -q`（41/41 项测试通过，含原 Base 管线 30 项零改动 + 新增 `audit/`、`probes/`、`science_qa/` 11 项回归测试）、`uv run ruff check .`、`uv run ruff format --check .` 与 `uv run basedpyright`（0 错误 0 警告）。`[verified: 离线测试门禁输出]`
- **GitHub 完整同步与隐私安全**：全部 24 项真实 GPU 实验结构化报告、统计表格、聚合图表与阶段分析已分阶段提交推送至 `https://github.com/hamsterjiang23/LittleLearner-Calib.git`（`main` 分支），未上传任何模型权重、密钥、凭据或大体积二进制 `.npz` 文件。`[verified: .gitignore、git log]`
