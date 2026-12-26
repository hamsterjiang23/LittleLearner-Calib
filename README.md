# LittleLearner-Calib

**同一道题，预训练范围不同的两个模型谁更有把握？谁更可能答对？**

**ACL Main 工作题目**　*Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure*。以冻结的 LittleLearner 和 Unfiltered 为对照，检验自报置信度能否追踪各自的解题能力，并区分题目难度、输出一致性和看过答案后的验答能力。详见[投稿定位与证据要求](experiment_plan/related_work_and_novelty.md)。`[opinion]`

**v8.13 ARR 格式复核**　[核查记录](paper/arr_check_v8.13.md)。匿名工程与 PDF 一致。正文的图文间距小于模板默认值，恢复后结论进入第 9 页。建议修订版式后再提交。 `[verified: paper/arr_check_v8.13.md 的独立编译对照]` `[opinion]`

**v8.13 匿名稿**　[PDF](paper/main.pdf) · [Overleaf 工程](LittleLearner_Calib_ACL_Overleaf_v8.13.zip) · [修订记录](paper/report.md) · [逐行核对](experiment_result/stages/v813_numeric_audit.csv)。已修正正文、附录和图表中的数值与统计范围。按各自显示精度核对 26 张实验表的 2,706 项，未发现剩余差异。正文 8 页，全文 28 页。 `[verified: paper/report.md 的 v8.13 复核、v813_numeric_audit.csv]`

**v8.12 数值核查（未改稿）**　[差异与计算依据](paper/numeric_audit_v8.12.md) · [逐行对照](experiment_result/stages/v812_numeric_audit.csv)。26 张实验表中 8 行有差异，正文、图示和统计口径另列。 `[verified: v812_numeric_audit.csv，核查基线 9b3fee6]`

**v8.12 公式与引文复核（历史快照 9b3fee6）**　[匿名 PDF](https://github.com/hamsterjiang23/LittleLearner-Calib/blob/9b3fee6af48b3799798e8b3badd2a76fecf4c9c4/paper/main.pdf) · [Overleaf 工程](LittleLearner_Calib_ACL_Overleaf_v8.12.zip) · [逐条核查清单](paper/citation_audit_v8.12.md)。9 组独立公式均可跳转。核对原稿 45 篇文献，补充 1 篇 AURC 来源，修订相关工作与实验改编的归属。正文 8 页，全文 28 页。`[verified: paper/report.md 的 v8.12 复核、paper/references.bib]`

**v8.11 附录公式编号（历史快照 176339e）**　[Overleaf 工程](LittleLearner_Calib_ACL_Overleaf_v8.11.zip) · [复核记录](paper/report.md)。第 28 页 F.4 的固定轨迹目标函数已编号为式（9）。其余 27 页与 v8.10 逐页渲染一致。`[verified: paper/main.pdf 第 28 页，paper/report.md 的 v8.11 复核]`

**v8.10 引言衔接（历史快照 0664ae7）**　[Overleaf 工程](LittleLearner_Calib_ACL_Overleaf_v8.10.zip) · [复核记录](paper/report.md)。引言第二段的最后一句引出三项贡献，正好排满首页右栏第 56 行。第 2 页仍直接列出三项贡献，全文 28 页。`[verified: paper/main.pdf 第 1–2 页，paper/report.md 的 v8.10 复核]`

**v8.9 引言贡献列表（历史快照 484943e）**　[Overleaf 工程](LittleLearner_Calib_ACL_Overleaf_v8.9.zip) · [复核记录](paper/report.md)。第 2 页图 2 下方直接列出三项贡献，条目以加粗短语开头，栏底无新增空白。其余 27 页的渲染与 v8.8 一致。`[verified: paper/main.pdf 第 2 页，paper/report.md 的 v8.9 复核]`

**v8.8 引言与首页（历史快照 84d414d）**　[Overleaf 工程](LittleLearner_Calib_ACL_Overleaf_v8.8.zip) · [复核记录](paper/report.md)。文献对比表 1 排在首页图 1 下方。引言原前三段合并，第二段补充与相关工作的对照。三项贡献连同引导句排在第 2 页图 2 下方。正文 8 页，全文 28 页。`[verified: paper/main.pdf 第 1、2、8、9、28 页，paper/main_sections/introduction.tex]`

**v8.7 正文逐栏复核（历史快照 5f283d9）**　[Overleaf 工程](LittleLearner_Calib_ACL_Overleaf_v8.7.zip) · [第 3、5 页前后对照](experiment_result/stages/v87_layout.png) · [复核记录](paper/report.md)。正文 8 页、全文 28 页。补清答前和答后的预测目标、匿名交叉评分及同预算比较。正文 16 栏的栏底空白均在约 2 pt 以内。首页无表，第 8 页保留两段相关工作和结论。第 26、28 页两栏末行仍对齐。`[verified: paper/main.pdf 第 1–9、26、28 页，paper/report.md 的 v8.7 复核]`

**v8.6 论文修订（历史快照 2ec929f）**　[Overleaf 工程](LittleLearner_Calib_ACL_Overleaf_v8.6.zip) · [复核记录](paper/report.md)。正文 8 页，全文 28 页。首页移除贪心正误交叉表，图 3 并列展示答前置信度和 GRPO 的验答分数与采样正确率。第 8 页相关工作按两个研究问题展开，第 26、28 页已平衡双栏。实验结果不变。`[verified: paper/main.pdf 第 1、3、8、26、28 页]`

**v8.5 正文排版（历史快照 ed0b633）**　[Overleaf 工程](LittleLearner_Calib_ACL_Overleaf_v8.5.zip) · [排版核查](paper/report.md)。正文 8 页均有图和表，首张表列出两模型贪心正误，图 3 比较答前置信度，图 8 展示同预算配对增益及区间。以下旧版表号与文件哈希对应各版历史快照。`[verified: paper/main.pdf 第 1–8 页]`

**v8.4 投稿前复核（2026-12-26）**　[匿名 PDF](paper/main.pdf) · [Overleaf 工程](LittleLearner_Calib_ACL_Overleaf_v8.4.zip) · [核查与待确认事项](paper/report.md) · [复算记录](experiment_result/README.md#v84-check)。同一次采样下，增加生成时的词元熵使六个模型各自的答对排序 AUROC 提高 0.047 至 0.084。两个模型只有一个答对时，三个规模的增益均未显著。干预拒答统计改用正式 Main-512 标签，三种追问按原题联合抽样。使用已有记录，未新增训练。`[verified: experiment_result/stages/stage9_mitigation_summary.json L32046 起，scripts/recheck_paper.py L95–159，paper/main_sections/experiments.tex L219]`

**v8.3 论文与复核（历史快照 7b912f7）**　[Overleaf 工程](LittleLearner_Calib_ACL_Overleaf_v8.3.zip) · [复跑与排错记录](experiment_result/README.md#v83-replay) · [逐题标志](experiment_result/stages/v83_replay.json)。使用四组分离监督目标的 5B 适配器，重新评估了 2,400 条追问、交叉评分、探针与科学题拒答。在冻结模型答对的科学题上，W-KL 版 LittleLearner 拒答 34/46，Unfiltered 拒答 0/39。两者在 135 道冻结分歧题上的 P(True) 差值仍未显著区分谁答对。 `[verified: paper/Appendix/Post_Mitigation_Audit.tex L93–95、L163，tests/test_mitigation_audit.py L234 起]`

**v8.3 统计复核（2026-12-26）**　三规模 1,615 行验答统计已按同一协议重新计算。5B Base 答前主分析使用 Avg@8，过置信变化 +0.033，p=0.112。greedy 敏感性分析为 +0.132，p=0.004。[双口径复算](experiment_result/audit/audit-base-cot-main512-5b-v82-5e777e127048/report/exp1_pre_sensitivity.json) · [实验索引](experiment_result/README.md)。`[verified: exp1_pre_sensitivity.json 的 sample_accuracy 和 correct]`
- ✅ **Stage 0**：3,322 题冻结 MathCAMPS 双形式题单与离线模拟验收完成。`[verified: data/processed/manifest.json、experiment_result/README.md]`
- ✅ **Stage 1**：完成 0.6B/5B Base 与 0.6B/1.3B GRPO-Math-Expert 的真实 GPU `smoke` 测量审计（[Stage 1 报告](experiment_result/stages/stage1_smoke_audit.md)）。`[verified: experiment_result/stages/stage1_smoke_audit.md]`
- ✅ **Stage 2**：保留原 Base 协议不变，新增独立 `audit/` 完整审计管线（配对 GRPO/Chatty/Base-CoT/External 批采样、答案段与全序列概率、原始 `P(True)` log-odds、标签互换控制、prefill 网格概率、Split-Sample IV、Exp 2 同层配对胜负 AUROC 与置换检验、Exp 3 四候选匿名交叉验答与 2×2 分解、Exp 4 稳定错误四象限、去混杂线性探针、跨检查点探针迁移及 Fig 1–5 论文级聚合图），全部 41 项测试与静态检查通过。`[verified: src/littlelearner_calib/audit/、tests/test_audit.py、tests/test_probes.py、tests/test_science_qa.py]`
- ✅ **Stage 3**：已完成全三规模配对 GRPO Pilot（[3A](experiment_result/stages/stage3a_pilot_0.6b.md) · [3D](experiment_result/stages/stage3d_pilot_1.3b.md) · [3C](experiment_result/stages/stage3c_pilot_5b.md)）、ScienceQA 5B Base（[3B](experiment_result/stages/stage3b_scienceqa_5b_base.md)）、全三规模 `Chatty` SFT 因果对照与跨检查点探针迁移（[3E](experiment_result/stages/stage3e_chatty_5b_exp5.md)）、及全三规模 GRPO/Chatty CoT-Verify、ScienceQA-GRPO 与选项旋转 `rot1` 对照（[3F](experiment_result/stages/stage3f_5b_controls.md)）。`[verified: experiment_result/stages/stage3f_5b_controls.md]`
- ✅ **Stage 4（全三规模 `0.6B` / `1.3B` / `5B` 确认性主实验完成）**：基于预注册分层题单（`Main-512`，全 35 知识点、全量 52 道八年级方程、$K=16$ 共 49,152 次采样），全部三规模已完成并在未触碰主集上系统确认预注册假设 H1–H4（[Stage 4 三规模总报告](experiment_result/stages/stage4_main512_report.md) · [Fig 1–5 总览](experiment_result/stages/synthesis_index.md)）。`[verified: experiment_result/stages/stage4_main512_report.md]`
- ✅ **Stage 5（外部复验与全尺度消融完成）**：已完成外部开源模型 `Qwen2.5-1.5B`（Base vs. Instruct，MathCAMPS + ScienceQA + 跨检查点探针迁移）、全三规模 `ScienceQA`（Base / Chatty / GRPO + 选项旋转）、`0.6B Base-CoT` 地板对照及全三规模 `CoT-Verify` 矩阵（[Stage 5 总报告](experiment_result/stages/stage5_external_and_ablations.md)）。`[verified: experiment_result/stages/stage5_external_and_ablations.md]`
- ✅ **Stage 6（ACL Main 论文交付包完成）**：已形成完整论文叙事、核心贡献、形式化 Method、图表编排、Related Work 差异矩阵、诚实负结果与 Limitations 及可复现性清单（[ACL Main 论文交付包](experiment_result/stages/acl_main_paper_package.md)）。`[verified: experiment_result/stages/acl_main_paper_package.md]`
- ✅ **Stage 7（ACL Main 模块化 LaTeX 论文成稿）**：按 GLES/VERPO 模块化工程结构与 `bestpaper-writing` 规范完成双栏 ACL 审稿版论文工程（[paper/main.tex](paper/main.tex) · [paper/report.md](paper/report.md)）。`[verified: paper/main.pdf、paper/report.md]`
- ✅ **Stage 8（审稿意见驱动补充实验、跨家族 7B 外部复现、官方双栏精修 v3.1 与四轮盲审闭环）**：累计完成 **34 项真实 GPU 运行**（在前 29 项基础上新增非 Qwen 7B 四阶段同底座 `OLMo-2-1124-7B` 的 5 项 A100 GPU 运行：四阶段 `MMLU-570`/`ScienceQA-560`+`rot1` 校准退化与 $T^\star$、竞赛 `MATH-200` $K=8$ `DPO vs. RLVR` 偏置分解/同算力一致率/匿名验答、三锚点 `RLVR→Base/SFT/DPO` 因果分层权重合并，以及全部 6 个 `Main-512` 检查点的两层非线性 GELU MLP 探针与非线性边界泄漏审计）；重构为「两层主张 + RQ1–RQ4」叙事与官方 ACL 双栏成稿，并在 **P-Accept v4** 标准协议盲审中跃升至 **Strong Accept**（全六维含 Novelty 均列 `#1.00/11`、双向成对全胜，见 [Stage 8 总报告](experiment_result/stages/stage8_revision_experiments.md) · [最终盲审报告](paper/p_accept_report.pdf)）。`[verified: experiment_result/stages/stage8_revision_experiments.md、paper/p_accept_report.pdf]`
- ✅ **Stage 9（五类后置纠偏范式与可解释性机理受控审计）**：在严格不相交的 600 题 `MathCAMPS` 训练池上完成配对 `5B` 与 `1.3B`（`LL-5B` / `Unf-5B` 全 10 阶段、`LL-1.3B` / `Unf-1.3B` 全 7 阶段）五类代表性后置纠偏范式（提示与零训练激活引导、`R-Tuning`、`Calibration-Tuning`、`Unwavering-FQ` 普通/认知 DPO、`RLCR` 强化学习）的受控预训练审计，并补齐 `LL-5B Chatty`（GRPO 前 SFT）追问基线、配对 5B 纠偏后 $2\times 2$ 评价者偏置分解、`Inside-Out` 隐性知识过拒审计、配对 5B 纠偏后两层 GELU MLP 探针、Arditi 中后层因果方向手术（`L22 + L33`）及非 Qwen 7B `OLMo-2 (DPO/RLVR)` 追问与引导外部对照（见 [Stage 9 报告](experiment_result/stages/stage9_mitigation_audit.md) · [stage9_mitigation_summary.json](experiment_result/stages/stage9_mitigation_summary.json)）。`[verified: experiment_result/stages/stage9_mitigation_audit.md、experiment_result/stages/stage9_mitigation_summary.json]`
- ✅ **Stage 10（轻量级置信度表达 `Trace-1×`/`Trace+k-Check`、ARR 审稿三项全量 A100 升级与 ACL 终稿 v8.0）**：提出并系统评测零权重修改、无需隐状态的轻量级置信度表达（`Trace-1×` 与单调 3 标量 `Trace+1-Check`/`Trace+2-Check`，并补齐 Platt 校准后 `Con@16` 公平基线，见 [dualgate_mitigation_summary.json](experiment_result/stages/dualgate_mitigation_summary.json)）；针对 ARR 审稿全部关键追问，在 A100 上完成三项全量补充实验——全量 `Main-512` 5B 256-token CoT 验答（[ctrl-cot-verify-grpo-5b-main512](experiment_result/audit/ctrl-cot-verify-grpo-5b-main512/report/summary.json)）、全量 `Main-512` 5B 纯 Base 两样本 CoT（[audit-base-cot-main512-5b-75c3da983d91](experiment_result/audit/audit-base-cot-main512-5b-75c3da983d91/report/summary.json)）以及配对 5B `RLCR Warm-KL`/`Warm-Mild` 奖励与 KL 敏感度消融、11 阶段 `cross_2x2` 与 9 检查点非线性探针（[stage9_mitigation_summary.json](experiment_result/stages/stage9_mitigation_summary.json)）；同步完成三项正文精准修缮（首次出现行内定义 `verbal hijacking` 与 `Boundary-Gated (wb)`、严格区分零训练排序与 3 标量 Platt 校准、明示 `LL-5B ScienceQA` 上 $T^\star$ 的均匀底板压平效应），定稿 **v8.0**（全稿 27 页、严格 8.0 页正文含完整结论 + 8 图 + 6 复合表、第 9 页 `Limitations`、单行 Table 7/8 与均衡 Table 16/20、0 错误/0 警告/0 越界，见 [paper/main.pdf](paper/main.pdf) · [paper/report.md](paper/report.md) · [LittleLearner_Calib_ACL_Overleaf_v8.0.zip](LittleLearner_Calib_ACL_Overleaf_v8.0.zip)）。`[verified: experiment_result/stages/dualgate_mitigation_summary.json、experiment_result/stages/stage9_mitigation_summary.json、paper/main.pdf、paper/report.md]`

## 研究入口

|想了解什么|先读|
|---|---|
|什么发现值得投稿，如何排除其他解释|[研究优先级与竞争假设](experiment_plan/research_questions.md) · [最接近的论文和贡献边界](experiment_plan/related_work_and_novelty.md) `[opinion]`|
|哪些论文值得复查|[15 篇中文导读](references.md) · [BibTeX](references/papers.bib) `[verified: references.md 的论文标题与 references/papers.bib 的 15 个条目键]`|
|用什么数据、模型和对照|[实验矩阵](experiment_plan/experiment_matrix.md) · [数据构造](experiment_plan/dataset_construction.md) · [六个检查点](configs/models.yaml) `[verified: experiment_matrix.md「运行矩阵」]`|
|置信度究竟预测什么|[数学定义](experiment_plan/mathematical_formulation.md) · [九种答后方法与答前估计](experiment_plan/confidence_methods.md) `[verified: confidence_methods.md「各列怎么读」]`|
|如何解释结果|[统计协议](experiment_plan/statistical_analysis.md) · [报告与原始记录说明](experiment_result/README.md) `[verified: statistical_analysis.md「配对与可反驳的判断」]`|

**现有主检验**保留 5B 配对模型、开放题、答后百分比。比较两模型在课程内外的平均自报偏差变化，同时展示准确率差和自报差。该统计量无法单独回答哪一个模型在某道题上更可靠。`[verified: analysis/paired.py L29–72 的 paired_estimates]` `[opinion]`

**投稿补充实验（计划）**沿着四个问题推进。能力差变化时，答前预测是否跟上？同题一对一错时，答后分差能否识别谁对？两模型匿名交叉评分后，能否区分生成与验答？固定结论能否在普通模型和独立事实问答上复验？[运行矩阵与实现状态](experiment_plan/experiment_matrix.md)区分了能复用的记录和需要新增的推理。`[opinion]`

课程范围只是预训练暴露的近似指标。当前八年级样本只覆盖一元一次方程，不能据此推断模型逐题训练史或全部高年级能力。`[verified: LittleLearner §3.1.6、§3.3.2，数据 manifest 的 main.standards]` `[opinion]`

## 本机离线验证

在项目根目录执行。使用 Python 3.11 或 3.12 与 uv。首次安装依赖及获取数据需要联网，已有环境和原始数据时可以全程离线。默认环境不安装 Torch 和 Transformers。`[verified: pyproject.toml 的 requires-python、dependencies、gpu，data/mathcamps.py 的 _source]`

```bash
uv sync --locked --python 3.12
uv run --locked python scripts/prepare_data.py
uv run --locked python scripts/check_environment.py
uv run --locked python scripts/run_eval.py --config configs/smoke.yaml --simulate
uv run --locked python scripts/analyze.py --config configs/smoke.yaml --simulate
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked basedpyright
```

`--simulate` 必须在生成和分析两步同时使用。模拟器有意构造对错、拒答、越界百分比，读取题目的候选数值，没有调用模型。分析命令输出当前运行报告的绝对路径。`[verified: scripts/run_eval.py、scripts/analyze.py、runner.py 的 FixtureBackend 和 report]`

## 远程 Linux 单卡入口

将项目文件和 `uv.lock` 放在远程工作目录，排除 Windows 的 `.venv`。首次使用需要 uv、可用的 CUDA 驱动及支持 BF16 的设备。下面的命令会安装 GPU 依赖并实际读取权重。仅在准备运行真实模型时使用。`[verified: scripts/run_single_gpu.sh、scripts/check_environment.py 的 --gpu 分支]`

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_single_gpu.sh configs/smoke.yaml
```

先看开放题和自报有效率、选项概率、拒答与稳定错误。确认开发协议可用后，分别用 `configs/pilot.yaml` 和 `configs/main.yaml` 替换配置。入口每次只运行指定阶段，逐个装载模型。`[verified: scripts/run_single_gpu.sh、runner.run 的模型循环]` `[opinion]`

- **本地权重目录**。在上面的命令末尾添加 `--models-dir /data/models`。子目录取模型 ID 最后一段，例如 `littlelearner-0.6b-base` 和 `unfiltered-0.6b-base`。目录文件记录 SHA-256，本地路径的权重仍需与目标版本核对。`[verified: runner.local_snapshot、runner.run 的 sources]`
- **Hugging Face 缓存**。可设置 `HF_HOME`。已有目标快照且希望禁止模型下载时，加 `--local-files-only`。这不会阻止 uv 安装依赖或题库首次下载，完全离线时还需备齐两者。`[verified: scripts/run_single_gpu.sh 的运行顺序，inference/backend.py 的 kwargs]`
- **恢复**。相同配置、代码、原始题单、模型来源和设备下重复同一命令。运行按模型、题号、题型去重，保留中断时末行的原始字节。请勿让两个进程同时写同一个运行目录。`[verified: runner.read_results、runner.pending、study.load_study]` `[opinion]`
- **查看报告**。先看 `coverage.csv`，再看 `paired.csv` 中的自报与准确率分解、`metrics.csv` 中的共同有效题、`matched.csv` 中稳定答错组，最后阅读图表。`[opinion]`

## 当前边界

现有脚本读取六个 Base 检查点，答后只评价本模型生成的候选。当前报告没有逐题跨模型胜负分析、匿名交叉评分或外部模型结果。`[verified: configs/models.yaml L1–9，inference/__init__.py L121–143，analysis/__init__.py L64–66、L87–89]`

投稿计划保持 Training-free，不更新 LLM 权重，不拟合校准器。外部复验纳入论文计划。内部 Probe、Chatty/GRPO 变体与开放文本语义聚类留作后续独立研究。`[opinion]`
