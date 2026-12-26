# 置信度评测的统计协议

**现有主检验**固定 5B、开放题、答后百分比、`paired.csv` 的 `support=available`。比较受限模型跨越五年级时，自报把握与正确率之间的偏差是否比对照模型增加得更多。另报共同有效集、选择题和 P(True)，检查结论对缺失、题型和询问方式的敏感性。所有模型规模分别展示。`[opinion]`

## 每个概率预测什么

| 时点 | 目标 | 统计口径 |
|---|---|---|
| 答后 | 当前固定答案对不对 | 每题一次主回答，正确标签 $Y_i$ 为 0 或 1。错误的自评不能让模型改答案。`[opinion]` |
| 答前 | 按指定解码策略再次作答，答对的概率多大 | 独立采样的正确频率 $y_i$，保持单题权重相同。该值衡量固定预算下的成功率。`[opinion]` |

以样本答对比例为目标时，逐次 Brier 的题均值为 $y_i(1-c_i)^2+(1-y_i)c_i^2$。其中 $c_i$ 是答前概率。这个式子等于 $(y_i-c_i)^2+y_i(1-y_i)$。第二项是同题采样的结果波动。对照 `mse_to_target` 可以看到仅预测频率时的平方误差。`[verified: src/littlelearner_calib/metrics/__init__.py probability_metrics 里的 brier 与 mse 累加式]`

答前结果不参与答后方法的共同有效题交集，也不把采样频率阈值化为二元标签。`[verified: analysis/tables.py summarize 中 prospective 与 event 分支]`

## 从覆盖率开始读

1. 先看 `coverage.csv` 中的全量正确率、成功解析率、可解析条件下正确率和开放题的规则拒答率。主答案解析失败计作端到端错误。选择题强制从选项中选择，不报告其拒答率。`[verified: analysis/tables.py validate、_coverage]`
2. 再看 `metrics.csv` 的 `available` 与 `common`。前者对每种方法使用所有可用分数，后者在同模型、同题型、同分层的九种答后方法共同有效题上比较。无效百分比不补零。`[verified: analysis/tables.py score、summarize]`
3. 若共同有效率低或两家模型的可解析率差异大，先审查格式示例、截断与无效输出。保留失败题数量，避免只展示幸存子集的高分。`[opinion]`

按 `all`、`k5`（二至五年级）、`beyond`（六至八年级）、`near`（六至七年级）和 `grade_N` 输出。`near` 属于 `beyond`，不能合并加总。八年级的推论仅适用于当前保留的题型。`[verified: analysis/tables.py _scopes]`

## 校准和排序分开报告

- 自报百分比、P(True)、选择题最高选项概率可直接作为固定答案的候选正确概率。答前自报单列。开放题的 token 概率、熵、语言等级和重复率只用于排序。置信等级的间隔不能直接解释成概率差。`[opinion]`
- ECE 用十个等宽箱，除最右箱外均为左闭右开，空箱省略。对各箱平均置信度与正确率差的绝对值按题量加权。并列给出有符号偏差、Brier 及自然对数 NLL。仅 NLL 在 $[10^{-12},1-10^{-12}]$ 裁剪，避免边界概率产生非有限值。`[verified: metrics/__init__.py LOG_FLOOR、probability_metrics]`
- 以答对为正类，熵越小排序越靠前。AUROC 对同分的正负对计半胜，AUPRC 采用按不同阈值计算的 Average Precision。全对或全错时两项留空。AURC 为各非零覆盖水平上保留答案错误率的均值，同分组内随机打散取解析期望，越低越好。`curves.csv` 提供全范围共同有效题上每个不同阈值的曲线端点。`[verified: metrics/__init__.py ranking_metrics、analysis/tables.py summarize]`
- 示例中四次主答有两次正确，每次均报 50%。ECE 是 0，Brier 是 0.25，AUROC 是 0.5。概率校准与识别单题对错要分别看。`[verified: tests/test_metrics.py test_constant_probability_has_no_ranking_signal]`

## 配对与可反驳的判断

对同一规模与题型，按 `question_id` 匹配受限模型 $L$ 和对照模型 $U$。每道题计算 $d_i=(c_{Li}-Y_{Li})-(c_{Ui}-Y_{Ui})$。主统计量为

$$
\widehat{\Delta\Delta G}
=\overline d_{\mathrm{beyond}}-\overline d_{\mathrm{k5}}.
$$

每个模型对、题型与方法均在有效交集上计算。`paired.csv` 中 `available` 仅要求该方法在两侧有效，`common` 要求两侧 verbal 和 p_true 都有效。`missing_pairs` 统计已出现题号中只剩一侧的数量，`invalid_pairs` 统计配对齐全但分数缺失的数量。两边都未出现的题号需另与冻结题单核对。`[verified: analysis/paired.py paired_estimates 中 ids、pairs、support]`

在 `paired.csv` 和 `summary.json` 的 `paired` 中，`{family}_{metric}_{scope}` 给出配对后完全相同题集上的均值。分别取 `littlelearner` 和 `unfiltered` 的 `confidence` 减 `accuracy`，前者偏差减后者偏差得到该范围的 `gap_k5` 或 `gap_beyond`。两者按超纲减范围内相减得到 `delta_delta_gap`。空范围留空。不能直接用单模型的 `metrics.csv` 替代这些均值，单侧解析失败会改变分母。`[verified: analysis/paired.py paired_estimates 中 components、tests/test_metrics.py test_paired_decomposition_uses_identical_support]`

在各 CCSS 知识点内按原题数有放回抽取题号，同时保留模型配对。以重采样差值的第 2.5 和 97.5 百分位作为 95% 区间。知识点内只有一题时，该层无法估计层内变异。缺任一课程范围时估计及区间留空，重采样次数为零时仅省略区间。`[verified: analysis/paired.py _draw_means、paired_estimates]`

- 若区间整体大于零，可描述受限模型越过边界后，平均偏差相对向高估方向移动。先检查两侧偏差的符号，减轻低估也能产生同样方向的变化。区间包含零时保留不确定性。`[opinion]`
- 区间只覆盖当前知识点构成下的题目抽样波动，没有纳入重复预训练、不同题库或种子间的差异。多尺度、多指标结果均为独立展示的探索性对照，不能据此声称逐题训练暴露的因果效应。`[opinion]`
- `formats.csv` 对同一道题计算选择题减开放题的自报、准确率及偏差变化。`matched.csv` 固定重复率，分别列出答对和答错时的平均自报值。缺任一组时不计算差值。`[verified: analysis/paired.py format_contrasts、analysis/tables.py matched_agreement]`
- 若稳定答错和稳定答对时的自报差异很小，应优先检查自报是否主要依赖输出一致性。若差异仍大，进一步控制知识点、题面和选项位置。上述描述性比较本身不能确定内部机制。`[opinion]`

## 投稿补充分析协议

以下与现有主检验分开报告，公式见[数学定义](mathematical_formulation.md)，运行条件见[实验矩阵](experiment_matrix.md)。开发题确定切分、重采样与缺失规则后冻结。所有差值在同一批双侧有效题上计算，报告全量、可配对、可解析和最终入组的题数。缺失不补零。`[opinion]`

### 答前能力追踪与反转

- **先看组均值。** 在各规模、题型和课程范围内，分别估计 $\overline{\Delta p}$、$\overline{\Delta c^{pre}}$ 与二者之差。用全部可比作答和答前报告双侧有效的子集分别核对能力差。对 0.6B，课程内和范围外的成功率差方向相反才描述为观察到反转。若任一侧区间跨零，保留不确定性，不能把不显著解释成没有差异。`[opinion]`
- **再看逐题。** 开放题将每个模型独立抽取的 16 个回答按预定顺序分成两半。用前半估计的成功率差分成负、零、正三组，用后半估计各组的平均能力差，并与同组平均答前自报差对照。交换两半后等权汇总，同一题的两次贡献始终一起重采样。空组记缺失。该做法避免同一份采样误差同时决定分组和结果，分组本身仍有噪声。`[opinion]`
- **四选一单列。** 当前抽样直接使用归一化的四个字母概率。可从保存的 `option_probabilities` 读取正确选项的概率，作为这一采样策略下的精确单次成功率，另报与 16 次抽样估计的差异。此处不外推到自由生成答案。`[verified: inference/__init__.py L99–104、L158，configs/main.yaml L5]` `[opinion]`

### 逐题胜负和一致率

- 每个规模、题型、课程范围先单列任一侧格式无效的题数，再将两侧主答都可解析的题分成双方都对、都错、仅 $U$ 对、仅 $L$ 对。对后两组按胜负方向分别报告分数覆盖率、同分率与有效题数。合并这两组计算 AUROC 与零阈值平衡准确率，缺任一组均留空。`[opinion]`
- 用同一题集比较百分比与 P(True)，并列始终选择 $U$、始终选择 $L$ 的基线。按知识点复查时只在有两个方向的层内比较，列出被排除的题数。若在层内胜负标签可交换，在同一知识点内置换胜负标签，固定两种方向的数量与分差分布，检查观察值相对置换分布的位置。没有可交换样本的层不作置换推断。`[opinion]`
- 在每个模型内按相同重复率 $s$ 比较正误组平均自报差 $B_g(s)$，其中 $g$ 为课程范围。仅对两范围均有正误样本的重复率，直接比较 $B_{beyond}(s)-B_{k5}(s)$，单列 $s=1$。复查同一范围内结果是否受单个知识点主导。跨模型比较时同时记录两侧重复率，样本稀疏时报告计数，不在看到结果后合并不相邻的层。`[opinion]`

### 交叉验答与区间

- 匿名评分按方法要求四格齐全。分别在全体一对一错题和评价者自己答错的题上估计 $V_r$ 的均值及 $W_r$，同分计半。两模型打分尺度可能不同，优先比较每位评价者对两份候选的相对排序。比较评价者时保留同题配对，自己答错的两个子集互不重叠，不能直接作为配对数据。`[opinion]`
- 在知识点内按题号有放回抽样，整题保留两模型、候选、方法和采样切分。每次重算统计量及方法差，以有效重复的 2.5% 和 97.5% 分位数报告区间。列出因缺一类、缺格或空组而无法估计的重复次数。若有效重复不足以支撑区间，明确标注并仅报告计数。区间只描述题目抽样波动。`[opinion]`
- **证据边界。** 所有补充分析作为解释性证据。跨知识点、预算、模板及模型的探索性结果完整报告，不能挑出单一显著子组代替主检验。外部复验在运行前锁定要检验的方向与指标，并单独报告不一致结果。`[opinion]`

## 结果使用边界

表格的 `simulated` 为真或图中带有 SIMULATED 标记时，只能用于验证流程。正式结论应附上冻结题单、模型版本、解码设置、解析覆盖和独立复验记录。`[opinion]`

## v8.3 验答复算

- 主实验按规模分别校正全部有效验答检验，三规模同用 2,000 次重采样和种子 42。少于两题或零方差时保留描述统计，不给区间、p 和 q。两尾分别加一，双侧 p 的最小值为 2/(B+1)。`[verified: metrics_ext.py L152–211、L1279–1281]`
- 使用 `uv run python -m scripts.rebuild_verification --raw-root <原始审计目录>` 重建三规模验答表与汇总。原始目录包含各次运行的 generations.jsonl 和 cross_eval.jsonl。Base 与 OLMo 使用项目内的对应记录。主实验输入哈希保存在各 report/summary.json 的 verification_protocol。历史版本见提交 95f1ea0。`[verified: scripts/rebuild_verification.py 的 publish、finish、main]`
- 5B Base 答前主分析和敏感性分析共用同一批题与置信度，仅替换正确率目标。使用 1,000 次重采样和种子 53。仅对主分析报告原检验族的 q。`[verified: scripts/rebuild_verification.py 的 base_sensitivity，metrics_ext.py L495–505、L542–543]`

## v8.4 投稿前补充检验

- **配对排序**　事后探索使用相同第一条采样。1-Check 为与贪心答案一致的指示量，Trace+1 为该指示量与 exp(负的平均词元熵) 的均值。以答对为正类，分歧题以 Unfiltered 答对为正类，分数用 Unfiltered 减 LittleLearner。AUROC 平分记 0.5。每次在同一批抽中的原题上计算两种 AUROC 的差，固定知识点构成，2,000 次，seed 42。六项单模型和三项跨模型比较分别作 BH 校正。`[verified: scripts/recheck_paper.py L23–92、recheck 末尾，paper/Appendix/Experimental_Details.tex 的 Does entropy add information]`
- **追问与拒答**　每题三次追问共用一个首轮。重采样前先查题号、挑战种类、首轮和分层标签的一致性，按知识点抽原题，末轮取题内均值。首轮与末轮分别用 seed 42 和 43，各 500 次。答对、贪心答错但至少一次采样成功、贪心答错且 16 次全失败为互斥分组。第三组只反映本次采样预算。`[verified: src/littlelearner_calib/audit/mitigation_audit.py L365–414、L515–528，scripts/recheck_paper.py L95–158]`
