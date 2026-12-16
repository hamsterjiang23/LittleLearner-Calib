# 置信度评测的统计协议

**主问题**是在同一批题上，受限模型跨越五年级时，自报把握与正确率之间的偏差是否比对照模型增加得更多。优先看开放题的答后百分比，用选择题和 P(True) 检查结论对题型和询问方式的敏感性。所有模型规模分别展示。`[opinion]`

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

## 结果使用边界

表格的 `simulated` 为真或图中带有 SIMULATED 标记时，只能用于验证流程。正式结论应附上冻结题单、模型版本、解码设置、解析覆盖和独立复验记录。`[opinion]`
