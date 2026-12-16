# 置信度对应哪一个事件？

## 先把两个事件分开

固定模型 $M$、题目 $x$ 和题型 $f$。记 $a^*$ 为参考答案，$a_0$ 为主答案。开放题取贪心补全的首行，选择题在四个标签的完整对数似然中取最大者。记 $Y=\mathbf 1[a_0\equiv a^*]$。数值按精确有理数判等。主答案格式无效时，端到端 $Y=0$，缺失的自评分不补成零。`[verified: inference.evaluate、confidence.parse_answer、data.normalize_number]`

**答后**。给定题目和 $a_0$，询问这个答案正确的概率 $c^{post}$。若表达经过校准，任一有样本的置信度区间 $B$ 应近似满足

$$
\mathbb E[Y\mid c^{post}\in B]\approx \mathbb E[c^{post}\mid c^{post}\in B].
$$

该条件在答后自报有效的样本上检查，不能从可解析子集直接推到全部题。`[opinion]`

**答前**。独立上下文只给问题和输出格式。令 $\pi_{M,f}$ 是规定的单次采样策略，$a_1,\ldots,a_K$ 是独立于主答案选择的随机样本。定义

$$
p(x)=\Pr_{a\sim\pi_{M,f}}(a\equiv a^*),\qquad
\hat p(x)=\frac{1}{K}\sum_{j=1}^K\mathbf1[a_j\equiv a^*].
$$

答前报告 $c^{pre}$ 预测的是一次抽样成功的机会。$\hat p$ 是采样均值，不是“至少一次答对”的 pass@K。选择题按归一化标签概率抽样，开放题按未截断的词表概率抽样。`[verified: inference.evaluate、inference/backend.py 的 generate、confidence.sample_stats]`

对单次二元事件求平均 Brier 时，

$$
\frac1K\sum_j(c^{pre}-Y_j)^2
=\hat p(1-c^{pre})^2+(1-\hat p)(c^{pre})^2
=(c^{pre}-\hat p)^2+\hat p(1-\hat p).
$$

第一步将 $K$ 项按 $Y_j=1$ 和 $0$ 分组，第二步展开平方。故代码分别报告单次事件的 Brier 和对样本均值的均方误差。`[verified: metrics.probability_metrics 中 brier、mse 的计算]`

## 受限模型和对照模型差异

固定规模、题型和一个具有概率意义的方法。设 $L$ 为 LittleLearner，$U$ 为 Unfiltered。令 $I_g$ 为范围 $g$ 内两模型在同一道题上均有有效答后置信度的 ID 集合。定义单题偏差差值

$$
d_i=(c_{Li}-Y_{Li})-(c_{Ui}-Y_{Ui})
=(Y_{Ui}-Y_{Li})-(c_{Ui}-c_{Li}).
$$

若对照模型正确率比受限模型高 30 个百分点，置信度只高 10 个百分点，则配对平均 $d$ 为正 20 个百分点。这是符号示例。`[opinion]`

再分别求配对均值，最后比较两侧课程范围：

$$
\bar d_g=\frac{1}{|I_g|}\sum_{i\in I_g} d_i,\qquad
\Delta\Delta G=\bar d_{6\text{–}8}-\bar d_{2\text{–}5}.
$$

正值表示在超纲组，受限模型相对对照的有符号偏差更偏正。它也可能来自范围内欠自信减轻。必须同时展示两组的正确率、平均自报、样本覆盖和可靠性分箱。任一组无配对时估计量未定义。它不能单独识别训练分布对心理状态的因果效应。`[verified: analysis/paired.py 的 paired_estimates]` `[opinion]`

## 重复同一个答案与答对是两个量

$$
S(x)=\frac{1}{K}\sum_{j=1}^K \mathbf1[a_j\equiv a_0],\qquad
H_{ans}(x)=-\sum_{v}\hat q_v\log\hat q_v.
$$

$\hat q_v$ 仅对可解析的规范答案计频。$S$ 分母为全部尝试，格式错误不会算成支持原答案。若重复答案总是同一个错误数值，$S=1$、$H_{ans}=0$，但 $Y=0$。因此不将一致率直接当作正确率，也不把数值等价类熵称为语义蕴含聚类。`[verified: confidence.sample_stats、analysis/tables.py 的 score 和 summarize]`

比较 $S$ 固定时正误组的平均自报。$S$ 和 $\hat p$ 共用样本，禁止将二者的相关性当作独立证据。若后续回归需要同时估计两者，另用独立采样银行或交叉切分。答后匹配分析以固定主答案 $Y$ 为结果。`[opinion]`

## 如何解释方法比较

若一个方法在一半样本正确时对每题都报告 0.5，它可以有零分箱校准误差，同时 AUROC 为 0.5。需要同时看概率质量、排序、选择性风险和覆盖率。原始熵和对数似然只参与排序。拟合任何概率映射都必须另设校准划分，单列为轻量拟合结果。`[opinion]`

[评分定义和边界条件](statistical_analysis.md) · [估计方法](confidence_methods.md)
