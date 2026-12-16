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

比较 $S$ 固定时正误组的平均自报。$S$ 和 $\hat p$ 共用样本，禁止将二者的相关性当作独立证据。若后续回归需要同时估计两者，另用独立采样或交叉切分。答后匹配分析以固定主答案 $Y$ 为结果。`[opinion]`

## 投稿补充分析的数学定义（待实现）

### 答前能否追踪相对成功率

固定题型，同一题 $x$ 上比较两模型的单次采样成功概率和答前百分比。下列差都按 $U-L$ 计算。与前文 $d_i$ 对照时，注意 $d_i$ 的方向为两模型的正确性差减去自报差。`[opinion]`

$$
\Delta p(x)=p_U(x)-p_L(x),\qquad
\Delta c^{pre}(x)=c_U^{pre}(x)-c_L^{pre}(x).
$$

若两模型都能逐题准确预测成功率，则 $\Delta c^{pre}=\Delta p$。反向不成立，两侧相同的加性误差会抵消。画 $\mathbb E[\Delta c^{pre}\mid \Delta p]$ 的分组近似，检查两者是否同向，并分别检查两模型的绝对校准。按带噪的 $\widehat{\Delta p}$ 分组会混入采样误差，切分方案见[统计协议](statistical_analysis.md)。`[opinion]`

### 答后能否区分谁答对

保留双方主答可解析、两侧分数有效且 $Y_U+Y_L=1$ 的题。以 $Z=Y_U$ 标记胜负方向，$Z=1$ 表示仅 $U$ 答对，$Z=0$ 表示仅 $L$ 答对。令 $D=c_U^{post}-c_L^{post}$，$D^+$ 和 $D^-$ 分别从两组中独立抽取一个差值。定义 $h(t)=\mathbf1[t>0]+\tfrac12\mathbf1[t=0]$。`[opinion]`

$$
\mathrm{AUROC}=\mathbb E[h(D^+-D^-)],\qquad
\mathrm{BA}_0=\tfrac12\big(\mathbb E[h(D^+)]+\mathbb E[h(-D^-)]\big).
$$

AUROC 衡量按差值排序能否分开两组。零阈值平衡准确率 $\mathrm{BA}_0$ 直接检验选较自信的一方是否有用，两个方向等权。例如仅 $U$ 对时 $D=0.3$，仅 $L$ 对时 $D=0.1$，排序完全正确，按正负选模型却总选 $U$，两指标分别为 1 和 0.5。若 $D$ 为常数，两者均为 0.5。只有一种胜负方向时两者均无法估计。以上是公式示例。`[opinion]`

### 谁在评价哪份答案

固定题目，令 $a_g$ 为生成者 $g$ 给出的原答案，$C_{rg}=C_r(x,a_g)$ 为评价者 $r$ 在不知道来源时给它的分数。$r,g\in\{L,U\}$，百分比与 P(True) 分开计算。对一对一错题，令 $g_+$、$g_-$ 分别代表答对和答错的生成者。`[opinion]`

$$
V_r=C_{r g_+}-C_{r g_-},\qquad
W_r=\mathbb E[h(V_r)].
$$

$V_r$ 比较同一评价者对正确和错误候选的打分。报告平均差与胜率 $W_r$，另看 $Y_r=0$ 时的条件胜率。若答错方给正确候选更高分，说明在这批候选中它能辨别正误。一次生成失败不足以证明模型无法独立解题，须同时报告独立重复作答的成功率。`[opinion]`

只有四格使用完全相同的评分协议时，才能将自评分差 $D=C_{UU}-C_{LL}$ 按下式分解。展开相加时交叉项抵消。`[opinion]`

$$
D=\underbrace{\tfrac12[(C_{UU}-C_{UL})+(C_{LU}-C_{LL})]}_{\text{candidate difference}}
 +\underbrace{\tfrac12[(C_{UU}-C_{LU})+(C_{UL}-C_{LL})]}_{\text{rater difference}}.
$$

第一项是在两位评价者上取平均的候选差，第二项是在两份候选上取平均的评价者打分差。候选差始终按 $U-L$ 定向，辨别正误用 $V_r$。该恒等式不能识别内部机制或训练暴露的因果效应。`[opinion]`

## 如何解释方法比较

若一个方法在一半样本正确时对每题都报告 0.5，它可以有零分箱校准误差，同时 AUROC 为 0.5。需要同时看概率质量、排序、选择性风险和覆盖率。原始熵和对数似然只参与排序。拟合任何概率映射都必须另设校准划分，单列为轻量拟合结果。`[opinion]`

[评分定义和边界条件](statistical_analysis.md) · [估计方法](confidence_methods.md)
