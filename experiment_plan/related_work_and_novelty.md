# ACL Main 投稿定位与证据要求

**工作题目**　*Does Confidence Track Knowledge? Evaluating Language Models under Controlled Pretraining Exposure*。`[opinion]`

**投稿判断**　值得以 ACL Main 为目标开展免训练实证研究。若只比较九种方法、报告超纲准确率下降和平均过度自信，贡献更接近一次受控环境下的评测，适合按 Findings 的可靠性和可复现性要求打磨。冲击 Main 最有价值的证据，是在同题对照中解释模型什么时候能识别自身能力差异，什么时候给定答案后的验答表现会掩盖这种差异。此处是研究判断，真实推理尚待开展。`[opinion]` `[verified: ../experiment_result/README.md「初始化验收」]`

[ARR 评审表](https://aclrollingreview.org/reviewform)把有洞察力的实证发现列为可发表的优点。评审对 Findings 侧重研究可靠性和可复现性，推荐主会还可考虑新颖性与影响。保持参数冻结符合本项目要观察现有模型能力的目的。`[verified: ARR Review Form，Summary of Strengths、Excitement、Overall Assessment 中 Main vs Findings]` `[opinion]`

## 论文要解决的歧义

一道题上两个模型都给出很高的把握，可能是它们都觉得题目容易，也可能是它们都反复生成同一个答案。选择同架构、不同预训练范围的模型后，先检验哪一方确实更可能成功，再看两者的信心差是否跟着变化。若答后判断明显优于答前，还要问任一模型看见候选后能否做出同样的判断。只有逐项检查这些解释，才知道置信度能为选择模型或请求复核提供什么信息。`[opinion]`

## 已有工作与本项目的差异

|最接近的实证|已报告的证据|本项目如何区分|
|---|---|---|
|[LittleLearner](https://arxiv.org/html/2608.13545v4#S5)|作者给出了课程过滤与配对模型，将校准、拒答等列入后续方向。`[verified: §3、§4、§5]`|同一问题比较受限与未过滤模型的实际表现和自报，显式检查二者之差。`[opinion]`|
|[Moran 与 Whiting，NeurIPS 2026](https://arxiv.org/html/2605.24299v2#S3.SS2)|已比较同题模型间信心差与表现差。二元答前和撤去上下文的反事实判断中，控制基准率后未见可靠的个体化信号。`[verified: v2 Abstract、§3 Table 1 后、§3.2 Figure 2]`|这是最直接的对照。先测课程差异对应的答前成功概率，再看固定答案后的数值评分能否区分两个胜负方向。预测事件不同，不能把答后阳性直接写成反驳其答前结论。`[opinion]`|
|[ADVICE，ACL 2026](https://aclanthology.org/2026.acl-long.1098/)|把置信度对具体答案依赖不足视为过度自信的来源之一，用微调增强答案依赖。`[verified: Abstract，answer-independence 与 fine-tuning]`|固定评价者和题干，分别给出两模型的匿名候选。检查换答案是否改变分数、分数变化是否朝向正确答案，以及自己作答失败时是否仍能验答。`[opinion]`|
|[Meyer 等](https://arxiv.org/abs/2609.20541v1)|已比较免训练百分比、P(True) 和一致率，并观察到全票支持错误答案的情况。`[verified: v1 Abstract 第 1–3 段]`|将稳定错误作为检验条件，比较课程范围内外在同一致率下自报的增量信息，控制同题提示变化。`[opinion]`|
|[Do LLMs Know What They Have Seen?](https://arxiv.org/abs/2612.00380)|控制事实陈述次数可改变自由回忆，熟悉感与回忆能力并不总是同步。`[verified: Abstract 的 fictional facts 对照]`|本项目只控制课程范围，询问给定答案是否正确，不能从百分比识别具体事实的训练次数。`[opinion]`|
|[Yax 等](https://arxiv.org/html/2609.33886v2#S3.SS2)|受训答前读出在接近训练任务时更能追踪正确率，跨域时更可能追踪输出一致性。`[verified: §2.4、§3.1–3.3]`|用未经置信度训练的冻结模型，观察预训练课程内外的答前与答后信号。预训练范围和校准训练的任务分布需要分别解释。`[opinion]`|
|[Tian 等](https://aclanthology.org/2023.emnlp-main.330/) 与 [Xiong 等](https://arxiv.org/abs/2306.13063)|部分 RLHF 模型的语言报告校准优于条件概率，更广的比较中没有单一方法总是领先。`[verified: Tian Table 2，Xiong Abstract]`|把模型的课程暴露、评分事件、推理成本和覆盖率一起报告，不能把其中一个模型上的赢家写成通用最佳方法。`[opinion]`|
|[Same Answer, Different Confidence](https://arxiv.org/abs/2605.27752) 与 [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.1570.pdf#page=5)|读取概率时的上下文和候选答案归属都可能改变置信度。`[verified: 2605.27752 Abstract，ACL Findings Table 2–3]`|原始概率从生成上下文取得，各自评方法共享同一答案，使用独立调用和固定角色。`[opinion]`|
|[Semantic Entropy](https://www.nature.com/articles/s41586-024-07421-0)|目标是识别生成不稳定的虚构回答，作者明确指出系统性错误的局限。`[verified: 正文 “systematically bad” 段落]`|通过数学等价类避免外部判定器误差，专门看重复率很高却答错的题。`[opinion]`|

## 哪些观察能够支持更强的结论

以下均为可能结果。先固定检验和报告范围，再决定数据能支持哪一层主张。`[opinion]`

|若观察到|还需检查|可支持的主张|
|---|---|---|
|跨范围平均偏差变化，或某方法排名变化|展示同题自报与正确率分解、失败率、预算和题型|给出具体任务下的使用建议。单个排名不足以判断模型如何估计能力。`[opinion]`|
|总体校准看似良好，但两模型在不同课程组的能力优势反转，信心排序保持原样|逐题胜负方向、固定偏好基线、同知识点内差异和区间宽度|群体校准与逐题选对模型可以分离。若同步反转，也应报告追踪成立的条件。`[opinion]`|
|自报在课程内能区分同样稳定的正误答案，在课程外区分度降低|直接估计两组区分度的差，复查相同一致率、题型、覆盖率和提示变化|描述正确性信息在什么条件下减弱。不能仅凭相关性认定模型内部在计算一致率。`[opinion]`|
|模型独立作答失败，却能在匿名评分时给正确候选更高分|核对两类胜负、候选表面形式、P(True) 和重复作答成功率|描述独立生成、给定候选验答和百分比表达的不同限制。不能把给定答案的识别能力等同于自主生成能力。`[opinion]`|

**外推范围**　普通模型复验先保持数学题不变，再固定模型换独立事实问答。若只有一个检查点或题型支持规律，收窄论文主张。外部模型的训练史未知，不能用复验结果倒推每条训练数据。`[opinion]`

## 备选标题随证据选择

- *Do Language Models Know Their Own Knowledge Boundaries?* 适用于答前与逐题能力追踪证据充分的情形。`[opinion]`
- *What Does Verbalized Confidence Actually Measure? A Controlled Study of Knowledge, Correctness, and Consistency* 适用于自报增量信息成为核心发现的情形。`[opinion]`
- *Knowing, Solving, and Verifying: Disentangling the Knowledge Boundaries of Language Models* 适用于生成与验答的差异跨模型复现的情形。`[opinion]`

[逐篇导读及引用键](../references.md) · [实验矩阵](experiment_matrix.md) · [统计协议](statistical_analysis.md)
