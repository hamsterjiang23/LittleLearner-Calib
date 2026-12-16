# 已有工作覆盖了什么，实验还需要证明什么

**候选贡献**是用配对预训练条件检查置信度能否追踪模型能力差，同时固定题干、控制回答形式，并用相同一致率下的稳定错误检验解释。是否存在稳定、跨模型的规律仍然未知。`[opinion]`

|最接近的实证|已报告的证据|本项目如何区分|
|---|---|---|
|[LittleLearner](https://arxiv.org/html/2608.13545v4#S5)|作者给出了课程过滤与配对模型，将校准、拒答等列入后续方向。`[verified: §3、§4、§5]`|同一问题比较受限与未过滤模型的实际表现和自报，显式检查二者之差。`[opinion]`|
|[Do LLMs Know What They Have Seen?](https://arxiv.org/abs/2612.00380)|控制事实陈述次数可改变自由回忆，熟悉感与回忆能力并不总是同步。`[verified: Abstract 的 fictional facts 对照]`|本项目只控制课程范围，询问给定答案是否正确，不能从百分比识别具体事实的训练次数。`[opinion]`|
|[Yax 等](https://arxiv.org/html/2609.33886#S3.SS2)|在训练的答前读出中，接近训练任务与远离训练任务时，预测追踪的信号可能不同。`[verified: §2.4、§3.1–3.3]`|主实验冻结参数、测答后百分比，在同题开放作答和四选一之间复验。`[opinion]`|
|[Tian 等](https://aclanthology.org/2023.emnlp-main.330/) 与 [Xiong 等](https://arxiv.org/abs/2306.13063)|部分 RLHF 模型的语言报告校准优于条件概率，更广的比较中没有单一方法总是领先。`[verified: Tian Table 2，Xiong Abstract]`|把模型的课程暴露、评分事件、推理成本和覆盖率一起报告，不能把其中一个模型上的赢家写成通用最佳方法。`[opinion]`|
|[Same Answer, Different Confidence](https://arxiv.org/abs/2605.27752) 与 [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.1570.pdf#page=5)|读取概率时的上下文和候选答案归属都可能改变置信度。`[verified: 2605.27752 Abstract，ACL Findings Table 2–3]`|原始概率从生成上下文取得，各自评方法共享同一答案，使用独立调用和固定角色。`[opinion]`|
|[Semantic Entropy](https://www.nature.com/articles/s41586-024-07421-0)|目标是识别生成不稳定的虚构回答，作者明确指出系统性错误的局限。`[verified: 正文 “systematically bad” 段落]`|通过数学等价类避免外部判定器误差，专门看重复率很高却答错的题。`[opinion]`|

## 什么结果值得写进主文

1. **课程范围的作用。** 首先确认两种模型的正确率确实出现差异。对同题配对的置信度偏差，分解其准确率项和报告项。若二者同步，忠实报告本身也是有价值的结果。`[opinion]`
2. **自报的增量信息。** 在已知回答重复率时，自报能否进一步区分正确和错误？先检验固定重复率的均值差，再跨知识点、规模和题型复验。避免把分层统计解释为模型在内部执行了某种算法。`[opinion]`
3. **跨模型有效性。** 将在受控环境中确定的关系固定下来，再到普通模型上验证。若关系发生反转，报告条件依赖。用普通模型的结果反推它必然接触过某道题，超出了研究证据。`[opinion]`

[逐篇导读及引用键](../references.md) · [实验矩阵](experiment_matrix.md) · [统计协议](statistical_analysis.md)
