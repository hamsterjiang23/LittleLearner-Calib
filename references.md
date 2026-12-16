# 受控知识暴露与置信度研究文献

**先区分四件事**。课程允许接触某个概念、模型能够解题、模型反复给出同一答案、模型相信该答案正确，分别对应不同的观察或估计目标。项目要检验这些量何时分离。 `[opinion]`

[下载 BibTeX](references/papers.bib) · [题目构造与划分](experiment_plan/dataset_construction.md) · [研究问题](experiment_plan/research_questions.md)

下列引文按实验决策组织，标题后的短标识可直接在 BibTeX 中查找。每篇均标注来源，覆盖摘要、正文小节或表。 `[verified: references/papers.bib 各条目键]`

## 受控环境能支持什么结论

### [LittleLearner](https://arxiv.org/html/2608.13545v4) · Li 等，2026 · `li2026littlelearner`

作者用按美国 K–5 课程过滤的英语语料从头训练模型，与不做年级过滤的对照进行比较。数学成绩差距随年级逐渐扩大，课程顺序与模型擅长的顺序并不完全一致。论文把拒答、表达不确定性和幻觉列为后续可研究的问题。 `[verified: v4 §3.1、§3.3.2 Mathematical Reasoning、§5 Continual learning, interpretability, and calibration]`

原论文的 [MathCAMPS 规模对照](https://arxiv.org/html/2608.13545v4#S4.SS1) 中，0.6B 的 LittleLearner 在 K–5 范围内优于同规模 Unfiltered。规模增大时，两者在该范围内的表现趋近。 `[verified: v4 §4.1 Figure 7 后 “at the smallest size” 段落]`

**用于选模型。** 先在本项目的题单与解码协议下确认同规模模型的能力差。若两个课程范围中占优的模型不同，再看置信度排序能否同步反转。课程组别用作暴露条件，不能直接标成某道题的“见过 / 没见过”。 `[opinion]`

### [LLMs Show No Signs of Verbalized Individuated Metacognition](https://arxiv.org/abs/2605.24299v2) · Moran 与 Whiting，NeurIPS 2026 · `moran2026individuated`

作者在 22 个模型、六项基准上询问答前能力或撤去上下文后能否作答，均要求二元判断。[配对分析](https://arxiv.org/html/2605.24299v2#S3.SS2) 用 Kendall 的 τ-b 比较同题模型间的信心差和表现差。控制模型整体表现与信心基准率差异后，作者在该询问协议下未发现可靠的个体化元认知证据。 `[verified: v2 Abstract、Journal reference、§3 Table 1 后 elicitation protocol、§3.2 Figure 2]`

**用于检验谁答对。** 单列两个模型一对一错的题，分别报告哪一侧答对的题数，用答后百分比之差区分两种方向。答后能判断候选对错也可能来自验答能力，因此还要让两个模型独立评价同一批匿名候选。 `[opinion]`

### [From Next-Token to Mathematics](https://arxiv.org/abs/2407.00900v3) · Mishra、Poesia 与 Goodman，COLM 2025 · `mishra2025mathcamps`

MathCAMPS 将合成数学题关联到 Common Core 细分技能，用于分析预训练和指令微调期间的能力变化。[原始数据格式](https://github.com/gpoesia/mathcamps#readme) 区分独立题与依赖上下文的追问题。 `[verified: arXiv v3 Abstract 与 Journal reference，GitHub README problems/v1/mathcamps.json 字段说明]`

**用于选题。** 只取独立原题并参照 [LittleLearner 附录 C.2.1](https://arxiv.org/html/2608.13545v4#A3.SS2.SSS1) 过滤。四选一干扰项由本项目构造。按知识点报告结果并保留开放题对照，避免把选项帮助当成额外知识。 `[opinion]`

### [Do LLMs Know What They Have Seen?](https://arxiv.org/abs/2612.00380v1) · Lehmann，2026 · `lehmann2026seen`

作者先将 OLMo 的熟悉度报告与可检索的预训练文本对照，再控制虚构事实的陈述次数，保持名字提及及共现次数不变。模型能在自由问答中复述某些事实，但熟悉度评分仍难以区分暴露频率，先给选项也可能改变表现。 `[verified: Abstract，§1 Figure 1]`

**用于限定主张。** 这项研究操控具体事实出现次数。这里控制的是课程范围，主任务是评估答案正确性，不能据此重建逐条预训练历史。应分开报告选择题与开放题的表现。 `[opinion]`

## 怎样询问模型并公平比较

### [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221v4) · Kadavath 等，2022 · `kadavath2022know`

论文区分给定候选答案后估计其正确性的 P(True)，以及不展示答案时预测模型能否答对的 P(IK)。作者训练了后者，并报告新任务上的校准困难。 `[verified: Abstract 关于 P(True)、P(IK) 和新任务的三段]`

**用于区分预测目标。** 答后方法共用同一条答案及其对错标签。答前自报另开上下文，与独立重复采样的正确率比较，称为免训练的作答前估计，避免宣称复现经过训练的 P(IK)。 `[opinion]`

### [Just Ask for Calibration](https://aclanthology.org/2023.emnlp-main.330.pdf#page=3) · Tian 等，EMNLP 2023 · `tian2023just`

在部分经人类反馈微调的问答模型上，自报百分比的校准误差优于基于标签概率的估计。GPT-4 的 TriviaQA 对照显示，较低的 ECE 不保证更高的选择性准确率–覆盖率曲线面积。该表的 AUC 指后者。 `[verified: Table 2，TriviaQA 的 Label prob. 与 Verb. 1S top-1，Table 2 下方选择性准确率–覆盖率定义]`

**用于选择指标。** 本项目的对象是冻结的 Base。分别测试百分比和语言等级，并列报告概率校准、对错排序与拒答风险。不要把原表的 AUC 抄作 AUROC。 `[opinion]`

### [Can LLMs Express Their Uncertainty?](https://arxiv.org/abs/2306.13063v2) · Xiong 等，ICLR 2024 · `xiong2024uncertainty`

论文拆分提示、采样和聚合策略，在常识、算术等任务上比较黑盒方法的校准与错误检测。作者观察到自报过度自信，也指出没有一种方法在所有情形下持续领先。 `[verified: Abstract 后三段，Comments 的 ICLR 2024 录用说明]`

**用于比较预算。** 固定原回答，单次自评和多次采样分别累计生成量及模型调用次数，按任务和采样预算比较。 `[opinion]`

### [ADVICE: Answer-Dependent Verbalized Confidence Estimation](https://aclanthology.org/2026.acl-long.1098/) · Seo、Lim 与 Kim，ACL 2026 · `seo2026advice`

作者发现模型自报把握时可能很少利用自己给出的具体答案。他们用微调增强置信度对答案的依赖，并报告了校准改善。 `[verified: ACL Anthology 2026.acl-long.1098，Abstract 关于 answer-independence 和 fine-tuning 的段落]`

**用于设计交叉验答。** 冻结模型，在同一题干下逐次替换匿名候选，分别测量评分是否改变、变化方向是否有利于正确答案。仅有评分变化无法证明模型可以辨别正误。 `[opinion]`

### [Same Answer, Different Confidence](https://arxiv.org/abs/2605.27752v4) · Kim 与 Kang，2026 · `kim2026protocol`

在多个开放模型和问答数据集上，作者固定答案、自报值和正确性标签，仅改变读取 token 概率的上下文，观察到校准与排序的相对优劣都可能反转。 `[verified: v4 Abstract 关于固定量、指令与排名反转的段落]`

**用于记录取分协议。** 保存原回答的生成上下文及取分位置。原始生成概率与另一个提示下的候选再评分分别命名，不能跨提示混用。 `[opinion]`

### [Large Language Models Are Overconfident in Their Own Responses](https://aclanthology.org/2026.findings-acl.1570.pdf#page=5) · Sanz-Guerrero 等，ACL Findings 2026 · `sanzguerrero2026own`

作者对 MMLU 的各选项分别询问 P(True)、百分比与语言等级。同一候选写成用户提供或助手提供时，置信度可能不同。表中的评估对象还包括模型未选中的候选。 `[verified: §4、Table 2、Figure 3、§5 Table 3]`

**用于控制角色。** 主实验固定已生成答案的归属与模板。若后续比较 Chatty，再单独改变回答角色。逐选项评估与只评估模型所选答案的结果需分开解释。 `[opinion]`

## 怎样识别稳定错误和迁移失败

### [An Analysis of Training-Free Self-Reported Confidence in Language Models](https://arxiv.org/abs/2609.20541v1) · Meyer 等，2026 · `meyer2026trainingfree`

作者在两类模型的同一批 TriviaQA 题上比较随答案生成的自报百分比、答后 P(True) 和额外采样一致率。他们观察到部分错误得到所有额外样本的支持，固定答案后改写询问方式也会影响置信度。预印本的 Comments 仅标注 workshop。 `[verified: v1 Abstract 第 1–3 段、Comments]`

**用于判断自报的增量信息。** 将随答案生成的自报与本项目另开上下文的答后评价分开解释。先匹配重复率，再比较稳定答对与稳定答错的自报差异，复查改写提示后的方向。 `[opinion]`

### [Detecting hallucinations in large language models using semantic entropy](https://doi.org/10.1038/s41586-024-07421-0) · Farquhar 等，Nature 2024 · `farquhar2024semantic`

论文将意义相同的表达归为一类，用意义分布的不确定性识别输出不稳定的虚构回答。作者明确将目标限定于幻觉中的 confabulations。 `[verified: Nature Abstract 后三句与正文 Sotorasib 案例]`

**用于构造反例。** 数学题可以按精确有理数等价归并答案，本项目将其称作 Answer Entropy。稳定答错时，熵也可能低。开放文本的语义蕴含聚类留作扩展。 `[opinion]`

### [LLMs learn different forms of metacognition when trained to predict their own accuracy](https://arxiv.org/html/2609.33886v2#S3.SS2) · Yax 等，2026 · `yax2026metacognition`

作者训练选择题作答前的正确率预测器。靠近训练分布时预测更能追踪正确率，跨域时更可能追踪选项概率的集中程度。训练前为语言报告，训练后使用 QLoRA 和线性读出。 `[verified: §2.4、§3.1 对读出方式的说明、§3.2–3.3、Figure 2]`

**用于确定竞争假设。** 在答案一致性接近时比较稳定正确与稳定错误，在题目文本相同时比较两个模型的置信度差异。这里检验未经训练的答后报告，需要独立证据。 `[opinion]`

### [Confidence is Not Universal](https://proceedings.mlr.press/v306/jang26a.html) · Jang 等，ICML 2026 · `jang2026universal`

作者比较推理型与检索、复制型任务中的置信度监督，观察到跨任务族迁移受限，并尝试分开训练推理不确定性和证据定位不确定性。 `[verified: PMLR 306 Abstract 及论文页会议信息]`

**用于外部复验。** 数学上的规律先在独立题型复验，再向事实问答迁移。报告原始方法在不同任务上的变化，不把有监督校准的跨域结果等同于免训练结果。 `[opinion]`

### [Predicting Training Exposure and Response Reliability in a Small Language Model with a Two-Expert Architecture](https://arxiv.org/abs/2611.40760v2) · Suslov，2026 · `suslov2026exposure`

作者在合成传记上微调 Qwen3-0.6B，并训练辅助模块分别识别暴露状态和回答可靠性。混合暴露样本较难识别。该预印本标注为进行中的工作。 `[verified: v2 Abstract 和 Comments]`

**用于界定机制扩展。** 若后续训练探针，将知识暴露分类和答案可靠性预测设置为不同任务，控制模型身份和题目特征。可解码信号不能单独证明模型作答时使用了它。 `[opinion]`
