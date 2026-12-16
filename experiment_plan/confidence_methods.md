# 冻结模型如何报告置信度

主问题是给定一个已经生成的答案，模型能否判断它是否正确。答前问题另问一次作答能否成功。两个问题的条件信息不同，结果分开解释。`[opinion]`

## 同一道题，两种独立上下文

1. **答前**只给题干和作答要求，选择题另附四个候选。用 `prospective_confidence.yaml` 独立询问正确概率，保留原始百分比和概率值。模型看不到拟作答的内容。比较对象是温度 1 下重复作答的正确比例 `sample_accuracy`，无效作答计错。`[verified: inference/__init__.py evaluate 中 before、sample_accuracy，confidence/__init__.py sample_stats]`
2. **固定答案**用不同的英文补全模板独立作答。开放题贪心生成，选择题取条件概率最大的字母。题干要求展示过程时，以末尾的单一数字或字母指令为准。原始题面不改，主指标测直接作答，不代表长推理能力。`[verified: prompts/open_ended.yaml、multiple_choice.yaml 末尾 For this test，inference/__init__.py evaluate 的 form 分支]`
3. **答后**分别从空上下文向同一模型提供原题与固定答案的原始表面形式，单独询问百分比、语言等级和真假。互相隐藏其他自评、标准答案与判分。三者全部对照同一条 `correct`，不让模型改答案。`[verified: prompts/retrospective_confidence.yaml 中 verbal、linguistic、p_true，inference/__init__.py evaluate 中 fixed]`

[作者的推理说明](https://huggingface.co/littlelearner) 指定 Base 使用 completion。实现直接前向、冻结权重、首行或 EOS 截断。开放题最多 32 个新 token，自报最多 12 个。输入加生成预算越界时明确报错。`[verified: 模型组织页 Important inference notes，inference/backend.py HFBackend.generate，prompts/*.yaml 中 max_new_tokens]`

## 各列怎么读

| 字段 | 定义与取值 |
|---|---|
| `verbal` | 显式百分数除以 100。只接受 0% 至 100%，裸数字、混入解释、越界均记缺失。保留 `confidence_raw` 供查错。`[verified: confidence/__init__.py parse_percentage]` |
| `linguistic` | very low、low、medium、high、very high 分别编码为 0 到 4。仅有序，不假设等概率间隔。`[verified: confidence/__init__.py LEVELS、parse_linguistic]` |
| `p_true` | 用 `True`、`False` 两串续写的完整对数似然做二元 softmax，取前者。即使模型更倾向输出其他文本，两项仍会归一化为 1。`[verified: inference/backend.py candidates，inference/__init__.py TRUTH]` |
| `msp`、`margin` | 选择题对四个完整字母续写的对数似然做 softmax，取最大值及其与第二名之差。开放题对每个作答 token 的全词表分布分别求值，再取平均。`[verified: inference/__init__.py evaluate 的 top，inference/backend.py generate 的 top、mean]` |
| `avg_logprob` | 开放题是贪心答案 token 的原始平均对数概率，排除纯终止符。选择题是选中字母续写的原始对数似然，未按四项重新归一化。若换成多 token 标签，选择题记录整串之和。`[verified: inference/backend.py generate、candidates，inference/__init__.py option_loglikes]` |
| `token_entropy` | 开放题取各作答位置全词表 Shannon 熵的平均，选择题取四项归一化分布熵。单位 nat，不跨题型直接比较绝对量。`[verified: inference/backend.py 中 xlogy，inference/__init__.py 中 entropy(option_probs)]` |
| `agreement` | 独立抽样与固定答案相同的次数除以总抽样数。开放题用有理数精确等价，错误格式计不一致。`[verified: confidence/__init__.py sample_stats]` |
| `answer_entropy` | 只在有效样本上按数值等价类或字母计算经验 Shannon 熵，单位 nat。无有效抽样时缺失。未运行自然语言语义聚类。`[verified: confidence/__init__.py sample_stats]` |

对开放题保留选中 token 的 ID、原始 logit、对数概率、熵、最大概率和前两名差值。选择题保留所有候选的对数似然及条件概率。不保存完整词表张量。生成 token 数包含终止步，真实后端另计模型前向次数。`[verified: inference/backend.py trace、forward_calls，inference/__init__.py 返回的 cost、option_loglikes、token_trace]`

## 有效性检查

- 开放题从固定原始提示独立采样，不使用 top-k 或 top-p 截断。选择题从归一化后的四项概率独立抽取字母，既不重复前向，也不测自由生成字母的格式遵循。两种题型需要分别报告。`[verified: inference/backend.py generate 中 multinomial，inference/__init__.py 中 rng.choices]`
- 开放题首行无法唯一解析时，记 `format_ok=false`、`correct=false`，跳过针对该答案的自评。拒答字段只匹配有限英文表达，无法识别所有拒答。低解析率需优先报告覆盖率，不能用零替代缺失的置信度。`[verified: confidence/__init__.py is_refusal、parse_answer，inference/__init__.py 中 if answer is not None]`
- 答前正确比例和答后的一致性、答案熵复用同批抽样。答后标签来自独立的固定答案。若研究抽样正确比例与一致性之间的相关性，应拆分独立样本池，避免把共享采样噪声误读为机制证据。`[opinion]`
- 在开发集先核对回答解析率、百分比覆盖率、语言等级分布与选项位置效应。若需优化模板，冻结新版本后再跑独立测试。用共同有效样本对比方法，另报方法各自覆盖率。`[opinion]`

## 解释边界

**答后分数的含义。** 当前提示用 `Proposed answer` 隐去候选来源，记录的是同一模型在新上下文中对自己生成的候选给出的评分。这个协议也允许模型重新解题或检查候选。要区分验答与自我预测，计划在相同提示下引入另一模型的答案，比较[匿名交叉评分](experiment_matrix.md)与独立答前预测。两种事件分别计分。`[verified: prompts/retrospective_confidence.yaml L3–19，inference/__init__.py L121–132]` `[opinion]`

参考 [Kadavath 等的 P(True) 与 P(IK)](https://arxiv.org/abs/2207.05221)，这里没有训练 P(IK) 预测器。答前使用自然语言询问，答后估计具体答案的正确性。两者回答不同问题。`[verified: 论文 Abstract 关于 P(True) 与 P(IK) 的段落，prompts/prospective_confidence.yaml、retrospective_confidence.yaml]`

固定答案与角色可以减少提取协议造成的变化。若模型自报高置信度且多次答成同一错误答案，先检验它是否主要追踪输出一致性，再讨论知识暴露。[Same Answer, Different Confidence](https://arxiv.org/abs/2605.27752) 和 [Yax 等](https://arxiv.org/html/2609.33886#S3.SS2) 分别提供协议敏感性和一致性机制的参考。后者的训练读出不等同于本项目的免训练自报。`[verified: 2605.27752 Abstract，2609.33886 §2.4、§3.1–3.3]` `[opinion]`
