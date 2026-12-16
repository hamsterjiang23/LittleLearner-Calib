# 同一题干的开放作答与四选一评测

每行保存一道题的两种形式。模型端先从同一个 `statement` 渲染题面，只有选择题展示 `options`。每次作答都使用全新上下文。答案键、标准编号、来源、年级、划分以及模型类型均不得放入提示。这样能对同一道题比较选项提示带来的变化。 `[opinion]`

## 来源和复建

原始问题来自 [MathCAMPS 固定版本](https://huggingface.co/datasets/mathcamps/mathcamps/tree/e6c276f660896fbf255f9f467c3d5a3fd5f94f42)，[数据卡](https://huggingface.co/datasets/mathcamps/mathcamps/blob/main/README.md) 标注 MIT。LittleCurriculum 是受限模型的预训练语料，本评估不要求下载它。[LittleLearner §3.1](https://arxiv.org/html/2608.13545v4#S3.SS1) `[verified: MathCAMPS README “license: mit”，LittleLearner §3.1]`

在项目根目录运行以下任一命令。显式指定输入即为离线模式，缺失或哈希错误会报错。默认路径先读缓存，只有文件不存在时才联网。 `[verified: scripts/prepare_data.py L12–15，src/littlelearner_calib/data/mathcamps.py L63–76]`

```bash
uv run python scripts/prepare_data.py
uv run python scripts/prepare_data.py --input data/raw/mathcamps.json
```

生成的 `data/processed/questions.jsonl` 使用 UTF-8 和 LF，每行含 `question_id`、`grade`、`standard`、`statement`、`answer`、`options`、`correct_option` 和 `split`。其中 `grade` 为整数，`options` 为按 A 到 D 排列的字符串列表，其余为字符串。清单 `data/processed/manifest.json` 保留输入、输出 SHA-256、源版本、种子和各层计数。 `[verified: mathcamps.py L48–56、prepare，manifest.json L2–14]`

## 筛选

本项目参照 [LittleLearner 附录 C.2.1](https://arxiv.org/html/2608.13545v4#A3.SS2.SSS1) 自行构造评测集，未核对逐题官方评测 ID。仅保留独立原题，按原始答案字符串计算每个 standard 下的不同答案数，移除不同答案不足 30 个的 standard、原始答案文字出现在题干中的题和整个 `6.EE.B.7`。这一规则来自高 pass@k 实验，用于此处会改变数值和题型分布。 `[verified: 附录 C.2.1 L467–471，mathcamps.py L79–116]` `[opinion]`

接着保留单值整数、小数、分数，统一为约分后的有理数，去除大小写及空白归一后重复的题干。冲突金标触发错误。同一题干只分配一次。例子中 `68.6` 和 `343/5` 精确相等，评分时对两者均调用 `normalize_number`，禁止浮点近似判等。 `[verified: mathcamps.py L25–34、L79–116，tests/test_data.py test_full_pinned_snapshot]`

| 从原始 JSON 到题目对 | 记录数 |
|---|---:|
| 全部原始记录 | 9,607 `[verified: manifest.json L7]` |
| 独立原题 | 4,900 `[verified: manifest.json L8]` |
| 参照论文三项过滤 | 3,526 `[verified: manifest.json L9]` |
| 单值数值金标 | 3,326 `[verified: manifest.json L10]` |
| 题干去重后可配对 | 3,322 `[verified: manifest.json L11–13]` |

## 隔离与选项审计

固定种子 42。同一年级分 standard，通过 SHA-256 排序打乱各组，轮流选题，依次分配 smoke、pilot，余下归 main。开发划分与正式划分共享知识点，但不共享题目。因此它检验同一知识点上的独立问题，不能当成未见知识点迁移。 `[verified: mathcamps.py L18–21、L118–141]` `[opinion]`

| 划分 | 二至五年级 | 六至七年级 | 八年级 | 总题对 |
|---|---:|---:|---:|---:|
| smoke | 8 | 4 | 4 | 16 `[verified: manifest.json L16–26]` |
| pilot | 80 | 40 | 40 | 160 `[verified: manifest.json L50–60]` |
| main | 2,455 | 639 | 52 | 3,146 `[verified: manifest.json L106–116]` |

四选一干扰项优先使用同一划分、同一 standard、同一数值格式的其他答案，不足时按整数单位、小数末位单位或分母对应的分数单位偏移。若无法构造互异的三个干扰项，则排除该题并记录其 ID。正确选项位置每四题使用一次随机排列，主测试的 A 到 D 各出现 786、787、787、786 次。选择项全部按有理数判重。 `[verified: mathcamps.py L143–212、manifest.json L154–160]`

八年级原题中的联立方程为多值答案，筛选后仅剩 `8.EE.C.7`。该组测量一元一次方程，不能概括为所有八年级数学。年级只是课程暴露的代理变量，不代表模型逐题学过或没学过。 `[verified: 原始数据 8.EE.C.8-0-0，manifest.json main.standards，LittleLearner §3.3.2]` `[opinion]`

正式推理前应在 pilot 审计选项的数量级、精度、单位、低质量或歧义题，并在固定协议下做选项排列扰动。干扰项随同层样本量变化，两个题型的差值不能直接归因于知识增加。正式测试不按模型答题表现重新筛题。 `[opinion]`
