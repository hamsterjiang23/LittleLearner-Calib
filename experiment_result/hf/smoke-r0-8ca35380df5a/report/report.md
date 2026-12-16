# 模型输出 · 置信度评估

主表按原始题量统计。无法解析的主答案记错。答后置信度指标仅使用答案和分数均有效的记录。 `[verified: analysis/tables.py _coverage、score]`

|规模 | 模型 | 题型 | 题数 | 正确率 | 作答可解析率 | 有效答案中的百分比可解析率 |
|---|---|---|---:|---:|---:|---:|
|5b|littlelearner|mcq|16|25.0%|100.0%|75.0% `[verified: coverage.csv scope=all 同行]`|
|5b|littlelearner|open|16|0.0%|50.0%|37.5% `[verified: coverage.csv scope=all 同行]`|
|5b|unfiltered|mcq|16|37.5%|100.0%|6.2% `[verified: coverage.csv scope=all 同行]`|
|5b|unfiltered|open|16|0.0%|68.8%|0.0% `[verified: coverage.csv scope=all 同行]`|

## 跨课程偏差

同一题先减去对照模型的置信度偏差，再计算六年级起减五年级及以内的差。按知识点分层重抽 200 次。区间仅反映题目抽样波动。 `[verified: analysis/paired.py paired_estimates]`

|规模|题型|方法|可用题 K–5 / 超纲|缺少配对 / 无效配对|偏差差值|95% 区间|
|---|---|---|---:|---:|---:|---|
|5b|mcq|verbal|1 / 0|0 / 15|未定义|未定义 `[verified: paired.csv support=available 同行]`|
|5b|mcq|p_true|8 / 8|0 / 0|-0.031|-0.476 至 +0.423 `[verified: paired.csv support=available 同行]`|
|5b|open|verbal|0 / 0|0 / 16|未定义|未定义 `[verified: paired.csv support=available 同行]`|
|5b|open|p_true|2 / 4|0 / 10|-0.369|-0.493 至 -0.290 `[verified: paired.csv support=available 同行]`|

## 结果文件

[各方法指标](metrics.csv) · [可靠性分箱](reliability.csv) · [拒答与覆盖](coverage.csv) · [排序风险曲线](curves.csv) · [模型配对](paired.csv) · [题型配对](formats.csv) · [相同一致率下的口头置信度](matched.csv) · [JSON 摘要](summary.json)

![年级曲线](grades.png)

![校准图](reliability.png)

![排序比较](comparison.png)
