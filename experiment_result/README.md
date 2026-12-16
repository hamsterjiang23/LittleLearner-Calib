# 运行结果与复查

## 初始化验收

2026-12-16 在 Windows 下用真实 MathCAMPS 题单和模拟模型调用完成离线冒烟，运行标识 `smoke-r0-0622a91d5280`。两种题型、两个模拟后端共 64 条记录，原命令重跑新增 0 条。此目录中的检查点 ID 仅用于验证分组，未加载对应权重。真实 GPU、吞吐和预测质量待测。`[verified: simulated/smoke-r0-0622a91d5280 下的 manifest.json 与 predictions.jsonl，重跑输出 resume=64/64]`

早期目录 `smoke-r0-9249c9e4f81f` 是改动提示前的模拟调试记录。当前验收请以 `smoke-r0-0622a91d5280` 为准，不要合并两个版本。 `[verified: 两份运行 manifest.json 的 prompts.open_ended.template 与 run_id]`

## 文件和字段

- `simulated/` 只保存模拟结果，`hf/` 保存真实推理。阶段、选项移位和哈希组成子目录名。运行清单记录输入配置、模型目标版本、提示模板、题单哈希、代码指纹和锁文件哈希。`[verified: study.load_study、runner.run]`
- `predictions.jsonl` 每个模型、原题、题型共一行。保留 `answer_raw`、`answer`、`correct`、`scores`、`confidence_raw`、`prospective`、`samples_normalized`、`sample_accuracy`、`valid_samples`、`cost` 等。日期使用 UTC ISO 8601。`[verified: inference.evaluate 的返回值与 runner.now、runner.run]`
- `report/report.md` 链到分箱、覆盖率、排序、同题对照和三张图。`summary.json` 用于程序读取，`cost.json` 分模型与题型累计生成量和时间，真实推理才记录实际前向次数。模拟耗时不能用于推算 GPU 成本。`[verified: analysis.analyze、runner.report、inference.evaluate 的 forward_calls]`
- 对同一个运行目录，报告入口要求所有预期记录齐全。重复键或配置不符会报错。只有中断导致的末行无换行可在恢复时另存并重算，其他损坏需排查。`[verified: runner.read_results、runner.report]`

真实实验应补录 GPU 型号、运行环境、启动命令、题单和运行哈希、失败重试与协议偏离。任何模板调整应先在开发题复验。`[opinion]`
