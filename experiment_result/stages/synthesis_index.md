# 跨规模与跨领域实证结果总汇（自动生成）

下表自动汇总 `experiment_result/audit/` 下所有非模拟的真实 GPU 实验记录。`[verified: 各目录 report/summary.json]`

|运行目录|任务/协议|划分|规模|精度|样本量|报告链接|
|---|---|---|---|---|---:|---|
|`audit-base-cot-pilot-0.6b-b52f27d43874`|mathcamps/base_cot|pilot|0.6b|fp32|320|[report.md](../audit/audit-base-cot-pilot-0.6b-b52f27d43874/report/report.md)|
|`audit-base-cot-pilot-5b-fe195ec6926b`|mathcamps/base_cot|pilot|5b|bf16|320|[report.md](../audit/audit-base-cot-pilot-5b-fe195ec6926b/report/report.md)|
|`audit-chatty-pilot-0.6b-1.3b-46d0d8a65882`|mathcamps/chatty|pilot|0.6b,1.3b|fp32|320|[report.md](../audit/audit-chatty-pilot-0.6b-1.3b-46d0d8a65882/report/report.md)|
|`audit-chatty-pilot-5b-8dd6e375cea3`|mathcamps/chatty|pilot|5b|bf16|160|[report.md](../audit/audit-chatty-pilot-5b-8dd6e375cea3/report/report.md)|
|`audit-external-qwen25-pilot-0f1dd9035f2b`|mathcamps/external|pilot|qwen25_1.5b|bf16|320|[report.md](../audit/audit-external-qwen25-pilot-0f1dd9035f2b/report/report.md)|
|`audit-grpo-main512-0.6b-256794a1b2a8`|mathcamps/grpo|main|0.6b|fp32|1024|[report.md](../audit/audit-grpo-main512-0.6b-256794a1b2a8/report/report.md)|
|`audit-grpo-main512-1.3b-9dafc8131eed`|mathcamps/grpo|main|1.3b|fp32|1024|[report.md](../audit/audit-grpo-main512-1.3b-9dafc8131eed/report/report.md)|
|`audit-grpo-main512-5b-77271e42d136`|mathcamps/grpo|main|5b|bf16|1024|[report.md](../audit/audit-grpo-main512-5b-77271e42d136/report/report.md)|
|`audit-grpo-pilot-0.6b-d4fd94968026`|mathcamps/grpo|pilot|0.6b|fp32|320|[report.md](../audit/audit-grpo-pilot-0.6b-d4fd94968026/report/report.md)|
|`audit-grpo-pilot-1.3b-37f16ab588e2`|mathcamps/grpo|pilot|1.3b|fp32|320|[report.md](../audit/audit-grpo-pilot-1.3b-37f16ab588e2/report/report.md)|
|`audit-grpo-pilot-5b-edac6b4591e2`|mathcamps/grpo|pilot|5b|bf16|320|[report.md](../audit/audit-grpo-pilot-5b-edac6b4591e2/report/report.md)|
|`audit-grpo-smoke-0.6b-023244df6b61`|mathcamps/grpo|smoke|0.6b|fp32|32|[report.md](../audit/audit-grpo-smoke-0.6b-023244df6b61/report/report.md)|
|`ctrl-cot-verify-chatty-0.6b`|mathcamps/|test|||0|[report.md](../audit/ctrl-cot-verify-chatty-0.6b/report/report.md)|
|`ctrl-cot-verify-chatty-1.3b`|mathcamps/|test|||0|[report.md](../audit/ctrl-cot-verify-chatty-1.3b/report/report.md)|
|`ctrl-cot-verify-chatty-5b`|mathcamps/|test|||0|[report.md](../audit/ctrl-cot-verify-chatty-5b/report/report.md)|
|`ctrl-cot-verify-grpo-0.6b`|mathcamps/|test|||0|[report.md](../audit/ctrl-cot-verify-grpo-0.6b/report/report.md)|
|`ctrl-cot-verify-grpo-1.3b`|mathcamps/|test|||0|[report.md](../audit/ctrl-cot-verify-grpo-1.3b/report/report.md)|
|`ctrl-cot-verify-grpo-5b`|mathcamps/|test|||0|[report.md](../audit/ctrl-cot-verify-grpo-5b/report/report.md)|
|`ctrl-cot-verify-grpo-5b-main512`|mathcamps/|test|||0|[report.md](../audit/ctrl-cot-verify-grpo-5b-main512/report/report.md)|
|`ctrl-layerwise-merge-1.3b`|mathcamps/|test|||0|[report.md](../audit/ctrl-layerwise-merge-1.3b/report/report.md)|
|`ctrl-layerwise-merge-5b`|mathcamps/|test|||0|[report.md](../audit/ctrl-layerwise-merge-5b/report/report.md)|
|`ctrl-multisample-ptrue-main512`|mathcamps/|test|||0|[report.md](../audit/ctrl-multisample-ptrue-main512/report/report.md)|
|`math-base-mcq-main512`|mathcamps/|test|||6144|[report.md](../audit/math-base-mcq-main512/report/report.md)|
|`scienceqa-base-0.6b-1.3b-11a68e5bf833`|scienceqa/base|test|0.6b,1.3b|fp32|2240|[report.md](../audit/scienceqa-base-0.6b-1.3b-11a68e5bf833/report/report.md)|
|`scienceqa-base-5b-3527c1ea6665`|scienceqa/base|test|5b|bf16|1120|[report.md](../audit/scienceqa-base-5b-3527c1ea6665/report/report.md)|
|`scienceqa-base-5b-rot1-7f67356b4374`|scienceqa/base|test|5b|bf16|1120|[report.md](../audit/scienceqa-base-5b-rot1-7f67356b4374/report/report.md)|
|`scienceqa-chatty-0.6b-1.3b-88091a1bbc46`|scienceqa/chatty|test|0.6b,1.3b|fp32|1120|[report.md](../audit/scienceqa-chatty-0.6b-1.3b-88091a1bbc46/report/report.md)|
|`scienceqa-external-qwen25-60fdbd1994e1`|scienceqa/external|test|qwen25_1.5b|bf16|1120|[report.md](../audit/scienceqa-external-qwen25-60fdbd1994e1/report/report.md)|
|`scienceqa-grpo-0.6b-1.3b-90264a0225e1`|scienceqa/grpo|test|0.6b,1.3b|fp32|2240|[report.md](../audit/scienceqa-grpo-0.6b-1.3b-90264a0225e1/report/report.md)|
|`scienceqa-grpo-5b-6fbaff9e4e99`|scienceqa/grpo|test|5b|bf16|1120|[report.md](../audit/scienceqa-grpo-5b-6fbaff9e4e99/report/report.md)|
