# 数据复建

在根目录运行 `uv run python scripts/prepare_data.py`。默认检查 `data/raw/mathcamps.json` 的 SHA-256，文件缺失时才从 [MathCAMPS](https://huggingface.co/datasets/mathcamps/mathcamps) 固定版本获取。离线拷贝可用 `--input /path/to/mathcamps.json`。`[verified: scripts/prepare_data.py main、data/mathcamps.py _source]`

输出 `processed/questions.jsonl` 和 `processed/manifest.json`。每个题号只出现一次，两种题型共用同一行。划分和数值等价规则见[数据构造](../experiment_plan/dataset_construction.md)。源数据与衍生题单只保存在本地。`[verified: data/mathcamps.py prepare、.gitignore 的 data 规则]`
