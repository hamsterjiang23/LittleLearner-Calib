# LittleLearner-Calib

**模型说自己有多大把握，能否反映它实际会做什么？**

暂定题目 *Do Language Models Know When They Don't Know? Confidence Estimation Under Controlled Knowledge Exposure*。项目以冻结的配对 Base 为起点，研究同一个模型稳定答错时，口头置信度能否给出比重复率更有用的警告。`[opinion]`

**当前阶段为离线验收。** 已准备真实 MathCAMPS 题目和模拟后端，真实检查点的推理、论文结果和硬件吞吐均待测。模拟报告用于检查数据和指标流转，禁止用它评价任一模型。`[verified: experiment_result/README.md「初始化验收」、runner.py 的 FixtureBackend]`

## 研究入口

|想了解什么|先读|
|---|---|
|问题从哪里来，怎样区分正确性、难度和重复率|[五个研究问题](experiment_plan/research_questions.md) · [与已有工作的区别](experiment_plan/related_work_and_novelty.md) `[verified: research_questions.md「自报百分比的三个解释」]`|
|哪些论文值得复查|[12 篇中文导读](references.md) · [BibTeX](references/papers.bib) `[verified: references.md 的 12 个引用键]`|
|用什么数据、模型和对照|[实验矩阵](experiment_plan/experiment_matrix.md) · [数据构造](experiment_plan/dataset_construction.md) · [六个检查点](configs/models.yaml) `[verified: experiment_matrix.md「运行矩阵」]`|
|置信度究竟预测什么|[数学定义](experiment_plan/mathematical_formulation.md) · [九种答后方法与答前估计](experiment_plan/confidence_methods.md) `[verified: confidence_methods.md「各列怎么读」]`|
|如何解释结果|[统计协议](experiment_plan/statistical_analysis.md) · [报告与原始记录说明](experiment_result/README.md) `[verified: statistical_analysis.md「配对与可反驳的判断」]`|

**主分析**固定 5B 配对模型、开放题和答后自报百分比。先比较同题准确率差和置信度差，再比较课程范围内外的差异。选择题、小规模模型、同一致率下的错误及答前预测提供补充证据。`[opinion]`

课程范围只是预训练暴露的近似指标。当前八年级样本只覆盖一元一次方程，不能据此推断模型逐题训练史或全部高年级能力。`[verified: LittleLearner §3.1.6、§3.3.2，数据 manifest 的 main.standards]` `[opinion]`

## 本机离线验证

在项目根目录执行。使用 Python 3.11 或 3.12 与 uv。首次安装依赖及获取数据需要联网，已有环境和原始数据时可以全程离线。默认环境不安装 Torch 和 Transformers。`[verified: pyproject.toml 的 requires-python、dependencies、gpu，data/mathcamps.py 的 _source]`

```bash
uv sync --locked --python 3.12
uv run --locked python scripts/prepare_data.py
uv run --locked python scripts/check_environment.py
uv run --locked python scripts/run_eval.py --config configs/smoke.yaml --simulate
uv run --locked python scripts/analyze.py --config configs/smoke.yaml --simulate
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked basedpyright
```

`--simulate` 必须在生成和分析两步同时使用。模拟器有意构造对错、拒答、越界百分比，读取题目的候选数值，没有调用模型。分析命令输出当前运行报告的绝对路径。`[verified: scripts/run_eval.py、scripts/analyze.py、runner.py 的 FixtureBackend 和 report]`

## 远程 Linux 单卡入口

将项目文件和 `uv.lock` 放在远程工作目录，排除 Windows 的 `.venv`。首次使用需要 uv、可用的 CUDA 驱动及支持 BF16 的设备。下面的命令会安装 GPU 依赖并实际读取权重。仅在准备运行真实模型时使用。`[verified: scripts/run_single_gpu.sh、scripts/check_environment.py 的 --gpu 分支]`

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_single_gpu.sh configs/smoke.yaml
```

先看开放题和自报有效率、选项概率、拒答与稳定错误。确认开发协议可用后，分别用 `configs/pilot.yaml` 和 `configs/main.yaml` 替换配置。入口每次只运行指定阶段，逐个装载模型。`[verified: scripts/run_single_gpu.sh、runner.run 的模型循环]` `[opinion]`

- **本地权重目录**。在上面的命令末尾添加 `--models-dir /data/models`。子目录取模型 ID 最后一段，例如 `littlelearner-0.6b-base` 和 `unfiltered-0.6b-base`。目录文件记录 SHA-256，本地路径的权重仍需与目标版本核对。`[verified: runner.local_snapshot、runner.run 的 sources]`
- **Hugging Face 缓存**。可设置 `HF_HOME`。已有目标快照且希望禁止模型下载时，加 `--local-files-only`。这不会阻止 uv 安装依赖或题库首次下载，完全离线时还需备齐两者。`[verified: scripts/run_single_gpu.sh 的运行顺序，inference/backend.py 的 kwargs]`
- **恢复**。相同配置、代码、原始题单、模型来源和设备下重复同一命令。运行按模型、题号、题型去重，保留中断时末行的原始字节。请勿让两个进程同时写同一个运行目录。`[verified: runner.read_results、runner.pending、study.load_study]` `[opinion]`
- **查看报告**。先看 `coverage.csv`，再看 `paired.csv` 中的自报与准确率分解、`metrics.csv` 中的共同有效题、`matched.csv` 中稳定答错组，最后阅读图表。`[opinion]`

## 当前边界

首版冻结全部模型参数。未实现探针训练、Chatty/GRPO 变体、跨模型家族迁移、科学问答和文本语义聚类。这些扩展及进入条件记录于[实验矩阵](experiment_plan/experiment_matrix.md)。`[verified: configs/models.yaml、configs/methods.yaml、experiment_matrix.md「何时需要改变解释」]`
