# v8.12 全文公式与引文复核

2026-12-26 · [匿名稿](https://github.com/hamsterjiang23/LittleLearner-Calib/blob/9b3fee6af48b3799798e8b3badd2a76fecf4c9c4/paper/main.pdf) · [匿名工程](../LittleLearner_Calib_ACL_Overleaf_v8.12.zip) · [论文参考文献库](references.bib)

## 结论

原稿 45 条参考文献均有相应的作者论文或正式出版记录。发现了作者署名、出版版本、研究范围和方法归属问题。新增 1 条直接支持经验 AURC 定义的论文，修订稿共 46 条。下表逐条列出核对依据。 `[verified: 下表原始来源、references.bib、main.pdf 第 9–11 页]`

本次核查覆盖正文、图表、附录和参考文献。一般性归属依据原始摘要和出版记录，具体协议、公式和易混淆的结果另查论文相应段落或模型卡。没有逐字通读全部外部论文，没有重跑实验。外链按 DOI、出版记录或 arXiv 标识核实，未逐个测试不同地区的下载与跳转。 `[verified: 下表与 paper/report.md 的 v8.12 记录]`

## 公式与交叉引用

| 式号 | PDF 页 | 内容 | 可点击引用所在位置 |
|---|---:|---|---|
| 1 | 3 | 跨年级相对过度自信变化 | 表 11 |
| 2 | 5 | 候选与评分者分解 | D.4 |
| 3 | 14 | 答前概率网格 | 表 11 |
| 4 | 15 | 生成轨迹负平均熵 | 表 11 |
| 5 | 15 | 期望校准误差 | 第 2 节 |
| 6 | 16 | 分半工具变量斜率 | 表 11 |
| 7 | 17 | 分解恒等式的展开 | E.4 |
| 8 | 17 | 相关系数下界 | E.4 |
| 9 | 28 | 固定轨迹目标函数 | F.1 |

- 原稿 v8.11 的独立公式均有可见编号，式（3）至（8）缺少可供 LaTeX 引用的标签。现已补齐。式（7）是同一恒等式的多行推导，前三行共用末行编号。段内表达式和表格中的定义沿用行内排法。 `[verified: main_sections/experiments.tex、Appendix/Notation.tex、Appendix/Statistical_Protocol.tex、Appendix/Post_Mitigation_Audit.tex、编译后的 main.aux 与 PDF]`
- 编译涉及 24 个 TeX 文件，去除注释后有 88 个标签、134 处交叉引用命令、148 次目标引用。11 个未在行文中调用的标签属于章节或别名。11 幅图、30 张表、9 组独立公式和 1 个命题都能从行文或表格跳转到独立目标。附录目录中 28 个章节目标与实际页码一致。 `[verified: main.tex 递归输入、main.aux、main.toc、PyMuPDF 的命名目标及链接]`
- 第 2 节的题量改指 E.1，干预训练集改指 F.1。第 3 节的置换、残差化和折外拟合分别指向 D.3、D.5、D.6。中性提示的 120 题结果指向 E.6，按原始正误统计的拒答率指向 D.7 和表 26，按采样成功分层的结果指向表 27B。 `[verified: main_sections/method.tex、main_sections/experiments.tex、Appendix/Experimental_Details.tex、Appendix/Post_Mitigation_Audit.tex]`
- 分开并排的图 3 与表 3、图 4 与表 4、表 29 与表 30 的 PDF 目标。修复 E.7 别名落到浮动图的问题，去掉继承致谢目标的无效目录标签。 `[verified: 新旧 main.aux 与 PDF 命名目标]`

## 文献和论断

表 1 的比较维度已注明。给定答案评分包括对已有回答的置信评分，格式探针要求对格式混淆做控制。干预一列针对过度自信或拒答。表 10 区分被引论文的工作和本文增加的对照。表中归类属于本稿根据公开方法所作的判断。 `[opinion]`

下表按文献库顺序列出。次数按每条文献键出现的次数统计，合并引用分开计。页码是文末条目的起始页。每行的链接是该行的核查依据。114 处文献引用命令共使用 124 次文献键，与 BibTeX 和 PDF 中 46 个不同的条目一致。正文模型预算与训练温度另核对 [LittleLearner 5B](https://huggingface.co/littlelearner/littlelearner-5b-grpo-math-expert) 和 [Unfiltered 5B](https://huggingface.co/littlelearner/unfiltered-5b-grpo-math-expert) 模型卡。 `[verified: 逐行来源、main.aux、main.bbl、main.pdf]`

| 序号 | 原始来源 | 文献键 | 次数 | 页 | 核对结果与适用范围 |
|---:|---|---|---:|---:|---|
| 1 | [Li 等（2026）](https://arxiv.org/abs/2608.13545v4) | `li2026littlelearner` | 6 | 10 | LittleLearner 与 Unfiltered 的课程过滤对照。课程标签无法证明见过某一道题。 |
| 2 | [Mishra 等（2025）](https://arxiv.org/abs/2407.00900v3) | `mishra2025mathcamps` | 3 | 10 | MathCAMPS 的年级与技能划分。512 题是本文抽样。 |
| 3 | [Kadavath 等（2022）](https://arxiv.org/abs/2207.05221v4) | `kadavath2022know` | 5 | 10 | 区分 P(IK) 与给定答案的 P(True)。表 1 补记答案评分。 |
| 4 | [Tian 等（2023）](https://aclanthology.org/2023.emnlp-main.330/) | `tian2023just` | 4 | 11 | 比较 RLHF 模型的口头置信度与条件概率。 |
| 5 | [Xiong 等（2024）](https://arxiv.org/abs/2306.13063v2) | `xiong2024uncertainty` | 3 | 11 | 研究置信度询问方式、一致性与聚合。 |
| 6 | [Farquhar 等（2024）](https://www.nature.com/articles/s41586-024-07421-0) | `farquhar2024semantic` | 3 | 9 | 按语义聚合多次回答，检测虚构性错误。原始记录也见 [PubMed](https://pubmed.ncbi.nlm.nih.gov/38898292/)。 |
| 7 | [Kim 与 Kang（2026）](https://arxiv.org/abs/2605.27752v4) | `kim2026protocol` | 2 | 10 | 固定答案时，置信度对评测协议敏感。 |
| 8 | [Sanz-Guerrero 等（2026）](https://aclanthology.org/2026.findings-acl.1570/) | `sanzguerrero2026own` | 4 | 10 | 改变相同答案的说话者身份会影响信心，用户视角重述属于干预。表 1 补记。 |
| 9 | [Jang 等（2026）](https://proceedings.mlr.press/v306/jang26a.html) | `jang2026universal` | 1 | 10 | 校准监督在不同任务类型间的迁移存在差异。 |
| 10 | [Yax 等（2026）](https://arxiv.org/abs/2609.33886v2) | `yax2026metacognition` | 1 | 11 | 训练模型答前预测准确率，区分一致性与准确率追踪。 |
| 11 | [Lehmann（2026）](https://arxiv.org/abs/2612.00380v1) | `lehmann2026seen` | 1 | 10 | 熟悉度判断、训练文本与可控的额外暴露。 |
| 12 | [Suslov（2026）](https://arxiv.org/abs/2611.40760v2) | `suslov2026exposure` | 1 | 11 | 合成传记上的双专家暴露与可靠性预测，保留在研标识。 |
| 13 | [Moran 与 Whiting（2026）](https://arxiv.org/abs/2605.24299v2) | `moran2026individuated` | 5 | 10 | 22 个模型的二元置信判断。附录 A 与表 10 已改正原先的自由形式思维链描述，见[原文第 3 节](https://arxiv.org/html/2605.24299v2#S3)。 |
| 14 | [Seo 等（2026）](https://aclanthology.org/2026.acl-long.1098/) | `seo2026advice` | 1 | 11 | 研究置信度是否随候选答案改变。 |
| 15 | [Meyer 等（2026）](https://arxiv.org/abs/2609.20541v1) | `meyer2026trainingfree` | 1 | 10 | 固定答案重问、直接口头报告与采样一致性的比较，按预印本引用。 |
| 16 | [Wang 等（2026）](https://aclanthology.org/2026.acl-long.836/) | `wang2026capo` | 3 | 11 | 推理任务上的 GRPO 校准与 CAPO。作者拼写、页码按 ACL 正式记录。 |
| 17 | [Sahoo 等（2026）](https://aclanthology.org/2026.trustnlp-main.12/) | `sahoo2026format` | 5 | 10 | 分析任务格式对探针结果的影响。表 1 归为格式控制。按 TrustNLP 正式记录。 |
| 18 | [Moreno Cencerrado 等（2025）](https://arxiv.org/abs/2509.10625) | `moreno2025noanswer` | 1 | 9 | 用答前问题表示预测正确性，按 2025 预印本标注。 |
| 19 | [Bereket 与 Leskovec（2025）](https://arxiv.org/abs/2508.11800) | `bereket2025grpo` | 5 | 9 | 随机二元结果下的 GRPO 过度自信，去掉组标准差归一化可以改善。修正表 1 和表 10 的归类。 |
| 20 | [Lu 等（2022）](https://arxiv.org/abs/2209.09513) | `lu2022scienceqa` | 3 | 10 | ScienceQA 来源。本文另取纯文本自然科学子集。 |
| 21 | [Shao 等（2024）](https://arxiv.org/abs/2402.03300) | `shao2024deepseekmath` | 2 | 11 | GRPO 算法来源，未将后续校准结论归给这里。 |
| 22 | [Qwen Team（2025）](https://arxiv.org/abs/2412.15115) | `qwen2025qwen25` | 3 | 10 | Qwen2.5 技术报告。按[报告首页](https://arxiv.org/pdf/2412.15115)的 2025 年版本，初版上传于 2024 年。 |
| 23 | [Benjamini 与 Hochberg（1995）](https://academic.oup.com/jrsssb/article/57/1/289/7035855) | `benjamini1995controlling` | 2 | 9 | 多重检验下的错误发现率控制。补充 DOI。 |
| 24 | [Guo 等（2017）](https://proceedings.mlr.press/v70/guo17a.html) | `guo2017calibration` | 1 | 9 | 温度缩放作为校准方法。分折配置沿用本文方案。 |
| 25 | [Geifman 与 El-Yaniv（2017）](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) | `geifman2017selective` | 1 | 9 | 选择性分类及风险与覆盖率关系。经验 AURC 公式另引下方 2019 年论文。 |
| 26 | [Team OLMo 等（2025）](https://arxiv.org/abs/2501.00656) | `olmo2025two` | 3 | 11 | OLMo 2 和后训练阶段，使用 2025 年修订版。 |
| 27 | [Hendrycks 等（2021）](https://openreview.net/pdf?id=d7KBjmI3GmQ) | `hendrycks2021mmlu` | 2 | 9 | MMLU 与 57 个学科。和 MATH 的同年同姓文献在 PDF 中分为 2021a、2021b。 |
| 28 | [Hendrycks 等（2021）](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/be83ab3ecd0db773eb2dc1b0a17836a1-Abstract-round2.html) | `hendrycks2021math` | 2 | 10 | 原始 MATH 数据集。附录 E.1 明示实际使用 MATH-500 的子集。 |
| 29 | [Lightman 等（2024）](https://openreview.net/pdf?id=v8L0pN6EOi) | `lightman2024verify` | 2 | 10 | MATH 的 500 题留出集。作者按 ICLR 论文首页改为 Yura Burda 和 Harri Edwards。另见[原项目](https://github.com/openai/prm800k)。 |
| 30 | [Xie 等（2024）](https://aclanthology.org/2024.acl-long.577/) | `xie2024ask` | 7 | 11 | 追问下的动摇与 Unwavering-FQ。本文增加的拒答偏好属于改编。 |
| 31 | [Zhang 等（2024）](https://aclanthology.org/2024.naacl-long.394/) | `zhang2024rtuning` | 7 | 11 | 拒答训练与确定性评分。表 1 补记对给定答案的评分，见[论文第 7 页](https://aclanthology.org/2024.naacl-long.394.pdf#page=7)。Yi R. Fung 沿用论文署名。 |
| 32 | [Kapoor 等（2024）](https://arxiv.org/abs/2406.08391) | `kapoor2024taught` | 6 | 10 | 从批改后的答案学习不确定性。本文的两种监督目标单独说明。 |
| 33 | [Damani 等（2026）](https://proceedings.iclr.cc/paper_files/paper/2026/hash/615675cc6e94ddb1a783904fb178b5f6-Abstract-Conference.html) | `damani2026rlcr` | 5 | 9 | RLCR 在正确性奖励上加入 Brier 评分。固定采样和额外拒答候选是本文改法。由[预印本](https://arxiv.org/abs/2507.16806)更新到 ICLR 2026。 |
| 34 | [Wen 等（2025）](https://aclanthology.org/2025.tacl-1.26/) | `wen2025limits` | 1 | 11 | 拒答研究综述。补全 TACL 页码和 DOI。 |
| 35 | [Kirichenko 等（2025）](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fb122bfc3f0127a94ded048b5b03496f-Abstract-Datasets_and_Benchmarks_Track.html) | `kirichenko2025abstentionbench` | 1 | 10 | 不可回答问题上的拒答评测。改引 NeurIPS 2025 正式记录。 |
| 36 | [Li 等（2023）](https://proceedings.neurips.cc/paper_files/paper/2023/hash/81b8390039b7302c909cb769f8b6cd93-Abstract-Conference.html) | `li2023iti` | 4 | 10 | 用内部激活干预真实性。本文使用的层和方向属于实验配置。 |
| 37 | [Arditi 等（2024）](https://arxiv.org/abs/2406.11717) | `arditi2024refusal` | 5 | 9 | 安全拒答的方向性干预，不能直接等同于知识不足时的拒答。 |
| 38 | [Ferrando 等（2025）](https://arxiv.org/abs/2411.14257) | `ferrando2025entity` | 2 | 9 | 稀疏自编码器识别实体熟悉度相关特征，避免将其概括为单一拒答方向。 |
| 39 | [Orgad 等（2025）](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a712d461e57201efe35d429a6f1731c1-Abstract-Conference.html) | `orgad2025know` | 1 | 10 | 内部错误信号的可迁移性限制。补充 ICLR 正式链接。 |
| 40 | [Park 等（2025）](https://proceedings.mlr.press/v267/park25a.html) | `park2025tsv` | 1 | 10 | 利用转向向量分离正确与错误回答。补充 ICML 论文集信息。 |
| 41 | [Gekhman 等（2024）](https://aclanthology.org/2024.emnlp-main.444/) | `gekhman2024new` | 1 | 9 | 微调学习新事实与幻觉之间的关系。补充 EMNLP 正式记录。 |
| 42 | [Gekhman 等（2025）](https://arxiv.org/abs/2503.15299) | `gekhman2025insideout` | 2 | 9 | Inside-Out 比较内部和外部知识证据。本文表 27B 仅按 Pass@16 分组，不能据此判定内部知识。 |
| 43 | [Bürger 等（2024）](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f9f54762cbb4fe4dbffdd4f792c31221-Abstract-Conference.html) | `burger2024universal` | 1 | 9 | 对不同陈述形式的真假判断探针。与跨任务泛化的论断分开。 |
| 44 | [Levinstein 与 Herrmann（2025）](https://link.springer.com/article/10.1007/s11098-023-02094-3) | `levinstein2025lie` | 1 | 10 | 探针输出解释的局限。2024 年在线发表，按期刊正式卷期改引 2025 年，第 182 卷 1539–1565 页。 |
| 45 | [Kossen 等（2024）](https://arxiv.org/abs/2406.15927) | `kossen2024sep` | 1 | 10 | 用内部状态预测语义熵，按预印本引用。 |
| 46 | [Geifman 等（2019）](https://arxiv.org/abs/1805.08206) | `geifman2019bias` | 2 | 9 | 新增。给出经验风险覆盖曲线面积的定义，参见[原文第 3 页](https://arxiv.org/pdf/1805.08206#page=3)，对应附录 B.2、D.6。 |
