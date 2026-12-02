# SchemaTune-Qwen

> **定向偏好构建完成**：新增595对明确标源的程序语义负例；混合集699对/574题/136库，原自然集104对保持原样。通过执行、辅助审核、分层抽审和框架格式检查，尚未训练。详见[结果](experiments/cspider/targeted_preferences/results.md)。

> **偏好数据第一轮扩充完成**：从2000道原始训练题生成4000条响应，经筛选与审核新增60对；合并种子为104对/88题/57库，新版本训练80对、留出24对。未达到千对目标，未启动正式训练。见[结果](experiments/cspider/preference_expansion/results.md)。

> **DPO/追加SFT八步小实验完成**：统一batch2/累积8，修复FP16初始缩放后均无跳步；峰值显存13.27/30.82GiB。7道内部困难留出题三模型均可执行7/7、EX1/7，仅验证流程，未证明泛化提升。详见 [小实验结果](experiments/cspider/preference_pilot/results.md)。

> **DPO前置准备完成**：冻结lr2e-5第3轮SFT；生成并审阅候选，形成44对/31题的偏好种子集（训练33、留出11）；实际核验策略/参考加载，准备冻结SFT、chosen-only SFT、DPO三组配置。尚未正式训练，见 [准备结果](experiments/cspider/dpo_preparation/results.md)。

> **审计回放实验完成**：共同失败163题已审阅，最终89条SQL对齐派生任务进入配对回放、74条隔离出本轮；双卡各续训128步并同batch32验证。起点/普通回放/审计回放的全量EX为65.86%/64.12%/66.25%，来源一致EX为70.27%/68.14%/69.42%。审计优于普通回放，但子集与JOIN未超过起点，保留原候选，不宣称全面提升。详见 [完整结果](experiments/cspider/audited_replay/results.md) 和 [任务状态](experiments/cspider/audited_replay/summary.json)。
> **候选诊断完成**：双卡从batch32起步完成1024条训练覆盖样本，EX分别79.59%、79.49%，共同失败163题；存在真实表列错误及输出列顺序等协议差异。详见 [结果与下一轮数据依据](experiments/cspider/candidate_diagnostics/results.md)。
> **检查点核查完成**：lr2e-5第3轮来源一致EX **70.13%（493/703）**、全量EX65.76%、可执行率93.62%；它提高子集分数但全量略低于lr5e-5第1轮。最低Loss确实漏选了更高EX，保留两个候选，详见 [结果与取舍](experiments/cspider/checkpoint_selection/results.md)。
> **参数优化结果**：两组训练及评价已完成。学习率2e-5的来源一致EX为68.85%，dropout0.05为68.14%，均未超过旧最佳69.70%。当前保留5e-5/dropout0候选；详见 [结果与分析](experiments/cspider/parameter_optimization/results.md)。
> **Schema实验进度**：两组针对性训练已完成，均采用第1轮最佳检查点；六组同提示验证已完成，未超过旧最佳。实时状态与结果见 [评价记录](experiments/cspider/schema_grounding/validation/summary.json)，方案见 [实验说明](experiments/cspider/schema_grounding/README.md)。
> **当前进展**：两组消融训练及统一评价均已完成。学习率减半组来源一致EX **69.70%（490/703）**、全量EX **66.15%（684/1034）**，为既有batch16对照中的全量EX最高；本轮batch32结果单独比较，见文首。可执行率92.75%仍低于原模型。仅Q/V组来源一致EX68.85%、可执行率94.20%。详见 [消融结果与限制](experiments/cspider/training_ablations/README.md)。

> **评分校正与错误分析**：旧评分含参考SQL超时，双方统一10秒重评后，来源一致EX为67.00%→68.99%，全量EX为64.31%→64.70%；真实子集退步71题。可执行率仍下降。当前以 [错误分析](experiments/cspider/error_analysis/README.md) 和最新summary为准。两组消融评价已完成，详见文首结果。

> **最新前后对照**：首轮SFT已完成验证集评价。来源一致子集EX 67.00%→68.99%，全量EX 64.31%→64.70%，可执行率97.10%→92.55%。整体收益有限并存在退步，详见 [完整对比](experiments/cspider/base_vs_sft/validation/README.md)。两模型均采用batch16完整推理；旧的未完成单题SFT结果不使用。

> **当前有效入口**：数据与评价准备已集中更新，见 [当前数据与评价约定](experiments/cspider_reference_quality/README.md)。正式训练候选为 5233 条，验证集仍为 1034 条，来源一致 EX 子集为 703 条。下文旧版 8594 条训练数据及早期评分属于过程记录；正式实验使用 `cspider_reference_checked` 和 `configs/cspider_evaluation.json`。完整验证集 Baseline 已完成，最新结果见 `experiments/cspider/base_model/validation/README.md`。

面向跨数据库中文 Text-to-SQL 的 Qwen 适配与优化。当前已完成数据准备、原模型 Baseline、首轮正式 SFT 与两组消融训练；首轮微调收益有限，消融评价已完成，单种子增益和剩余问题均按实记录。

## 数据版本与来源

- 官方入口：https://taolusi.github.io/CSpider-explorer/
- 官方目录：https://drive.google.com/drive/folders/1TxCUq1ydPuBdDdHF3MkHT-8zixluQuLa
- 固定数据包：`full_CSpider.zip`，109,744,506 字节。
- SHA256：`edea769706e91bd71741e61de30c41ab8da97b365e15eb492c02ed281f3ebaf8`。
- 官网声明数据许可为 CC BY-SA 4.0。发布衍生数据时保留署名、来源、许可和修改说明；原始 README 含 CSpider、Spider 及底层来源的引用要求。此记录不代表逐项核验底层数据库的权利。
- 核查日期：2026-11-28。原始包及解压文件保持不变，文件哈希记录于数据盘 `datasets/raw/cspider/source_manifest.json`。

## 首版数据策略

| 划分 | 原始样本 | 数据库 | 标准化样本 | 用于 SFT |
| --- | ---: | ---: | ---: | ---: |
| train | 8659 | 146 | 8597 | 8594 |
| dev | 1034 | 20 | 1034 | 0 |
| test | 2147 | 40 | 2147 | 0 |

三组数据库 ID 两两无交集。训练集删除 62 条同库、同问题、同 SQL 的完全重复项，再从 SFT 文件排除 3 条在固定 SQLite 环境中无法执行的参考 SQL。标准化训练文件仍保留这 3 条及状态，原始文件完整保留。

验证与测试各有 3 条完全重复项，均保留，固定官方评价分母。全部 206 个样本涉及的数据库都存在，Schema 表列名与实际数据库对应。训练集有 4 组同问题对应不同 SQL，只标记，不自动视为标签错误；见数据盘 `datasets/audit/cspider_v1/train_same_question_multiple_sql.json`。

参考 SQL 的全量执行结果：训练 8656/8659，验证 1034/1034，测试 2147/2147。这是数据核查结果，不是模型准确率。每条查询只读执行、设置超时并完整读取结果；SQLite 文本按原始字节读取，避免非 UTF-8 数据造成解码失败。未执行模型测试预测，也未根据测试集语义错误调整数据策略。数据无数据库交集不能保证预训练模型未见过公开基准，报告结果时需说明这一局限。

输入由中文任务要求、完整 Schema 和问题组成。Schema 使用真实表列名，保留类型、主键和外键，不读取样本行、不加入参考 SQL。输出保留原始 SQL，不做未验证的语义改写。`TABLE ...` 是提示词中的 Schema 描述，不是可执行 DDL。

## 目录

- 代码与小型报告：`/home/SFT_project/SchemaTune-Qwen/`。
- 原始数据与数据库：`/data/SchemaTune-Qwen/datasets/raw/cspider/`。
- 标准化数据：`/data/SchemaTune-Qwen/datasets/processed/cspider_v1/{train,dev,test}.jsonl`。
- SFT 数据：同目录 `train_sft.jsonl`、`train_alpaca.json`、`dataset_info.json`；仅注册训练集。
- 划分及过滤清单：`/data/SchemaTune-Qwen/datasets/splits/cspider_v1/`。
- 全量参考执行与 Schema 检查结果：`/data/SchemaTune-Qwen/datasets/audit/cspider_v1/`。

每个样本 ID 固定为官方划分和原始数组下标，支持从训练数据追溯到原始数据。`train.jsonl` 是去重后的标准化数据，`train_sft.jsonl` 才是排除不可执行标签后的训练候选，不能混淆。

| 名称 | 简单含义 | 项目里的用途 |
|---|---|---|
| **processed** | “处理过的” | 存放清洗、转换后的数据；对应的 `raw` 存原始数据 |
| **CSpider** | 中文 Text-to-SQL 数据集的名称 | 提供中文问题、参考 SQL 和数据库 |
| **SchemaTune-Qwen** | 我们的项目名 | Schema 指数据库结构，Tune 指微调，Qwen 是使用的模型 |
| **Alpaca** | 一种常用的指令微调数据格式 | 用 `instruction`、`input`、`output` 三个字段组织样本 |

## 复现数据处理

使用现有 Conda 环境，不重新安装依赖、不加载模型权重、不占用 GPU：

```bash
cd /home/SFT_project/SchemaTune-Qwen
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python preprocessing/fetch_cspider.py --data-root /data/SchemaTune-Qwen
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python preprocessing/prepare_cspider.py --data-root /data/SchemaTune-Qwen --report-dir experiments
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python preprocessing/inspect_lengths.py --data-root /data/SchemaTune-Qwen --model-path /data/qwen-project/models/Qwen3-4B-Instruct-2507 --report-dir experiments/cspider/sequence_lengths
```

下载脚本校验固定 SHA256；已有正确文件不会重复下载。预处理脚本检查解压路径、压缩包 CRC、原始文件是否被改动、字段完整性、Schema 和数据库覆盖、划分交集、完全重复项及参考 SQL 执行状态。执行时间字段随运行变化；处理后的训练及评价文件内容应保持一致。

## 接下来的验收

SQL 评价脚本已完成并通过正反例及验证集参考答案自检；原模型Baseline、正式SFT及两组消融均已完成验证集评价。开发中使用验证集；最终方案确定后统一运行测试集。默认使用 GPU 1、FP16，运行前检查资源。

训练最大长度待显存试跑后确定；长度报告使用模型原生 Chat Template，正式训练前还须核对 LLaMA Factory 模板。任何截断、额外筛选或 Schema 简化都应单独记为数据版本或实验。

## SQL 评价实现

实现位于 `evaluation/evaluate_sql.py`，用法、比较规则及局限见 [评价说明](evaluation/README.md)。已通过 21 项边界测试，以及验证集 1034 条参考 SQL 自检；结果见 `experiments/sql_evaluation_validation.json`。这些是评价器验证，不是模型效果。

输出本项目固定协议的 EX、可执行率及固定 Spider 实现的结构 EM。项目 EX 严格比较列顺序，不宣称与官方 EX 或 Test Suite Accuracy 相同；Spider EM 默认忽略条件值和 DISTINCT，不能单独证明答案正确。完整验证集 Baseline、首轮正式 SFT 和两组消融训练均已完成；消融最佳检查点评价已完成。

## 原模型五题试跑

已使用 GPU 1、FP16、固定贪心生成完成验证集前 5 条真实预测，配置见 `configs/base_inference.json`，脚本见 `inference/predict_sql.py`。原始可执行率 100%、项目 EX 80%、Spider EM 40%；不能视为完整 Baseline。运行记录和问题分析见 `experiments/base_dev_smoke_v2.json`，预测及逐题评分保存于 `/data/SchemaTune-Qwen/evaluations/base_dev_smoke_v2/`。

本次发现上游 EM 解析器不支持部分合法别名写法，以及一条参考 SQL 使用中文常量“法国”而数据库存储 `France`。需要先明确这些问题的评价处理策略，再运行全量 Baseline。未改写原始标签，未开展正式 SFT 或测试集评价。

别名兼容层已完成：同一批五题的原始 EM 保持 40%，新增规范化 EM 为 100%，EX 保持 80%。参考与预测使用相同的保守规范化规则，原始 SQL 和原始指标不覆盖。记录见 `experiments/base_dev_alias_evaluation.json`；中文常量与数据库不一致的问题待处理。

## 完整验证集 Baseline

原始 Qwen 已完成全部 1034 条验证样本：可执行率 97.10%，全量原始 EX 64.31%，来源一致子集 EX 67.00%（471/703，覆盖率 67.99%）。原始 EM 14.31%、别名规范化 EM 38.78%；后者仍有314条解析失败，不能只看 EM 判断模型能力。详细结果见 [Baseline 记录](experiments/cspider/base_model/validation/README.md)。正式 SFT 及消融已完成；最终测试集未使用。

## 当前训练长度

已按实际 `qwen3_nothink` 训练模板统计最新 5233 条训练数据：最大 3010 token，48 条超过 2048；当前确定 `cutoff_len=3072`。验证集最大 932。详见 [长度统计](experiments/cspider/sequence_lengths/README.md)。小样本过拟合和训练显存测试后续均已完成，以下为阶段记录。

## 小样本过拟合准备

已固定16道训练题（14个数据库、最长890 token），并创建 `configs/cspider/overfit/train.yaml`。现已在GPU1完成训练与Adapter加载验收；详见 [过拟合验收说明](experiments/cspider/overfit/README.md)。训练计划为单卡batch1、梯度累积4、20epochs，共80次更新。

## 小样本过拟合验收完成

固定16题训练20轮、80次更新后，EX由原模型12/16变为Adapter16/16，原始EM为16/16，Loss明显下降。仅证明训练链路与训练题记忆有效，不代表验证集提升。详情见 [验收结果](experiments/cspider/overfit/README.md)。长样本显存测试及正式全量SFT后续均已完成，当前进展见文首。

## 长样本训练显存验收

3010-token长样本下，默认分配器batch2连续10步通过；启用expandable_segments后batch3通过10步；batch4均OOM。正式训练推荐每卡batch2、梯度累积8（有效batch16）。实测摘要见 [训练显存记录](environment/training_memory_profile.json)；batch压力测试中间产物已清理。
