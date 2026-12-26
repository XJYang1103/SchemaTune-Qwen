# SchemaTune-Qwen

**基于 Qwen3-4B-Instruct-2507 的中文跨数据库 Text-to-SQL 项目。** 输入中文问题和数据库 Schema，输出一条可执行的 SQLite 查询。项目从 CSpider 数据质量审计开始，完成 LoRA-SFT、DPO、在线强化学习、双卡训练与自动评测，并保留了每个阶段的对照实验、失败案例和配置。

在 **40 个训练未见库、2,147 道 CSpider 测试题**上，使用统一的零样本提示模板和贪心解码，原始 Qwen 的执行准确率（EX）为 **53.52%**，LoRA-SFT 和 DPO 分别达到 **58.36%** 和 **59.94%**。按简历口径，**SFT → DPO → GAPO＋难度分层采样**在相同的 **10,640 条在线回答预算**下达到 **63.74%**，较原模型提高 **10.22 个百分点**。

[我做了什么](#我做了什么) · [任务与流程](#任务与流程) · [数据与审计](#数据与审计) · [训练实验](#训练实验) · [统一评测](#统一评测) · [分布式训练](#分布式训练) · [快速开始](#快速开始) · [复现与目录](#复现与目录) · [局限与来源](#局限与来源)

## 具体工作

- **数据治理。** 我编写了 CSpider 标准化和质量审计流程，检查训练、验证、测试的数据库是否重叠，执行参考 SQL，并与英文 Spider 核对表列、条件值和标注。从 8,659 条原始训练样本中筛出 5,233 条 SFT 数据，记录逐题筛选依据。[数据审计](#数据与审计)
- **SFT 与 DPO。** 我统一了训练和推理的消息角色，用 LLaMA Factory 跑通 LoRA-SFT，并用生成式 EX 比较检查点。针对表列错配、JOIN 错误和条件遗漏，我收集模型真实负例、构造针对性负例，复核偏好对，完成 DPO 与仅用优选答案追加 SFT 的对照。[训练实验](#训练实验)
- **在线强化学习。** 我把 SQLite 执行奖励接入 TRL，对比 GRPO 的不同起点及二元、三档和结构奖励，移植 GAPO-HDI 优势估计。针对同题四答经常同分的问题，我实现了按在线反馈更新难度的采样器，提高训练中有对有错的回答组占比。[难度采样器](training/sql_difficulty_sampler.py)
- **双卡训练。** 我在两张 V100 上跑通 DDP 和 DeepSpeed ZeRO-3，修复了 ZeRO-3 参考模型前向的执行轨迹缓存异常，并在相同有效批量下对照两种后端的吞吐和峰值显存。[分布式训练](#分布式训练)
- **自动评测与错误分析。** 我实现了双卡预测按样本 ID 合并，以及 SQLite 执行匹配（EX）、Spider 结构匹配（EM）和 SQL 可执行率的批量统计。逐题对照模型的修复与退步，追查表列选择、连接条件和评分兼容问题。[统一评测](#统一评测)

## 任务与流程

例如，输入的问题是「有多少位歌手？」并提供包含 `singer` 表的 Schema，模型应返回 `SELECT COUNT(*) FROM singer;`。实际输入包含任务指令、完整的表列与键关系以及中文问题。训练和推理使用相同的聊天角色，任务指令在 system，Schema 与问题在 user，SQL 在 assistant。参考 SQL 用于训练监督、执行奖励及离线评分。

```text
CSpider 原始数据 + Spider 来源核对
    → 按数据库隔离、去重、参考 SQL 执行审计
    → LoRA-SFT → 采样和复核偏好对 → DPO
    → 同题生成 4 条 SQL → SQLite 执行奖励 → GRPO / GAPO
    → 根据反馈更新采样难度 → 冻结权重 → 跨库验证与测试复评
```

技术栈包括 LLaMA Factory、PyTorch、Transformers、PEFT、TRL、Accelerate、SQLite、SQLGlot。主要双卡后训练使用 DDP，DeepSpeed ZeRO-3 用于独立工程对照。

## 数据与审计

沿用 CSpider 官方划分。标准化时检查三份数据的数据库 ID 交集，并核对 Schema 与实际库文件中的表、列是否对应。

| 划分 | 原始题数 | 数据库数 | 本项目用途 |
| --- | ---: | ---: | --- |
| 训练 | 8,659 | 146 | 5,233 条通过监督筛选，后续从训练来源构建偏好和 RL 题池 |
| 验证 | 1,034 | 20 | 开发与方案选择，另报 703 道来源一致题 |
| 测试 | 2,147 | 40 | 冻结权重后的跨库复评，另报 2,092 道来源一致题 |

从 **8,659 条**训练样本中剔除 **62 条重复样本、3 条参考 SQL 执行失败样本及 3,361 条跨语言标注不一致样本**，保留 **5,233 条**监督数据。英文 Spider 用于按原始序号、库 ID 和 SQL 核对来源。验证和测试均按全量题数计算指标。

- **翻译可能改变数据库实体。** 例如中文参考条件是 `country = '法国'`，库里存的是 `France`。还有将 `California` 本地化为「浙江」的记录，批量恢复英文值可能使中文问题与答案失配。处理方式是标记风险、保留原始结果，并分开报告来源一致子集。
- **同题多参考可能来自歧义或评分约定。** 有些参考只交换了输出列顺序，有些则改变排序或过滤。筛选时将这类训练样本隔离。可执行和来源一致只表示通过对应的质量规则。
- **参考与问题的语义需要复核。** 两个 SFT 候选共同失败的 163 道训练题里，审计后整理出 89 道可澄清的派生任务。比如原问题问山东航空，SQL 查美国航空，派生题改写问题以匹配 SQL，原题保持原样。

代码位于 [preprocessing/](preprocessing/)。划分、导出格式、质量标签和审计路径见[数据审计说明](experiments/cspider_reference_quality/README.md)，典型样本见 [Bad Case 记录](Bad_Case.md)。

## 训练实验

### 1. 基线与 LoRA-SFT

先用原始 Instruct 模型做零样本评测。首轮推理发现模型的默认生成配置启用了采样，随后显式指定贪心解码，并记录实际生成配置。训练侧同步修正了数据角色映射，使任务指令与 Schema 在训练、推理中进入相同位置。使用 16 道训练题做过拟合检查，确认训练、保存及重新加载链路正常，再用跨库验证衡量效果。

使用 **5,233 条**训练数据，LoRA 设置为 **r=8、α=16**，覆盖注意力 q/k/v/o 及 MLP 的 gate/up/down 投影，训练约 **1,651 万参数（0.41%）**。最终保留的 SFT 起点使用学习率 2e-5、3 轮、984 步，单卡 micro batch 为 2，梯度累积 8 次。最大训练长度 3,072 token，已核查所用样本的模板化长度。

| 遇到的问题 | 对照与处理 | 观察结果 |
| --- | --- | --- |
| 生成不存在的字段，如把 `pettype` 写成 `pet_type`，或把字段绑定到错表 | 比较学习率、仅训练 Q/V 与覆盖更多投影、Dropout，以及 Schema 规则提示和全限定列名 | 局部修复伴随其他退步。显式表列与规则提示未在来源一致验证上超过对应的旧 SFT。 |
| 学习率和 Dropout 对生成式验证的影响 | 在首轮消融中比较降低学习率和增加 Dropout | 两项改动均未带来首轮验证收益。 |
| 最低验证 Loss 的检查点不一定生成得最好 | 额外加载不同轮次的 Adapter，对同一验证集生成 SQL 并执行评分 | 2e-5 的第 3 轮来源一致 EX 高于第 1 轮，保留第 3 轮作为后续训练起点。 |
| 增加难题回放可能同时放大有风险的监督 | 用同背景数据和同回放预算比较普通回放与审计派生回放 | 全量验证 EX 分别为 64.12% 与 66.25%，但审计组的来源一致 EX 仍低于续训前起点，因此保留原 SFT。 |

相关记录见[检查点选择](experiments/cspider/checkpoint_selection/summary.json)、[Schema 对照](experiments/cspider/schema_grounding/validation/summary.json)和[审计回放](experiments/cspider/audited_replay/results.md)。

### 2. 偏好构造与 DPO

SFT 使用正确答案监督。为了区分易混淆的 SQL，对同一输入构造优选和劣选答案。负例既来自模型真实生成，也来自在正确查询上做受控改动，例如选错表列、连接错误或省略问题明确要求的过滤条件。

早期混合版有 699 对候选。即使训练日志中的偏好准确率较高，在统一验证集上，旧混合 DPO 的 EX 仍低于冻结 SFT。复核发现部分优选答案用连接后的行数替代实体数，部分构造负例还带有不必要的格式线索。后续筛掉语义不清和仅由评分协议判负的样本，统一 SQL 表达，平衡真实与构造负例，并保留仅用优选答案追加 SFT 的对照。

质控版共 **160 对**偏好数据，**118 对训练、42 对内部留出**。训练集真实和构造负例各 59 对。双卡 DPO 从同一个 SFT 起点初始化策略与冻结参考，学习率 5e-6、β=0.1，共训练 118 步。长输入的双分支前向曾触发 OOM，历史实验也比较过分卡放置策略与参考、预计算冻结参考概率等做法。双卡正式方案的测试 EX 为 **59.94%**，较基线提升 **6.42 个百分点**。偏好留出集用于诊断，它的题库可能已参与 SFT。

详细数据筛选和退步记录见[混合偏好实验](experiments/cspider/mixed_preference_training/results.md)和[偏好质控实验](experiments/cspider/preference_quality/results.md)。

### 3. 在线强化学习、奖励与难度采样

DPO 的信号来自固定偏好对。为了覆盖当前策略会生成的新错误，使用 TRL 让模型为每道题采样 **4 条 SQL（G=4）**，在对应训练数据库上执行，再比较参考结果。比较过直接从 Instruct 做 GRPO、128 题短 SFT 冷启动、完整 SFT 后做 RL，以及同一 SFT 起点继续监督训练。另实现**监督锚定**，在 GRPO 目标中加入参考 SQL 的 token 交叉熵。参考只进入奖励或监督分支。

| 问题 | 实验或改动 | 结果与取舍 |
| --- | --- | --- |
| 可执行但答错与执行失败在二元奖励下都得 0 | 三档奖励对前者给 0.1。结构部分奖励再按表列、条件、聚合等结构相似度加分，错误回答最高 0.3 | 在同一早期题池的统一测试复评中，二元、三档、结构奖励的 EX 分别为 **58.73%、58.31%、58.50%**。辅助反馈能区分部分同分错误，最终主线保留二元执行奖励。 |
| 早期题池缺少去重计数、嵌套和集合等结构 | 将 244 道题的题池扩至覆盖更均衡的 488 道题，比较不同回放比例、学习率、奖励和起点 | 定向回放能增加有分差的组，但有些实验的 EX 持平。之后从训练来源筛出 114 个库的 2,660 道在线训练候选。 |
| 同题四答中，正确和错误答案的数量经常不对称 | 在 TRL 中移植 **GAPO-HDI**。取覆盖半数奖励的最窄区间的中位数作优势基准 | 例如奖励为 `[0,0,0,1]` 时，GAPO 的任务优势集中于唯一正确答案。四答同分时任务优势仍为零。 |
| 二元执行奖励下约 **87%** 的四答组同分（G=4） | 用冻结 DPO 给 2,660 道题各采样 4 次估计难度，再按在线执行反馈动态更新。训练优先采模型有时答对、有时答错的题 | 固定每组 **10,640 条在线回答**的训练预算，二元奖励结合难度分层的 GAPO 测试 EX 达到 **63.74%**。 |

难度分层初始采样目标为易题、混合题、难题 **20% / 70% / 10%**，后续根据滚动执行反馈更新难度。每组使用同一合并 DPO 起点、二元奖励，完成 **1,330 步**和 **10,640 条在线训练回答**。前置探测另外生成 10,640 条 SQL，单独计入成本。

| 组别 | 有分差的四答组 | 占比 | 实际覆盖的不同训练题 |
| --- | ---: | ---: | ---: |
| A · GAPO＋原始采样 | 323 / 2,660 | 12.14% | 2,660 |
| B · GAPO＋难度分层 | 919 / 2,660 | 34.55% | 1,087 |
| C · GRPO＋难度分层 | 802 / 2,660 | 30.15% | 1,210 |

分层增加了有用的相对反馈，也提高了部分题目的重复采样频率。实现上，双卡数据预取曾导致题号与采样计划错位。改在实际生成前根据上一步同步反馈选题，每卡处理同一道题的完整四答组，并校验两卡题号。奖励侧显式固定 EOS、检测截断、保留完整 Schema，并对执行失败、结果为空或全 NULL 的参考 SQL 做准入检查。仍有单库结果偶合，例如错误的 `SELECT 0` 可能碰巧匹配值为 0 的正确聚合。

实现和证据见 [SQL 奖励](rewards/sql_execution_reward.py)、[结构相似度](rewards/sql_structure_similarity.py)、[TRL 训练器扩展](training/sql_policy_trainers.py)、[难度采样器](training/sql_difficulty_sampler.py)、[起点对照结果](experiments/cspider/starting_point_comparison/results.json)及[难度分层协议](experiments/cspider/dpo_difficulty_sampling/protocol.json)。

## 统一评测

评测入口按样本 ID 合并两张卡分片输出。固定提示模板、贪心解码、FP16、最多 512 个新 token。本轮统一复评使用 EOS 151645，并对所有模型应用相同的 10 秒 SQL 执行超时。

| 指标 | 计算口径 |
| --- | --- |
| EX | 预测与参考查询在 SQLite 上的结果值匹配率。严格对齐输出列顺序。参考 SQL 最外层有 `ORDER BY` 时比较行序，否则比较保留重复次数的结果多重集。 |
| EM | 固定 Spider 实现的 SQL 结构匹配。另保留别名规范化后的分数，便于区分解析兼容问题。 |
| SQL 可执行率 | 成功执行的单条只读查询占比。缺失输出、报错、超时与超限仍保留在分母。 |
| 来源一致子集 EX | 仅对预先标记为来源一致的参考子集计算，验证分母 703，测试分母 2,092。 |

合法 SQLite 查询可能因别名写法被 Spider 解析器拒绝。例如真实案例中的 `FROM singer s` 可以执行，原始 EM 解析失败。兼容层补齐简单别名的 `AS` 后另算规范化 EM，EX 仍使用原始查询。项目 EX 与官方 Spider EX、跨数据库实例的 Test Suite Accuracy 使用不同协议。

| 模型或训练路线 | 验证 EX | 测试 EX | 测试子集 EX |
| --- | ---: | ---: | ---: |
| 原始 Qwen3-4B-Instruct-2507 | 64.31% | 53.52% | 53.92% |
| LoRA-SFT | 65.96% | 58.36% | 58.56% |
| SFT → DPO（直接加载 Adapter） | 67.60% | 59.94% | 60.23% |
| 合并 DPO（在线 RL 的共同起点） | 67.79% | 59.90% | 60.18% |
| A · DPO → GAPO＋原始采样 | 67.50% | 60.41% | 60.66% |
| B · DPO → GAPO＋难度分层（简历口径） | 67.60% | **63.74%** | — |
| C · DPO → GRPO＋难度分层 | **67.79%** | 60.60% | 60.90% |

C 组在 A/B/C 三组中按验证集 EX 入选。简历列出的最高测试 EX 来自 B 组。逐题回归另外统计修复与退步，并结合 Bad Case 和训练曲线分析收益及失败原因。

原始实验记录见[统一基线与微调结果](experiments/cspider/formal_two_gpu/results.json)、[合并 DPO 评测](experiments/cspider/dpo_gapo/results.json)及[难度分层结果（含补充测试）](experiments/cspider/dpo_difficulty_sampling/results.json)。评分逻辑见 [evaluate_sql.py](evaluation/evaluate_sql.py)。

## 分布式训练

主要后训练在 **2×NVIDIA V100 32GB** 上使用 DDP。两卡各持有一份模型并同步梯度。ZeRO-3 单独完成 DPO 和 GAPO，分片保存模型参数、梯度和优化器状态，计算时按需聚合。

适配时遇到两个具体问题。每卡 micro batch 为 2 时，参考前向复用到不兼容的执行轨迹，导致队列为空，随后改在完整前向边界重置轨迹缓存。正式 GAPO 首次运行在第 1,136 步触发 FP16 优化器跳步，初始 loss scale 从 8,192 降至 512 后从冻结起点重新训练，成功轮完成 1,330 次更新。

**工程吞吐对照**使用全局有效 Batch = **8 条回答**，即两卡 × 每卡 micro batch × 梯度累积。每组执行 32 步，去掉前 4 步预热后按实际耗时计算，包含在线生成、SQL 执行奖励和参数更新。显存为两卡中较高的峰值已分配显存。

| 后端 | 每卡 Batch | 梯度累积 | 吞吐（回答/秒） | 峰值显存（GiB） |
| --- | ---: | ---: | ---: | ---: |
| DDP | 1 | 4 | **1.650** | **18.08** |
| ZeRO-3 原配置 | 1 | 4 | 0.429 | 21.75 |
| ZeRO-3 较大每卡 Batch | 2 | 2 | 0.692 | 21.75 |

将 ZeRO-3 每卡 Batch 从 1 调到 2 后，其自身吞吐提高 **61.4%**。当前 4B LoRA 配置下，DDP 的吞吐更高，主线采用 DDP。按简历口径，DDP GAPO 训练约 **98 分钟**。ZeRO-3 完整成功轮约 252 分钟，单卡峰值显存为 21.81 GiB，验证 EX 为 68.67%。

短程吞吐与完整训练耗时使用不同的统计范围。ZeRO-3 的完整轮耗时未计入失败轮，且其 DPO 起点与在线采样轨迹有差异，验证分差无法单独归因于分布式后端。详见 [ZeRO-3 适配和排错记录](experiments/cspider/deepspeed_zero3/plan.md)及[工程吞吐原始数据](experiments/cspider/deepspeed_zero3/benchmark_results.json)。

## 快速开始

### 环境和本地文件

- 实验环境为 Linux、Python 3.11、PyTorch 2.6.0＋CUDA 12.4、Transformers 4.56.2、PEFT 0.17.1 和 TRL 0.23.1。完整框架版本与 LLaMA Factory 固定提交见[环境清单](environment/release_versions.json)。ZeRO-3 对照另用 DeepSpeed 0.17.6 和 CUDA 12.4 工具链。
- 推理示例使用现有 Conda 环境 `llamafactory`，需要一张可用的 CUDA GPU。评分需要 SQLite、SQLGlot、NLTK 资源和数据库文件，依赖参见[评测环境清单](environment/evaluation_versions.json)。
- 仓库提供源码、配置和结果。数据、数据库、权重及大规模预测存于本地数据盘。换机器时请核对配置中的基座、Adapter、数据和输出路径。训练脚本与奖励函数中也有服务器路径，逐项见[复现说明](docs/复现.md)。

在新机器上先按上述清单配置 Python 3.11 和 CUDA 版 PyTorch，再安装对应 Transformers、PEFT、TRL、Accelerate、Datasets、SQLGlot 和 NLTK。SFT 使用 LLaMA Factory 0.9.4 的仓库固定提交。训练脚本还用到 PyYAML、Matplotlib 和 psutil。进入仓库后可以先运行文末的 CPU 评测器测试，接着用少量验证题确认模型加载和生成配置。

可在仓库根目录准备固定版本的基础数据及评分资源。以下命令会写入指定数据目录，其中第二步解包并标准化数据，第三步核对 Spider 来源并生成筛选后的训练文件。复现历史偏好、RL 题池或已有模型还需相应的本地数据清单和权重。

```bash
conda activate llamafactory
data_root="/data/SchemaTune-Qwen"

python preprocessing/fetch_cspider.py --data-root "$data_root"
python preprocessing/prepare_cspider.py --data-root "$data_root" \
  --report-dir "$data_root/reproduction/cspider_preparation"
python preprocessing/check_cspider_references.py --data-root "$data_root"
python evaluation/fetch_eval_resources.py --data-root "$data_root"
```

### 五题验通推理和评分

已有原始 Qwen 权重、冻结 DPO Adapter 和处理后的验证集时，可使用[默认冻结 DPO 配置](configs/release/final_dpo/inference.json)。先运行 5 道题确认生成与评分链路。

```bash
conda activate llamafactory
run_dir="/data/SchemaTune-Qwen/evaluations/cspider/readme_smoke/$(date +%Y%m%d_%H%M%S)"

python inference/predict_sql.py --limit 5 --output-dir "$run_dir"
python evaluation/evaluate_sql.py --split dev \
  --gold "$run_dir/evaluation_gold.jsonl" \
  --predictions "$run_dir/predictions.jsonl" \
  --output-dir "$run_dir/metrics" --timeout 10
```

生成输出包括 `predictions.jsonl`、`evaluation_gold.jsonl` 与 `run_config.json`。评分输出 `metrics/summary.json` 和 `metrics/details.jsonl`，分别保存汇总及逐题结果。正式评测用完整划分，五题试跑只用于确认链路。

## 复现与目录

**权重身份。** 默认推理使用原始 Qwen＋较早冻结的质控 DPO Adapter，见[发布清单](releases/final_dpo/manifest.json)。难度分层实验分支使用**合并后的双卡 DPO 基座＋该轮新训练的 GAPO Adapter**，见[对应测试配置](configs/cspider/dpo_difficulty_sampling/gapo_difficulty/test/rank_0/inference.json)。两组权重和测试记录分别存档。

### 重跑报告中的测试配置

下面两条生成命令分别在物理 GPU 0 和 1 运行。两路都成功后，合并预测并用固定测试划分评分。输出使用新建目录，现有实验记录可以保留复查。

```bash
conda activate llamafactory
cfg_dir="configs/cspider/dpo_difficulty_sampling/gapo_difficulty/test"
run_dir="/data/SchemaTune-Qwen/evaluations/cspider/reproduction/gapo_difficulty_$(date +%Y%m%d_%H%M%S)"

python inference/predict_sql.py --config "$cfg_dir/rank_0/inference.json" \
  --num-shards 2 --shard-index 0 --output-dir "$run_dir/rank_0" &
rank_0_pid=$!
python inference/predict_sql.py --config "$cfg_dir/rank_1/inference.json" \
  --num-shards 2 --shard-index 1 --output-dir "$run_dir/rank_1" &
rank_1_pid=$!

if wait "$rank_0_pid" && wait "$rank_1_pid"; then
  cat "$run_dir/rank_0/predictions.jsonl" "$run_dir/rank_1/predictions.jsonl" \
    > "$run_dir/predictions.jsonl"
  python evaluation/evaluate_sql.py --split test \
    --predictions "$run_dir/predictions.jsonl" \
    --output-dir "$run_dir/metrics" --timeout 10
fi
```

### 训练入口与仓库结构

| 要做什么 | 代码、配置与记录 |
| --- | --- |
| 准备样本、审计参考、构建偏好和 RL 题池 | [preprocessing/](preprocessing/) 中的下载、清洗、偏好构造和准入脚本 |
| 复现 SFT 和质控 DPO | 用 `llamafactory-cli train` 启动 [SFT 复现配置](configs/cspider/reproduction/sft/train.yaml)，用 [run_cached_reference_dpo.py](training/run_cached_reference_dpo.py) 启动 [DPO 复现配置](configs/cspider/reproduction/dpo/train.yaml)。已有输出时请先指定新的 `output_dir`。 |
| 双卡正式 DPO 和 RL | [run_ddp_dpo.py](training/run_ddp_dpo.py)、[run_grpo_pilot.py](training/run_grpo_pilot.py) 和 [正式配置](configs/cspider/formal_two_gpu/)。通过 `torchrun --standalone --nproc_per_node=2` 启动，`--config` 指定对应 YAML。 |
| 难度分层与 ZeRO-3 队列 | [难度分层协调器](training/run_sql_difficulty_experiments.py)、[ZeRO-3 协调器](training/run_deepspeed_experiments.py)及 [configs/cspider/](configs/cspider/)。协调器沿用实验目录，可复用结果。独立复跑请先隔离输出。 |
| 生成 SQL、执行评分、对齐模型输出 | [inference/](inference/)、[evaluation/](evaluation/) 与 [rewards/](rewards/) |
| 阅读原始结果和历史证据 | [experiments/](experiments/) 保存协议、结果、权重身份和训练曲线。[docs/](docs/) 保存[实验记录](docs/实验记录.md)、[复现说明](docs/复现.md)及历史交付材料。 |

评测器单元测试可使用 `python -m unittest discover -s evaluation -p test_evaluate_sql.py`，覆盖查询执行、结果比较、ID 对齐和分母处理。

## 局限与来源

- 当前结果来自单个训练种子，开发集也用于选择方案。测试成绩为冻结后的同一测试集复评，分层采样的小幅 EX 收益仍需多种子验证。
- CSpider 参考和审核后的偏好都是带质量标记的训练数据。来源一致仍可能有语义歧义，单库执行相等也可能由空结果或当前数据库内容偶合。报表保留全量指标、子集分母和逐题失败。
- 硬件对照适用于本项目的双 V100、4B LoRA 与当前生成负载。更大的模型、更长上下文和不同卡间互联下需要重新测试。

上游模型与数据来自 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)、[CSpider](https://taolusi.github.io/CSpider-explorer/)和 [Spider](https://github.com/taoyds/spider)。复用的 Spider 评分代码保留了[上游许可](evaluation/vendor/spider/LICENSE)及[固定提交和校验信息](evaluation/vendor/spider/SOURCE.json)。GAPO-HDI 移植参考 [GAPO 论文 v1](https://arxiv.org/html/2510.21830v1)和[作者固定版本实现](https://github.com/TsingZ0/verl-GAPO/tree/83fd2b2bad20ee271b8f6b2a39b8a0c7b101e473)。模型、数据与第三方代码各自遵循其来源说明，仓库根目录目前未提供统一许可证。
