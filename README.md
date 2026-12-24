# SchemaTune-Qwen

用 **Qwen3-4B-Instruct-2507** 做中文跨库 Text-to-SQL。模型接收中文问题和数据库 Schema，生成一条 SQLite 查询。项目完成了 CSpider 数据审计、LoRA-SFT、DPO、在线强化学习、DDP 与 DeepSpeed 工程对照，以及按样本 ID 对齐的执行评测。

在 CSpider 的 **2,147 道测试题、40 个训练未见库**上，原始模型的执行准确率（EX）为 **53.52%**，LoRA-SFT 达到 **58.36%**，DPO 达到 **59.94%**。DDP 下从 DPO 继续做 **GAPO＋难度分层采样**，测试复评 EX 达到 **60.74%（1,304 / 2,147）**，较原模型高 **7.22 个百分点**。下文列出每个阶段的对照和结果。

## 我做了什么

| 阶段 | 实现与实验 |
| --- | --- |
| 数据治理 | 沿用 CSpider 的数据库隔离划分。去重、只读执行参考 SQL，并核对英文 Spider 来源，标记常量变化、结构变化和同题多答案风险。8,659 条训练样本经筛选后保留 **5,233 条**用于 SFT。 |
| 监督微调 | 用 LLaMA Factory 完成 LoRA-SFT（r=8、α=16，更新约 **0.41%** 参数）。比较学习率、Q/V 与更多投影模块、Dropout、Schema 表达和检查点，检查生成 EX 与可执行率。 |
| 偏好对齐 | 从模型生成和程序化构造中识别表列错配、JOIN 错误和条件遗漏。筛选出 **160 对偏好数据**，其中 118 对训练、42 对内部留出。使用同一 SFT 起点初始化策略与冻结参考，完成 DPO，并保留仅用优选答案继续 SFT 的对照。 |
| 在线强化学习 | 基于 TRL 接入 SQLite 执行奖励，比较直接 GRPO、小样本 SFT 冷启动、完整 SFT 后做 RL 和监督锚定。测试二元、三档与结构部分奖励，移植 GAPO-HDI 优势估计，并实现根据在线反馈更新的难度分层采样。 |
| 分布式训练 | 主要后训练在 **2×V100 32GB** 上使用 DDP。补跑 DeepSpeed ZeRO-3，处理参数聚合、梯度检查点、执行轨迹缓存和 FP16 跳步，记录不同配置的训练吞吐与峰值显存。 |
| 自动化评测 | 实现批量生成、双卡分片合并、SQLite 执行比较、Spider 结构匹配及逐题回归分析，分别追踪执行准确率、可执行率和结构匹配率。 |

数据库按训练、验证、测试划分为 **146 / 20 / 40 个互不重叠的库**。训练排除 62 条重复、3 条参考执行失败、3,353 条与来源 SQL 不一致及 8 条存在多答案风险的样本。英语 Spider 用于核对来源。原始数据保留，验证和测试分别按 **1,034、2,147** 道题计算全量指标，另报预先划定的来源一致子集（703、2,092 题）。详见[数据审计记录](experiments/cspider_reference_quality/README.md)和[实验记录](docs/实验记录.md)。

## 统一评测结果

各组使用零样本提示，在相同划分上贪心生成 SQL。EX 比较预测和参考的实际执行结果，检查列顺序，并按参考查询的外层排序规则比较行。缺失、执行失败和超时均计入全量分母。EM 使用仓库固定的 Spider 实现计算结构匹配。

| 模型或训练路线 | 验证 EX | 测试 EX | 测试来源一致子集 EX |
| --- | ---: | ---: | ---: |
| 原始 Qwen3-4B-Instruct-2507 | 64.31% | 53.52% | 53.92% |
| LoRA-SFT | 65.96% | 58.36% | 58.56% |
| SFT → DPO（直接加载 Adapter） | 67.60% | 59.94% | 60.23% |
| 合并 DPO（在线 RL 共同起点） | 67.79% | 59.90% | 60.18% |
| A · DPO → GAPO，原始采样 | 67.50% | 60.41% | 60.66% |
| B · DPO → GAPO，难度分层采样 | 67.60% | **60.74%** | **61.04%** |
| C · DPO → GRPO，难度分层采样 | **67.79%** | 60.60% | 60.90% |

DPO 直接加载和合并后的权重分别评测。合并 DPO 是这三组在线 RL 的实际起点。C 组按验证 EX 入选，B 组在训练冻结后补做测试，取得本项目最高的测试复评分数。B 相比 A 修复 59 道、退步 52 道，净增 7 道（**+0.33 个百分点**）。B 的测试 EM 为 **64.09%**，可执行率为 **95.58%**。这些是单训练种子、已用测试集上的复评数据，跨种子稳定性仍待验证。

结果来源包括[统一基线与微调评测](experiments/cspider/formal_two_gpu/results.json)、[合并 DPO 与追加 GAPO 评测](experiments/cspider/dpo_gapo/results.json)和[难度分层实验（含补充测试）](experiments/cspider/dpo_difficulty_sampling/results.json)。

## 为什么做奖励对照和难度采样

DPO 学习预先构造的偏好对。在线 RL 则由当前策略生成 SQL，并用执行结果为当下出现的错误提供反馈。二元奖励在结果匹配时给 1 分、其余给 0 分。每题生成 4 条 SQL 时，四答全对或全错会使组内任务优势全为零。

- **奖励消融**比较二元、三档和结构部分奖励。后两种向可执行但答错的 SQL 提供细分反馈，测试 EX 分别为 **58.31%、58.50%**，二元奖励为 **58.73%**。后续主线保留二元执行奖励。
- **GAPO-HDI** 将论文的优势估计方法移植到 TRL，以覆盖一半奖励的最窄区间中位数作为基准，调整已有分差组内的更新权重。四答同分时任务优势仍为零。实现见 [sql_policy_trainers.py](training/sql_policy_trainers.py)。方法来源见 [GAPO 论文 v1](https://arxiv.org/html/2510.21830v1)和[作者固定版本实现](https://github.com/TsingZ0/verl-GAPO/tree/83fd2b2bad20ee271b8f6b2a39b8a0c7b101e473)。
- **难度分层采样**先用冻结 DPO 对 2,660 道训练题各生成 4 条 SQL 估计难度。训练时根据近期执行反馈更新难度，优先抽取模型有时答对、有时答错的题，同时保留易题和难题。实现见 [sql_difficulty_sampler.py](training/sql_difficulty_sampler.py)，分层比例与更新规则见[实验协议](experiments/cspider/dpo_difficulty_sampling/protocol.json)。

三组从同一合并 DPO 初始化，沿用二元奖励和 G=4。每组训练 **1,330 步、10,640 条在线 SQL**。前置难度探测的 10,640 条 SQL 单独计入成本。

| 组别 | 有分差的四答组 | 占比 | 实际覆盖不同训练题 |
| --- | ---: | ---: | ---: |
| A · GAPO＋原始采样 | 323 / 2,660 | 12.14% | 2,660 |
| B · GAPO＋难度分层 | 919 / 2,660 | **34.55%** | 1,087 |
| C · GRPO＋难度分层 | 802 / 2,660 | 30.15% | 1,210 |

分层让模型在相同在线生成预算下获得了更多有区分度的反馈，也提高了部分题目的重复采样频率。本轮训练信号改善明显，最终 EX 的收益较小。

## DDP 与 DeepSpeed ZeRO-3 对照

使用 **2×V100 32GB、FP16、Qwen3-4B LoRA**，三组均固定全局有效 Batch 为 **8 条回答**。每组跑 32 步，去除前 4 步预热后统计吞吐。计时覆盖在线生成、执行奖励和参数更新，显存取两卡中较高的峰值已分配显存。

| 后端 | 每卡 Batch | 梯度累积 | 吞吐（回答/秒） | 峰值显存（GiB） |
| --- | ---: | ---: | ---: | ---: |
| DDP | 1 | 4 | **1.650** | **18.08** |
| ZeRO-3 原配置 | 1 | 4 | 0.429 | 21.75 |
| ZeRO-3 较大每卡 Batch | 2 | 2 | 0.692 | 21.75 |

ZeRO-3 自身调优后吞吐提高 **61.4%**，在这套硬件和任务下 DDP 吞吐更高。正式 DDP 原始采样 GAPO 轮约 **98 分钟**，峰值 **18.15 GiB**。ZeRO-3 完整 GAPO 成功轮约 **252 分钟**，峰值 **21.81 GiB**，其验证 EX 为 **68.67%**，测试 EX 未测。两套完整训练的起点和采样轨迹有差异，验证分差无法单独归因于后端。详见[ZeRO-3 实验记录](experiments/cspider/deepspeed_zero3/plan.md)和[吞吐原始数据](experiments/cspider/deepspeed_zero3/benchmark_results.json)。

## 运行与复现

现有环境使用 LLaMA Factory、PyTorch、Transformers、PEFT、TRL、Accelerate 和 SQLite，版本见[环境清单](environment/release_versions.json)。运行依赖本地 Qwen 权重、处理后的 CSpider 数据、SQLite 数据库和对应 Adapter。仓库中的配置包含服务器绝对路径，迁移时需要配置数据盘路径。

默认推理入口使用较早冻结的质控 DPO Adapter，身份见[发布清单](releases/final_dpo/manifest.json)。上表的 **60.74%** 对应另一组权重，即合并后的双卡 DPO 基座及本轮 GAPO Adapter，两者的路径已写入[难度分层 GAPO 配置](configs/cspider/dpo_difficulty_sampling/gapo_difficulty/test/rank_0/inference.json)。

在仓库根目录执行下列命令，可以使用默认冻结模型验证生成与评分链路。5 题输出用于确认流程，正式分数见上表。

```bash
conda activate llamafactory
run_dir="/data/SchemaTune-Qwen/evaluations/cspider/readme_smoke/$(date +%Y%m%d_%H%M%S)"
python inference/predict_sql.py --limit 5 --output-dir "$run_dir"
python evaluation/evaluate_sql.py --split dev \
  --gold "$run_dir/evaluation_gold.jsonl" \
  --predictions "$run_dir/predictions.jsonl" \
  --output-dir "$run_dir/metrics" --timeout 10
```

- 数据处理与质量筛选见 [preprocessing/](preprocessing/)。
- SFT、DPO 和在线 RL 配置见 [configs/](configs/)，难度分层实验入口见 [run_sql_difficulty_experiments.py](training/run_sql_difficulty_experiments.py)。
- 训练与历史冻结评测的复现命令见[本地复现说明](docs/复现.md)，主要实验配置及问题分析见[项目汇总](项目汇总.md)和[Bad Case 记录](Bad_Case.md)。

数据与模型来源为 [CSpider](https://taolusi.github.io/CSpider-explorer/)、[Spider](https://github.com/taoyds/spider)和 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)。
