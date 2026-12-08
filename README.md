# SchemaTune-Qwen

基于Qwen3-4B-Instruct-2507的中文跨数据库Text-to-SQL项目：输入问题与完整Schema，生成SQLite SQL。覆盖数据核查、LoRA-SFT、消融、错误审计、偏好构造、DPO与保留测试评价。

## 最终测试

模型与生成/评分协议先冻结，再评价CSpider保留测试2147题、40个数据库。没有根据测试分数继续调参或更换检查点。

| 模型 | 测试全量EX | 测试来源一致EX | 可执行率 |
| --- | ---: | ---: | ---: |
| 原始Qwen | 53.47% (1148/2147) | 53.87% (1127/2092) | 97.90% |
| 选定SFT | 58.22% (1250/2147) | 58.41% (1222/2092) | 95.95% |
| 质控DPO | 59.48% (1277/2147) | 59.66% (1248/2092) | 95.99% |

本次测试：SFT较Base全量EX提高4.75个百分点；DPO较SFT再提高1.26个百分点，累计较Base提高6.01个百分点。DPO修复47题、退步20题；其可执行率仍低于Base，不宣称全面或跨种子稳定提升。

完整EM、子集覆盖率、修复/退步和运行条件见[最终测试结果](experiments/cspider/final_test/results.md)、[冻结协议](experiments/cspider/final_test/protocol.json)及[机器记录](experiments/cspider/final_test/summary.json)。项目EX不是官方Spider EX或Test Suite Accuracy。子集为预先固定来源一致规则筛选，不是人工金标，不能替代全量结果。

## 数据和技术栈

- 基座Qwen3-4B-Instruct-2507；LLaMA Factory 0.9.4、Transformers、PEFT/LoRA、TRL；V100 32GB、FP16/eager。固定版本见[环境清单](environment/release_versions.json)。
- CSpider原始train8659条；正式SFT5233条/145库；验证1034条/20库（来源一致703条）；保留测试2147条/40库。训练、验证、测试按数据库隔离。英文Spider用于来源核对，未作为新增英文SFT语料。
- 最终偏好版本160对/160问/90库，训练118对、内部留出42对，自然模型负例与程序构造各一半，仍为助手审核银标。内部留出库此前可能参加SFT，不是独立未见库测试。
- 代码与报告在本项目；数据、数据库、权重及大型输出在`/data/SchemaTune-Qwen`，不将大文件放入Git。

## 实验经过与选择

| 阶段 | 数据及对照 | 主要结论 |
| --- | --- | --- |
| Baseline与16题过拟合 | 原模型完整验证；固定16道训练题 | 训练链路能记住样本，不代替泛化验证 |
| 基础SFT与参数消融 | 同5233条；学习率、Q/V范围、dropout及检查点比较 | 小幅EX收益伴随退步；最低Loss不保证最高EX |
| Schema表达 | 同题同SQL，规则提示/全限定列；原模型和旧SFT补同提示对照 | 未超过既有候选 |
| 审计回放 | 同768背景+256次普通/派生回放，各128步 | 审计优于普通回放，但子集未超过起点 |
| 首轮偏好训练 | 547对；chosen-only SFT与DPO各70步 | DPO未超过冻结SFT |
| 偏好质控及学习率 | 118对、16步；5e-6 vs1e-6 | 验证集选择5e-6，原始数据/旧结果保留 |

最终SFT为lr2e-5第3轮，DPO从该SFT及同一冻结参考出发。质控DPO在验证集全量689/1034（66.63%）、来源一致498/703（70.84%）；同batch32冻结SFT为681/1034、494/703，仅是单次小幅改善。测试结果独立列于文首，不能混用验证分母。

## 复现入口

[本地复现说明](docs/REPRODUCE.md)包含数据来源、运行环境、实际提供的独立SFT/DPO配置、推理评分命令与绝对路径依赖。当前不是零配置安装包：只克隆代码不包含模型、数据库和历史采样来源，需保留或获取数据盘所列版本。已有输出拒绝覆盖。

| 目录 | 内容 |
| --- | --- |
| preprocessing | 数据清洗、来源核对、派生题与偏好构建、审核记录 |
| configs | 各阶段训练与推理配置；reproduction提供隔离输出的复现副本 |
| training | 实际调用LLaMA Factory的训练与协调入口 |
| inference | 原模型及Adapter的统一SQL生成 |
| evaluation | SQLite执行、固定Spider EM兼容、严格比较与最终测试协调 |
| experiments | 数据报告、实验结果、逐阶段指标与最终测试证据 |
| environment | 数据/评价环境和最终版本记录 |
| docs | 复现说明、讲解提纲及历史记录 |

## 局限与资料

单训练种子、多次验证选模、银标参考/偏好、公开基准预训练污染、单数据库执行偶合均限制结论。不宣称显著稳定提升；保留失败实验与新增退步，不将EM解析兼容改善当成纯语义收益。

- [Bad Case与注意事项](Bad_Case.md)
- [数据来源与评价约定](experiments/cspider_reference_quality/README.md)
- [偏好质控实验](experiments/cspider/preference_quality/results.md)
- [面试讲解与简历素材](docs/PROJECT_PRESENTATION.md)
- [历史阶段记录](docs/PROJECT_HISTORY.md)

CSpider官方入口：https://taolusi.github.io/CSpider-explorer/ 。官网声明CC BY-SA 4.0，保留CSpider/Spider及底层来源引用与派生修改说明；本地许可记录不代表逐项核验底层数据库权利。模型来源、数据SHA和框架版本均在各manifest中记录。本轮未发布到外部平台。
