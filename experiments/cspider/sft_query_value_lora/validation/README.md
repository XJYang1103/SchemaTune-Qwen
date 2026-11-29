# 仅Q/V LoRA：完整验证集评价

采用最低验证Loss的第1轮 `checkpoint-328`。相同1034题，来源一致子集703题（覆盖率67.99%）；FP16、eager、batch16、固定贪心生成、最多512个新token、SQL超时10秒。测试集未使用。

| 指标 | 结果 |
| --- | ---: |
| 全量EX | 64.89%（671/1034） |
| 来源一致子集EX | 68.85%（484/703） |
| 可执行率 | 94.20%（974/1034） |
| 原始EM | 61.51% |
| 别名规范化EM | 61.51% |

相对首轮SFT：子集修复44题、退步45题，净变化-1题。小幅分差属于单随机种子的观测，不宣称显著稳定提升。

参考SQL全部正常执行；缺失预测0条，生成结束原因{"eos": 1034}，无OOM降档。生成耗时361.5秒，峰值已分配显存12.629GiB。

- 推理配置：`/home/SFT_project/SchemaTune-Qwen/configs/cspider/sft_query_value_lora/inference.json`
- 预测：`/data/SchemaTune-Qwen/evaluations/cspider/sft_query_value_lora/validation_batch16/predictions.jsonl`
- 评分明细：`/data/SchemaTune-Qwen/evaluations/cspider/sft_query_value_lora/validation_batch16/metrics_timeout10/details.jsonl`
- 对照：`/data/SchemaTune-Qwen/evaluations/cspider/sft_query_value_lora/comparisons/{base_model,first_sft}/`
- 相对首轮SFT的错误分类：`/data/SchemaTune-Qwen/evaluations/cspider/sft_query_value_lora/error_analysis/`

两张卡同为Tesla V100-PCIE-32GB；物理GPU编号仅记录运行位置。对照程序仍核对GPU型号、精度、输入、生成设置、批次安排、参考及数据库哈希、评分规则。EX为本项目协议，子集EX不等于官方指标；EM有解析器限制。
