# 原模型与首轮SFT：完整验证集对比

使用最低验证Loss的第一轮 checkpoint-328。两模型均重新以推理batch=16、FP16、eager、相同系统指令与输入、贪心生成、max_new_tokens=512运行；同1034题、同703题来源一致子集、同评价器与SQL比较规则，SQL超时统一为10秒。旧3秒结果中出现参考SQL超时，当前以10秒重评为准。对比脚本核对输入、数据库、生成配置、批次安排和质量标记均一致。测试集未运行。

## 结果

| 指标 | 原模型 | 最佳SFT Adapter | 变化（百分点） |
| --- | ---: | ---: | ---: |
| 可执行率 | 97.10%（1004/1034） | 92.55%（957/1034） | -4.55 |
| 全量原始EX | 64.31%（665/1034） | 64.70%（669/1034） | +0.39 |
| 来源一致子集EX | 67.00%（471/703） | 68.99%（485/703） | +1.99 |
| 原始EM | 14.31% | 61.51% | +47.20 |
| 别名规范化EM | 38.78% | 61.51% | +22.73 |

子集覆盖率67.99%，不能作为官方全量EX。规范化EM中，原模型有312条预测解析失败、2条参考解析失败；SFT有87条预测解析失败、2条参考解析失败。EM改善包含解析兼容/输出风格的变化，不能直接等同于执行准确率提升。没有进行显著性检验，子集+1.99个百分点只是本次观测值，不宣称稳定显著提升。

## 修复与退步

| 范围 | 修复（错→对） | 退步（对→错） | 保持正确 | 仍不匹配 |
| --- | ---: | ---: | ---: | ---: |
| 全量1034题 | 114 | 110 | 555 | 255 |
| 来源一致703题 | 85 | 71 | 400 | 147 |

结论：模型确实改变了答题行为，部分Schema理解改善，但退步抵消了大量收益，且执行失败由30题增至77题。首轮尚不能认定为整体稳定提升。保留正反结果，不调整既定参考或评分规则来追求更高分数。

## 真实案例

- 修复 `cspider_dev_00018`：参考是从stadium按average排序取一条；原模型凭空引入concert和2023年，SFT生成了参考查询。
- 退步 `cspider_dev_00009`：原模型保留DISTINCT，SFT漏掉DISTINCT，重复结果不匹配。
- 协议不匹配 `cspider_dev_00011`：参考按country、count输出，SFT交换列顺序。SQL可执行，但当前严格列顺序协议判EX不匹配；不应笼统描述为SQL语法错误。

以上仅为具体例子，不代表已统计出所有失败原因的占比。

## 文件与复现

- 原模型：`/data/SchemaTune-Qwen/evaluations/cspider/base_model/validation_batch16/`。
- SFT：`/data/SchemaTune-Qwen/evaluations/cspider/sft_model/validation_batch16/`。
- 对比明细：`/data/SchemaTune-Qwen/evaluations/cspider/base_vs_sft/validation_timeout10/details.jsonl`。
- 对比代码：`evaluation/compare_models.py`。
- 推理配置：`configs/cspider/base_model/inference.json`、`configs/cspider/sft/inference.json`。

单题版SFT在用户要求优先大batch后中断，旧目录 `sft_model/validation/` 的部分预测不作为最终结果。本次两模型均完整重跑batch16，均无OOM降档、1034条全部正常到EOS。原模型生成约5分40秒，SFT约6分30秒，峰值显存分别约12.62、12.65GiB。原模型batch1的1138秒降至本次340秒，约3.34倍生成吞吐；这只是本批数据的运行结果，不保证所有数据都有同样加速。

```bash
cd /home/SFT_project/SchemaTune-Qwen
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python evaluation/compare_models.py --baseline /data/SchemaTune-Qwen/evaluations/cspider/base_model/validation_batch16 --candidate /data/SchemaTune-Qwen/evaluations/cspider/sft_model/validation_batch16 --metrics-dir-name metrics_timeout10 --output-dir /data/SchemaTune-Qwen/evaluations/cspider/base_vs_sft/validation_timeout10
```

输出已存在，以上只展示复现命令，不要直接覆盖。来源一致子集的71条退步与新增执行错误已归类，见 `experiments/cspider/error_analysis/README.md`；后续两组消融记录于 `experiments/cspider/training_ablations/README.md`。
