# 两组并行训练消融

## 完成结果

两组均已完成训练和完整验证集评价，均使用第1轮最佳检查点。统一1034题、703题子集、推理batch16、FP16、相同输入与贪心设置、SQL超时10秒。所有参考SQL执行正常、无缺失预测、无OOM降档。测试集未使用。

| 配置 | 全量EX（1034题） | 来源一致EX（703题） | 可执行率 | 原始EM | 规范化EM |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原模型 | 64.31%（665） | 67.00%（471） | 97.10% | 14.31% | 38.78% |
| 首轮SFT | 64.70%（669） | 68.99%（485） | 92.55% | 61.51% | 61.51% |
| 学习率减半 | 66.15%（684） | 69.70%（490） | 92.75% | 60.83% | 60.83% |
| 仅Q/V LoRA | 64.89%（671） | 68.85%（484） | 94.20% | 61.51% | 61.51% |

括号为答对题数；子集覆盖率67.99%，不能代替官方全量EX。

相对首轮SFT的逐题变化：

| 实验 | 全量修复/退步 | 子集修复/退步 | 执行错误修复/新增 | 剩余不可执行 |
| --- | ---: | ---: | ---: | ---: |
| 学习率减半 | 45 / 30 | 28 / 23 | 32 / 30 | 75 |
| 仅Q/V | 68 / 66 | 44 / 45 | 40 / 23 | 60 |

学习率减半组是本次EX最高配置：相对首轮全量净增15题、子集净增5题；相对原模型全量净增19题、子集净增19题。其验证Loss却高于首轮SFT，说明Loss和SQL执行成绩并非同一指标。EM略降也不能推翻EX的实际观测。

仅Q/V组减少了17条不可执行SQL，但子集净少答对1题：更容易执行不等于结果更正确。两组可执行率均低于原模型，字段忠实性问题仍未解决。当前只能报告单种子、小幅增益，不能宣称显著稳定提升。

真实例子：两组都修复了 `cspider_dev_00017` 的聚合字段选择（`max(highest)` 改为 `max(capacity)`）；两组也都在 `cspider_dev_00071` 把真实字段 `pettype` 改写成不存在的 `pet_type`，而首轮SFT这题正确。降低学习率或缩小LoRA范围均未消除字段改写。

两组相对原模型的子集修复/退步分别为88/69和87/74。逐题明细保存在数据盘各实验的 `comparisons/{base_model,first_sft}/details.jsonl`；错误分类基于首轮SFT作对照。

推理并行放在同型号V100的不同物理编号；对照程序校验型号和算法条件，单独记录GPU位置差异。评分在生成全部结束后顺序执行。

结果入口：

- [学习率减半评价](../sft_lower_learning_rate/validation/README.md)
- [仅Q/V评价](../sft_query_value_lora/validation/README.md)
- [汇总机器记录](summary.json)

下一步：以学习率减半组作为当前候选，审阅剩余字段名与JOIN错误，再确定一项训练集内的Schema忠实性改进；不延长相同训练，也不把验证题加入训练。


## 当前问题与假设

统一10秒超时复核后，首轮来源一致EX仅由67.00%升至68.99%，可执行率由97.10%降至92.55%。来源一致子集仍有71条退步；全量70条新增执行错误中68条与字段名、限定或作用域有关。第一轮后验证Loss上升。证据提示需要减少退步，但尚不能证明原因就是学习率或LoRA范围。

## 实验设计

| 实验 | 物理GPU | 学习率 | LoRA目标 | 相对原SFT唯一训练变量 |
| --- | ---: | --- | --- | --- |
| 已完成原SFT基线 | — | 1e-4 | all | — |
| sft_lower_learning_rate | 0 | 5e-5 | all | 学习率减半 |
| sft_query_value_lora | 1 | 1e-4 | q_proj,v_proj | LoRA作用范围 |

两张卡分别训练两个完整实验，不使用DDP或合并batch。均从原始Qwen3-4B开始，不加载旧Adapter。每卡batch2、累积8，有效batch16；3轮，约984次更新；相同5233条训练数据、703条验证Loss数据、seed42、rank8、alpha16、cosine、warmup0.03、FP16、梯度检查点和cutoff3072。每轮保存并按最低验证Loss选模，保留最佳和最后检查点。两个进程的预处理缓存分开，避免并发写缓存。

组B不能把“仅保留Q/V模块”和“参数总量减少”进一步分离，因此结论仅限于整个LoRA目标配置，不宣称证明MLP层是错误来源。

## 预先约定的判断标准

两组最佳Adapter都已用batch16生成完整1034题，统一10秒SQL超时。主要看703题来源一致EX，同时报告全量EX、可执行率、原始及规范化EM、修复与退步。当前SFT对照为485/703、全量669/1034、可执行957/1034；原模型分别为471/703、665/1034、1004/1034。

只有验证Loss下降或EM升高，不足以认定整体改善。一次随机种子的微小分差也不证明稳定显著提升。验证题不加入训练，正式测试集保持未使用。

其他改进方向：后续可以研究原始字段名约束、Schema表达或训练数据中相近表列的区分；本轮不同时改动这些因素，否则难以归因。

## 文件与复现

- configs/cspider/sft_lower_learning_rate/train.yaml
- configs/cspider/sft_query_value_lora/train.yaml
- experiments/cspider/<实验名>/training/summary.json：进程、GPU、配置及假设。
- /data/SchemaTune-Qwen/outputs/cspider/<实验名>/logs/training.log：实时日志。
- /data/SchemaTune-Qwen/outputs/cspider/<实验名>/adapter/：检查点及最终最佳Adapter。

在不同终端可分别复现（两组均已训练完成，不要重复执行）：

```bash
CUDA_VISIBLE_DEVICES=0 /home/xiejinyang/miniforge3/envs/llamafactory/bin/llamafactory-cli train /home/SFT_project/SchemaTune-Qwen/configs/cspider/sft_lower_learning_rate/train.yaml
CUDA_VISIBLE_DEVICES=1 /home/xiejinyang/miniforge3/envs/llamafactory/bin/llamafactory-cli train /home/SFT_project/SchemaTune-Qwen/configs/cspider/sft_query_value_lora/train.yaml
```

两组均已完成984次更新；学习率减半组耗时3小时28分，仅Q/V组耗时3小时4分。两组最低验证Loss均在checkpoint-328，之后两轮上升。各自最佳检查点评价已完成，完整结果见文首。

| 配置 | 第1轮验证Loss | 第2轮验证Loss | 第3轮验证Loss |
| --- | ---: | ---: | ---: |
| 原SFT | 0.221586 | 0.257622 | 0.289869 |
| 学习率减半 | 0.227367 | 0.248358 | 0.272393 |
| 仅Q/V | 0.225309 | 0.236362 | 0.246465 |
