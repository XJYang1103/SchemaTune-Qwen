# 降低学习率：训练结果

训练完成：984/984 次更新，3轮。训练耗时 3.47 小时。

| 轮次 | 验证Loss | checkpoint |
| --- | ---: | --- |
| 1 | 0.227367 | checkpoint-328 |
| 2 | 0.248358 | checkpoint-656 |
| 3 | 0.272393 | checkpoint-984 |

最佳检查点：`/data/SchemaTune-Qwen/outputs/cspider/sft_lower_learning_rate/adapter/checkpoint-328`，选取规则为每轮结束时的最低验证Loss。

第2、3轮验证Loss升高，因此生成评测使用第1轮检查点；不同配置的Loss高低不能替代SQL的EX评价。

训练配置：`/home/SFT_project/SchemaTune-Qwen/configs/cspider/sft_lower_learning_rate/train.yaml`。
训练日志：`/data/SchemaTune-Qwen/outputs/cspider/sft_lower_learning_rate/logs/training.log`。

实际训练结果和每轮Loss见同目录 `summary.json`。
