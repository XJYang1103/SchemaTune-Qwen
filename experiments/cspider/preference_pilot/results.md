# 偏好训练8步小实验

两组8步完成；这是流程、显存与内部留出输出检查，不代表完整验证集收益。

| 组别 | 每卡batch | 累积 | 总运行秒 | 峰值已分配GiB |
| --- | ---: | ---: | ---: | ---: |
| chosen_sft | 2 | 8 | 104.16 | 13.265 |
| dpo | 2 | 8 | 225.28 | 30.824 |

三模型对同样7道偏好内部留出题做贪心推理，不使用最终测试。

| 模型 | 可执行 | EX正确 |
| --- | ---: | ---: |
| frozen_sft | 7/7 | 1/7 |
| chosen_sft | 7/7 | 1/7 |
| dpo | 7/7 | 1/7 |

Loss数值与逐步日志见summary.json.profiles。SFT与DPO目标不同，不能直接比较两种Loss大小。名义有效batch16，尾批可能较小；同起点、数据chosen重复次数及8步终点，不是等计算量实验。

冻结SFT哈希未变化。正式评估应使用完整1034题验证及703题来源一致子集；当前数据仅33对训练，不据此声称DPO泛化提升。

配置：configs/cspider/preference_pilot/{chosen_sft,dpo}/train.yaml。训练实际调用当前LLaMA Factory run_exp，额外回调只记录日志和显存，不改目标函数。

数据、权重、日志与预测保留；可再生专用数据缓存已清理。

## 数值稳定性与复现

DPO batch4实际OOM，统一回退batch2/累积8。默认FP16缩放尝试中DPO第3步grad_norm为NaN，不能作为稳定运行结果。两组均从冻结SFT重启，初始loss scale统一设8192，其余数据、lr5e-6和8步预算不变。最终所有Loss和梯度范数有限，8步均未被GradScaler跳过；首步因warmup学习率为0，不宣称有8次非零参数更新。

最终SFT Loss首末0.1278/0.1205、DPO为0.6935/0.6213，中间存在波动，不能只看首末值判断泛化；两种目标的Loss数值不能直接比较。DPO峰值已分配30.824GiB、保留31.152GiB，接近32GB上限，不能保证更长正式数据仍稳定。耗时含模型加载：SFT104秒、DPO225秒；失败和重试耗时另计。

三模型各7题可执行7/7、EX1/7；这批题来自困难训练样本的偏好内部留出，不代表1034题验证集，未发现此小样本EX增益。冻结SFT文件哈希未变。

实际入口为training/run_preference_pilot.py中的child()，其内部仍调用LLaMA Factory run_exp，只为Accelerator指定GradScaler初始缩放并加测量回调。单独复现时用`python training/run_preference_pilot.py --train configs/cspider/preference_pilot/dpo/train.yaml`，须先将配置输出目录改为新的明确目录；直接使用llamafactory-cli不会应用此运行时缩放设置。正式两组均保留training_conditions.json。

旧NaN尝试只保留日志、指标和必要证据，被替代的Adapter与可再生缓存已清理。下一步扩充多问题/多数据库的可靠偏好数据，再固定正式训练预算；不因这7题分数调参。
