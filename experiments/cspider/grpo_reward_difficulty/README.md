# GRPO训练候选的奖励难度诊断

本轮从778条候选训练题中排除原64题pilot，在剩余714题中固定随机抽取128题，每题采样4次，共512条SQL。抽样覆盖75个训练来源数据库，未使用验证集或测试集。65题经过历史模型辅助审阅，63题仅通过来源和程序规则；这些身份均不代表人工确认的语义金标。

## 执行流程

1. 入口：`evaluation/audit_grpo_training_rewards.py`，记录抽样清单并安排两张GPU各处理64题、256个回答。
2. 复用`inference/predict_sql.py`加载冻结的merged-SFT基座，不加载新GRPO Adapter；推理batch=32，真实OOM才减半。
3. 采样设置与pilot保持相同：temperature=0.8、top_p=0.95、top_k=0、最多生成512 token，EOS为151645。两卡分别固定seed=42和43。
4. 每个回答仅执行一次分类，再映射为二元和三档奖励；两个方案比较的是同一批回答，不需要重复生成。
5. 按原问题重新聚合四个回答，统计执行全对、全错、部分正确，以及两种奖励的全同奖励组和有效组。参考执行或评分异常单独记录，不算作模型错误。

生成batch不同于pilot，随机数消费顺序也不同，本轮不声称逐条重现pilot。四个回答是独立采样的尝试，不保证内容互不重复。全部匹配只表示当前执行规则下匹配，仍可能存在结果偶合。

## 文件位置

- 样本与来源清单：`/data/SchemaTune-Qwen/datasets/processed/cspider_grpo/reward_difficulty_audit/{prompts.jsonl,manifest.json}`。
- 运行配置：`configs/cspider/grpo/reward_difficulty/gpu_0/inference.json`及`gpu_1/inference.json`。
- 运行阶段：本目录`summary.json`；两卡状态分别在`gpu_0/progress.json`和`gpu_1/progress.json`。
- 生成日志和预测：`/data/SchemaTune-Qwen/evaluations/cspider/grpo_reward_difficulty/`中的`gpu_0.log`、`gpu_1.log`及两卡子目录。
- 回答级评分：上述数据目录的`details.jsonl`，随评分进度写入。
- 问题级四答对照：本目录`groups.jsonl`，评分完成后生成。
- 最终统计与说明：本目录`metrics/summary.json`和`results.md`，完成后生成。
- 图：本目录`figures/`的题目难度、回答分类柱状图。本轮没有训练更新，因此没有Loss和梯度曲线。

## 如何看进度

```bash
tail -n 10 /data/SchemaTune-Qwen/evaluations/cspider/grpo_reward_difficulty/gpu_0.log
tail -n 10 /data/SchemaTune-Qwen/evaluations/cspider/grpo_reward_difficulty/gpu_1.log
cat /home/SFT_project/SchemaTune-Qwen/experiments/cspider/grpo_reward_difficulty/summary.json
```

运行脚本带互斥锁，已有运行记录时拒绝重复覆盖。所有保留的预测、评分和日志都是后续审计和复现需要的证据；不会产生临时模型权重。
