# 两个候选的错误与训练覆盖诊断

> 诊断已完成：训练覆盖样本EX分别79.59%、79.49%，共同失败163题，混有真实错误与协议/参考问题，详见 [诊断结果](results.md)。下一轮训练数据尚未修改。

目标是确定下一轮数据改进依据：先复用验证集预测比较lr5e-5第1轮（全量EX最高）和lr2e-5第3轮（来源一致EX最高），再分别检查其对相同1024条训练样本的拟合。不是新训练，不使用测试集。

## 诊断设计

- 已有验证结果不重复生成，直接统计全量/来源一致子集中的WHERE、JOIN、GROUP BY成绩，以及执行错误和修复/退步。关键词类型可重叠，不能相加当作互斥原因。
- 训练样本固定seed42，覆盖145个训练数据库及779个数据库×WHERE/JOIN/GROUP BY组合层，每层至少一题，再随机补齐1024条。只使用现有5233条筛选训练数据，问题/SQL/质量标记不变。
- 抽样偏向覆盖，不是训练总体的无偏样本；仅作拟合与错误诊断，不能以训练高分证明泛化提升。训练库与验证库无交集，但训练数据已被模型见过。
- 两模型使用相同样本和顺序，按输入长度排序减少padding。从batch32起步，现有predict_sql.py遇OOM自动32→16→8减半。记录实际batch、峰值显存和耗时，不预先退回小batch。
- GPU0跑旧候选checkpoint-328，GPU1跑新候选checkpoint-984，均FP16、eager、贪心、max_new_tokens512。原训练答案最长149token，不存在参考答案本身超过512的限制问题。
- 生成全部完成后顺序执行训练样本SQL评分，SQL超时10秒，失败保留分母。参考失败/缺失预测先复核，不直接归因于模型；不同batch回退安排会在结果中披露。
- 训练诊断使用batch32起步，既有验证使用batch16、题目分布也不同；两者差距只是诊断线索，不是严格同分布的泛化差值。

## 文件与进度

- 可复现流程：`evaluation/diagnose_candidates.py`。
- 诊断数据：`/data/SchemaTune-Qwen/datasets/processed/cspider_training_diagnostics/{reference.jsonl,manifest.json}`。
- 推理配置：`configs/cspider/candidate_diagnostics/{best_full_ex,best_subset_ex}/inference.json`。
- 训练库拟合进度：本目录`<候选>/progress.json`，包括GPU、PID与日志；总任务状态为`summary.json`。
- 已有验证错误统计：本目录`validation/`；训练分组结果：`training_sample/`；覆盖变化：`data_coverage/summary.json`。
- 预测与评分：`/data/SchemaTune-Qwen/evaluations/cspider/candidate_diagnostics/<候选>/training_sample/`。
- 总日志：`/data/SchemaTune-Qwen/evaluations/cspider/candidate_diagnostics/diagnostics.log`；单模型相邻`inference.log`可查看逐批进度。

```bash
tail -f /data/SchemaTune-Qwen/evaluations/cspider/candidate_diagnostics/best_full_ex/inference.log
tail -f /data/SchemaTune-Qwen/evaluations/cspider/candidate_diagnostics/best_subset_ex/inference.log
```

完成后自动保存results.md和summary.json。若训练样本也存在系统性选列/JOIN错误，优先核查相应训练监督与覆盖；若训练拟合高而验证差，优先研究跨Schema迁移和质量，而非继续降低训练Loss。两种结果都不能单独证明唯一原因。
