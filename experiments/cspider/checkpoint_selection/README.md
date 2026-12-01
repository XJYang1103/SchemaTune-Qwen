# 第1轮与第3轮检查点核查

> 三组核查已完成。lr2e-5第3轮来源一致EX70.13%，超过其第1轮；但全量EX65.76%低于此前最佳66.15%。最低Loss在两组中漏选了更高EX，详见 [结果与取舍](results.md)。

本轮不训练，只评价已保留的权重。三组配置：lr5e-5/dropout0、lr2e-5/dropout0、lr5e-5/dropout0.05。每组均给予checkpoint-328和checkpoint-984两个候选；复用已完成的第1轮结果，只新增三次第3轮完整验证。第二轮权重未保留，不能据此评价它。

核查问题：每轮最低验证Loss选出的第1轮，是否漏掉了第3轮更高的执行准确率。Loss用于参考SQL逐token预测；EX用于自由生成SQL结果，不能预设两者排名相同。

固定1034题、703题来源一致子集、原始提示、FP16、eager、batch16、贪心、max_new_tokens512、SQL超时10秒。输入、参考和数据库、实际批次及评分条件由现有compare_models.py严格核对；仅物理GPU位置可在同型号V100之间变化。参考SQL失败或缺失预测会阻止直接形成可信比较。所有失败保留分母，测试集不使用。

调度器只使用没有其他计算进程的GPU；两卡先并行生成两组，再用空闲卡生成第三组。全部生成完成后顺序评分，减少CPU竞争。结果写入本目录results.md和summary.json，并保留逐题修复/退步。若某组第3轮更高，只说明当前保留候选中最低Loss漏选，不等于证明第3轮总是更好；若没有，仍不能排除未保存时刻的更优检查点。

- 代码：`evaluation/evaluate_checkpoint_selection.py`；复用既有预测、评分和比较脚本。
- 配置：`configs/cspider/<实验>/checkpoint_selection/epoch_3/inference.json`。
- 实际预测/评分：`/data/SchemaTune-Qwen/evaluations/cspider/<实验>/checkpoint_selection/epoch_3/`。
- 对比：相邻`epoch_1_vs_epoch_3/`目录。
- 三组进度：本目录summary.json，包含排队、生成、评分、完成或失败状态及PID。
- 总日志：`/data/SchemaTune-Qwen/evaluations/cspider/checkpoint_selection/evaluation.log`。

```bash
tail -f /data/SchemaTune-Qwen/evaluations/cspider/checkpoint_selection/evaluation.log
```

当前任务不要重复启动，已有输出拒绝覆盖。下一步根据结果判断是否需要调整选模；保持相同候选数量，不据测试集选参数。
