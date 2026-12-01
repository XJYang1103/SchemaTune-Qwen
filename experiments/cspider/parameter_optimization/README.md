# 有限参数优化：更低学习率与LoRA dropout

> 两组训练和自动评测均已完成，未超过旧最佳。学习率2e-5子集EX68.85%，dropout0.05子集EX68.14%；当前保留5e-5/dropout0。详见 [本轮结果与解释](results.md)。

## 依据与问题

当前最佳为原始输入、LoRA all/rank8/alpha16、lr5e-5：全量EX684/1034（66.15%），来源一致子集490/703（69.70%），可执行959/1034（92.75%）。此前lr1e-4降到5e-5后，全量净增15题、子集净增5题，但可执行仅增加2题。更低学习率值得检验，但不能预期一定解决字段/JOIN错误。

五组训练的最低验证Loss均在第1轮。当前最佳的验证Loss为0.22737→0.24836→0.27239，末轮比首轮高约19.8%；这提示后期泛化风险，不证明后两轮EX更差。dropout用于检验正则化是否有效，也可能导致适配不足。训练Loss变低不能代替验证SQL评价。

最佳模型仍有75条不可执行SQL：40条字段限定/归属/作用域、20条改写真实字段、7条缺表、2条缺字段、6条其他；另有275条可执行但EX错误。类别来自保守Schema词表规则，不是全部语义原因的证明。参数实验只能检验更新强度与泛化风险，不能保证根治Schema推理问题。

后两组新输入候选子集仅476、478题，没有超过原提示490题，所以本轮恢复原始提示/Schema，不继续叠加新指令。

## 本轮实验

| 实验 | 相对当前最佳的唯一训练变量 | 学习率 | LoRA dropout |
| --- | --- | ---: | ---: |
| 当前最佳对照 | — | 5e-5 | 0 |
| sft_learning_rate_2e_minus5 | 学习率 | 2e-5 | 0 |
| sft_dropout_0p05 | dropout | 5e-5 | 0.05 |

两组均从原始Qwen3-4B开始，不续训旧Adapter。固定5233条训练、703条验证Loss、1034条生成验证；LoRA all、rank8、alpha16、cutoff3072、batch2×累积8（单卡有效16）、3轮984次更新、cosine、warmup0.03、seed42、FP16及梯度检查点。独立缓存、expandable_segments:True。数据和配置哈希保存在summary.json。

预热、batch、调度、本轮选模频率均不改动。继续每轮验证并按最低验证Loss选择，较低学习率的最佳轮次可能后移，不能预设只取第1轮。保持原3轮cosine预算，避免把缩短训练计划与学习率一起改变。没有增加新实验的择优检查点数量。

## GPU与自动流程

初次检查时GPU0存在其他项目计算任务、GPU1空闲；正式启动前GPU0任务已结束，因此本轮实际为GPU1运行低学习率、GPU0运行dropout，两组已开始更新。运行器仅分配没有其他计算进程的V100：先用空闲卡，有第二张空闲卡则并行，否则顺序运行。不会把两张32GB视为单张64GB显存，不改变每卡batch，不停止已有任务。

`training/run_parameter_experiments.py` 只负责任务调度和流程串联，实际训练仍由LLaMA Factory完成。它自动执行：

1. 检查固定数据/配置哈希，等待空闲GPU，启动两组训练。
2. 读取实际trainer_state，选最低验证Loss对应的checkpoint，不预设第一轮。
3. 使用batch16、贪心、最多512新token生成完整1034题，训练完成后无需手动再启动推理。
4. 本轮GPU工作全部结束后，顺序执行10秒SQL超时评分，核查1034条参考执行正常及无缺失预测。
5. 与旧最佳、原模型复用已有相同输入的batch16结果作严格条件对照，保存修复/退步及错误类别。
6. 自动写入本目录summary.json和results.md。异常会保留failed状态和日志，不把缺失结果当有效分数。

已有当前最佳和原模型的预测无需重复生成。比较器继续核对输入/参考/数据库哈希、模板角色、生成设置、实际批次安排和评分规则。同型号V100可使用不同物理编号，位置差异单独记录。测试集完全不使用。

## 成功标准与后续决策

主要看703题来源一致EX，同时查看全量EX、可执行率、原始/规范化EM及正负案例。子集覆盖率67.99%，不是官方全量EX。保留全部失败分母。只有Loss或EM改善不算整体成功；EX略增但执行失败增加时，应报告取舍。单随机种子净增几题不证明稳定显著提升。

本轮先限制为两组，不同时搜索warmup、batch、rank、退火等。若有明确收益，再考虑一次复验或进一步分析；若仍无收益，就保留当前最佳并收敛，不无限搜索。验证题不得加入训练/偏好对，不用测试集选参数。

## 文件与进度

- 学习率配置：`configs/cspider/sft_learning_rate_2e_minus5/train.yaml`，第31行。
- dropout配置：`configs/cspider/sft_dropout_0p05/train.yaml`，第12行。
- 原始对照：`configs/cspider/sft_lower_learning_rate/train.yaml`。
- 调度与自动评价代码：`training/run_parameter_experiments.py`。
- 任务状态：本目录`summary.json`，含排队/训练/推理/评分/完成状态和实际PID。
- 每组训练记录：`experiments/cspider/<实验>/training/summary.json`。
- 实际训练与推理日志：`/data/SchemaTune-Qwen/outputs/cspider/<实验>/logs/{training,inference}.log`。
- 实际Adapter：`/data/SchemaTune-Qwen/outputs/cspider/<实验>/adapter/`。
- 逐题预测/评分：`/data/SchemaTune-Qwen/evaluations/cspider/<实验>/validation_batch16/`。
- 对照与错误分析：数据盘同实验下`comparisons/{current_best,base_model}/`和`error_analysis/`。

查看运行器总进度：

```bash
tail -f /data/SchemaTune-Qwen/outputs/cspider/parameter_optimization/runner.log
```

已有任务时不要重复执行运行器；它会拒绝覆盖输出。下一步由运行器自动完成训练和评价，再根据结果判断是否改善泛化退步。
