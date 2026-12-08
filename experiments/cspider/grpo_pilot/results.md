# GRPO八步试跑完成

两组从同一merged-SFT起点各训练8步，梯度有限、无FP16跳步；保存Adapter并从merged底座重新加载、生成检查通过。未进行完整验证，不能宣布三档奖励优于二元。

| 组别 | 含加载及重载耗时 | 峰值已分配 | 采样SQL | 涉及题数 | 执行匹配 | 零方差组 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| binary | 233.40秒 | 18.057GiB | 128 | 32 | 115/128 | 25/32 |
| tiered | 233.45秒 | 18.057GiB | 128 | 32 | 116/128 | 25/32 |

这是训练期间在线响应，不是独立测试结果。仅差1条响应不支持性能排序；两者都只有7/32组有相对奖励差异，说明当前试跑题偏容易，0.1没有在这批数据增加有效组数量。零截断并不证明512上限适合所有正式样本。

## 曲线怎么读

横轴是优化器步，纵轴分别为Loss、裁剪前grad_norm、reward、KL和全同奖励组比例。各mode/curves/保留原始8点，无平滑。

- loss.png为0水平线：Trainer日志将Loss四舍五入到4位小数，GRPO组优势也可能数值相抵；不能由此断言没有学习。
- gradient_norm.png：第2—5步、第7步有明确非零有限梯度；第1步全组正确且初始KL为0，梯度为0。第6/8步全组正确，梯度很小，可能主要来自KL。两组LoRA B范数从0变为约0.00552，权重确实更新。
- zero_variance_groups.png：多步达到1，代表当次四组没有相对奖励信号，并非本身报错。应结合更广候选试采样决定正式数据难度，不能用高训练奖励代替泛化。
- reward.png：A/B量纲不同，不能直接比谁奖励更高；看执行匹配及独立生成EX。
- kl.png：本轮保持很小，不能据8步推断长训练永远稳定。

## 已修复的工程问题

首次两组在首个反向传播报Loss无grad_fn、checkpoint输入无梯度。TRL工具会不带kwargs重新启用checkpoint，导致冻结底座与LoRA衔接异常。入口显式保留非reentrant设置并启用输入梯度钩子后，从相同起点重启，未修改奖励或模型参数范围。失败只保留必要训练日志与previous_failure.json，不作为有效结果。

## 证据与限制

训练入口training/run_grpo_pilot.py；配置configs/cspider/grpo/pilot/{binary,tiered}/train.yaml；原始训练日志、reward_trace.jsonl、training_profile.json、identity.json、reload_check.json在/data/SchemaTune-Qwen/outputs/cspider/grpo_pilot/{binary,tiered}/。

合并身份及文件哈希见merge/summary.json。合并前后三探针logp均值差异约0.0218—0.0586，FP16不逐位等价，因此正式效果比较需重新生成merged-SFT基线，且新Adapter必须加载在该merged路径而非原始Qwen。

下一步先统计更广训练候选的组内奖励分布，固定正式数据与预算，再做完整验证对照；本轮不运行旧测试集。没有为了画曲线重复训练。
