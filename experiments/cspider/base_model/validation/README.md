# 原模型完整验证集 Baseline

模型：Qwen3-4B-Instruct-2507，未加载 Adapter，没有训练。验证集 1034 条、20 个数据库；未运行正式测试集。

| 指标 | 匹配数 / 分母 | 结果 |
| --- | ---: | ---: |
| 可执行率 | 1004 / 1034 | 97.10% |
| 全量原始 EX | 665 / 1034 | 64.31% |
| 来源一致子集 EX | 471 / 703 | 67.00% |
| 原始 Spider EM | 148 / 1034 | 14.31% |
| 别名规范化 EM | 401 / 1034 | 38.78% |

来源一致子集覆盖率为 67.99%。它是项目自定义筛选协议，不能当作官方全量成绩或与其他协议直接比较。来源一致不等于标签必然正确。

原始 EM 有 827 条预测解析失败；规范化后有 312 条预测解析失败、2 条参考解析失败。EM 的 0 分含评分器不支持的合法写法，暂作为辅助诊断。所有执行错误、缺失等仍保留在各自集合分母中；没有丢弃失败预测。

## 运行记录

- GPU 1，V100 32GB，FP16，batch=1，eager attention。
- 贪心生成，max_new_tokens=512，use_model_defaults=false。
- 生成耗时约 18.97 分钟（不含模型加载和评价），峰值已分配显存约 7.862 GiB。
- 1034 条均正常生成到 eos，没有达到长度上限；无缺失预测。
- 推理消息：system 为任务要求，user 为 Schema 和中文问题，不包含参考答案。

## 文件

数据盘目录：`/data/SchemaTune-Qwen/evaluations/cspider/base_model/validation/`。

- `predictions.jsonl`：原模型真实预测。
- `evaluation_gold.jsonl`：同一批参考答案和预先确定的质量标记。
- `run_config.json`：实际配置、模型来源、文件哈希、运行环境与耗时。
- `metrics/summary.json`：完整评分。
- `metrics/details.jsonl`：逐题结果及报错。
- 日志：`/data/SchemaTune-Qwen/evaluations/cspider/base_model/logs/validation/`。

代码：`inference/predict_sql.py`、`evaluation/evaluate_sql.py`；配置：`configs/base_inference.json`、`configs/cspider_evaluation.json`。

## 初步失败例子

- `cspider_dev_00017`：参考最大值是 MAX(capacity)，模型使用 MAX(Highest)，查询能执行但选错了聚合字段。
- `cspider_dev_00123` 等：引用不存在的 cm.CountryId，属于表列关联错误，SQL 执行失败。

这些只是少量具体例子，尚未完成全量错误分类。不能根据这几个例子直接判断主要错误占比。

下一步：分析有代表性的失败类型，再配置小样本 LoRA-SFT。推理 batch=4 可以在后续单独验证吞吐与 padding，再用于固定的后续实验；本轮配置不改。
