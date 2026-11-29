# 原模型 SQL 推理

`predict_sql.py` 使用现有本地 Qwen3-4B-Instruct-2507，单张 GPU 1、FP16、eager attention、逐条生成。默认配置位于 `configs/base_inference.json`，不加载 Adapter，不使用数据库内容或 few-shot 示例。

## 输入与生成

读取 `datasets/processed/cspider_v1/dev.jsonl`。`build_messages()` 只读取 `instruction` 和 `input`：前者作为 system，后者作为 user。使用模型原生 Chat Template，`add_generation_prompt=True` 表示开始生成 assistant 回答。参考 SQL 不进入模型输入。

固定 `do_sample=False`，采用贪心生成；`max_new_tokens=512` 仅限制新生成的答案长度，不是输入长度。`generated` 包含提示词，按 `input_length` 切片后只解码新 token。

## 当前五题试跑

```bash
cd /home/SFT_project/SchemaTune-Qwen
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python -u inference/predict_sql.py --limit 5 --output-dir /data/SchemaTune-Qwen/evaluations/base_dev_smoke_v2
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python evaluation/evaluate_sql.py --split dev --gold /data/SchemaTune-Qwen/evaluations/base_dev_smoke_v2/evaluation_gold.jsonl --predictions /data/SchemaTune-Qwen/evaluations/base_dev_smoke_v2/predictions.jsonl --output-dir /data/SchemaTune-Qwen/evaluations/base_dev_smoke_v2/metrics
```

这两个命令已使用的非空输出目录不会被覆盖；新的实验需使用新的目录。仅选择验证集前 5 条，用于接通“真实模型生成→评价”流程，不代表完整验证集 Baseline，也不具有数据库覆盖代表性。

## 输出

- `predictions.jsonl`：每条模型预测、样本 ID、输入和生成 token 数、耗时及停止原因。
- `evaluation_gold.jsonl`：本批对应的参考样本，只供评价端使用。
- `run_config.json`：实际模型版本、生成设置、输入及脚本哈希、运行环境、耗时和峰值显存；`completed=true` 表示生成完成。
- `metrics/summary.json`：本批 EX、EM 和可执行率。
- `metrics/details.jsonl`：逐题参考 SQL、预测 SQL 及评价结果。

不带 `--limit` 时处理全部输入，后续正式 Baseline 将使用相同提示词与生成设置，并保存到独立目录。当前只完成五题试跑，不自动开展全量实验。

首轮 `base_dev_smoke_v1` 曾触发 Transformers 的模型默认采样覆盖，已标记 `valid_for_baseline=false`，不用于结果对比。修正版通过 `use_model_defaults=False` 并显式传入 `do_sample=False` 固定贪心生成；正式采用 v2。

## 批量推理

现有脚本支持配置 `batch_size`（缺省1），使用左侧padding；统一按padding后的输入宽度截取回答，按每条EOS截去生成padding。OOM时自动减半重试并记录actual_batch_sizes和batch_size_changes。当前两模型均用batch16完成完整验证集，未降档。每题generation_seconds是本批耗时的均分估计，真实整轮耗时看run_config.json。正式结果入口见 `experiments/cspider/base_vs_sft/validation/README.md`。
