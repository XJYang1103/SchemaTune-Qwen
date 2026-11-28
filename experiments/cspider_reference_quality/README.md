# CSpider 数据与评价的当前约定

当前有效数据：`/data/SchemaTune-Qwen/datasets/processed/cspider_reference_checked/`。原始包及旧版处理文件保留，不原地修改。

## 为什么不直接把“法国”全部改成 France

CSpider 中存在实体本地化，例如原始 California 被替换成“浙江”，不仅仅是翻译。把 SQL 恢复成英文值而不改问题会制造错误标签。当前不改问题、不改答案，也不根据模型预测修正参考。

使用 Spider 官网原始包（固定 SHA256 记录于下载脚本）按原始顺序、数据库 ID 和 SQL 词法核对。忽略非引用标识符大小写、空白与分号，保留所有条件值。常量或结构不一致者标记风险，不推测其含义。已锁定规则自动应用于测试参考文件，只保存质量标记，没有用测试内容调规则或运行模型测试。

| 用途 | 全部标准化样本 | 来源一致且满足相应规则的样本 |
| --- | ---: | ---: |
| training | 8597 | 5233 |
| validation | 1034 | 703 |
| test | 2147 | 2092 |

训练还排除不可执行标签和同问题不同 SQL 的风险分组；它们可能包含等价写法，当前保守排除而非断言都错。验证/测试始终保留官方全部样本，用单独子集分母报告 EX，不能把子集准确率说成全量准确率。

## 现在各文件做什么

每个划分目录的 `reference.jsonl` 是全量标准化样本及质量标记；`reliable_reference.jsonl` 是来源一致子集。training 下 `train_sft.jsonl`、`train_alpaca.json` 只包含 5233 条训练候选，`dataset_info.json` 注册名为 `cspider_reference_checked`。审计清单位于 `datasets/audit/cspider_reference_checked/<split>/details.jsonl`，汇总统一为 `summary.json`。

训练 Alpaca 导出现在显式包含 system：任务要求在 system，Schema 和问题在 user，与推理保持一致。旧版将 instruction 和 input 都映射到 user，因此新实验不要误用旧训练文件。

## 评分口径

- `execution_accuracy`：全量原始参考的项目 EX，保留作为辅助结果。
- `reliable_execution_subset.execution_accuracy`：按预先定义来源一致性筛出的子集 EX，同时必须报告 total、coverage。它作为当前执行效果主指标，但不能与官方全量 EX 直接比较。
- `spider_em`：原始上游结构评分。
- `spider_em_normalized`：别名规范化后评分，项目适配指标。它依然忽略条件值，不能代替 EX。复杂查询和被引用的输出别名保守跳过，不改变语义以追求分数。

固定数据与协议见 `configs/cspider_evaluation.json`。两种模型的比较必须同时使用相同文件、子集和生成参数；不要修改参考值、为错误预测回填答案或只统计能执行的预测。

## 已有五题重新评分

仅复用了已有预测，没有重新加载模型。新输出位于 `/data/SchemaTune-Qwen/evaluations/cspider/base_model/validation_first5/`：

- predictions.jsonl：原有真实预测。
- evaluation_gold.jsonl：同一批参考及质量标记。
- metrics/summary.json：全量原始 EX 80%、原始 EM 40%、别名规范化 EM 100%；来源一致子集 4/5，EX 为 4/4。
- metrics/details.jsonl：逐题状态、质量原因、原始及规范化评分。

第五题保留“法国”原标签，标记为不进入来源一致 EX 子集，不单独改成 France。五题数据不能代表完整验证集。

## 复现与后续完整 Baseline

```bash
cd /home/SFT_project/SchemaTune-Qwen
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python preprocessing/check_cspider_references.py
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python -u inference/predict_sql.py --output-dir /data/SchemaTune-Qwen/evaluations/cspider/base_model/validation
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python evaluation/evaluate_sql.py --split dev --gold /data/SchemaTune-Qwen/evaluations/cspider/base_model/validation/evaluation_gold.jsonl --predictions /data/SchemaTune-Qwen/evaluations/cspider/base_model/validation/predictions.jsonl --output-dir /data/SchemaTune-Qwen/evaluations/cspider/base_model/validation/metrics
```

这两条全量推理/评价命令是下一阶段操作，当前没有运行。默认配置已指向新参考数据；运行前检查 GPU 1 资源。训练建议 cutoff_len=4096，继承已有完整序列长度核查；具体显存和 batch 在小样本 SFT 时确定。

## 用户现在需要掌握

能说明“训练数据筛选”和“测试划分”不同；能解释来源一致子集的筛选依据、分母及局限；知道不应盲目恢复英文 SQL 常量；能找到质量标记，区分模型错误、参考答案问题和评分器解析失败。无需逐条维护下载、审计及格式转换。
