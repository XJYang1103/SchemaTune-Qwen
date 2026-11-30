# Schema忠实性：两组针对性训练

## 已观察到的问题

当前最佳低学习率模型在1034题中有75条SQL无法执行。保守Schema词表归类：40条字段存在但限定、所属表或作用域不对，20条把真实字段拼写改写，7条引用不存在的表，2条引用不存在的列，6条其他执行错误。这些归类不代表已证明全部语义原因。另有275条SQL可执行但EX不匹配，不能只优化可执行率。

真实案例：`cspider_dev_00071` 将PetType写成pet_type；`cspider_dev_00123` 将car_makers.Country写成CountryId；`cspider_dev_00095` 的错误JOIN虽能执行，但结果为空。验证案例仅用于分析错误，不加入训练。

## 实验设计

| 实验 | GPU | 相对控制的变化 | 直接检验的问题 |
| --- | ---: | --- | --- |
| sft_schema_rules（A） | 0 | 相对旧最佳，仅强化system中的Schema复制、字段归属、外键连接检查提示 | 明确提示能否减少字段改写及随意连接 |
| sft_qualified_schema（B） | 1 | 保持A的指令，进一步将Schema改为全限定列名和外键等式 | 表列所属关系显式化能否减少限定和连接错误 |

旧Schema已经包含字段、类型、主键、外键；B改变呈现方式，不声称补回缺失的Schema知识。规则写“优先依据外键”，并不禁止合法非外键连接、自连接或没有显式外键的Schema。提示是软约束，不会强制保证SQL合法。SQLite标识符大小写差异允许，当前关注改拼写、下划线和归属问题。

B的Schema示例（来自训练集department_management）：

```text
"department"."Department_ID" number PRIMARY KEY
"department"."Name" text
...
"management"."department_ID" = "department"."Department_ID"
```

以上省略号只用于文档展示；实际输入完整保留所有表列、字段类型、主键和外键，不使用数据库样本内容或答案提示。

两组均从原始Qwen3-4B-Instruct-2507开始，**不续训旧Adapter**。固定5233条训练、703条验证Loss、1034条完整生成评价，问题/SQL/ID/质量标记不变。LoRA all、rank8、alpha16、dropout0、lr5e-5、cosine、warmup0.03、3轮984次更新、seed42、FP16、梯度检查点、每卡batch2、累积8，有效batch16。两张卡各自独立训练一个实验，不使用DDP。

最大序列长度A3071、B3645；统一cutoff4096，均无截断。旧对照cutoff3072也未截断原数据，因此上限变化不改变旧数据的实际内容；动态padding不会把短题全部补齐到4096。B真实长样本更长，训练记录使用expandable_segments:True分配优化，需留意实际显存。各实验使用独立预处理缓存。

保持与旧对照相同的3轮cosine计划和每轮验证/保存，不直接延长训练；按最低验证Loss选检查点。A和B的Schema变化也会改变token数量和计算成本，不能把所有变化归因于模型结构或参数规模。

## 评价约定

训练完成后各自使用最佳Adapter，batch16、贪心生成、max_new_tokens512、SQL超时10秒，报告全量EX、703题来源一致EX（覆盖率67.99%）、可执行率、原始/规范化EM和修复/退步。

每组预先准备三份推理配置：

- `configs/cspider/<实验>/inference.json`：新模型与该组输入。
- `configs/cspider/<实验>/previous_model/inference.json`：旧最佳Adapter与完全相同的该组输入。
- `configs/cspider/<实验>/base_model/inference.json`：原模型与完全相同的该组输入。

用同提示的新旧模型对照区分重新训练收益与提示收益；旧提示下69.70%只作端到端参考。严格比较器只用于同提示配对，不能绕过输入/参考哈希检查来把不同提示说成完全相同条件。原模型同提示也单独报告。B与A的输入不同，跨组比较明确披露Schema格式差异。

本轮不读取测试数据，不用验证答案构造训练题、偏好对或Schema提示。验证Loss低或EM提高均不足以认定优化成功；单种子、小幅差异保守报告。

## 数据、配置与进度

- 数据脚本：`/home/SFT_project/SchemaTune-Qwen/preprocessing/prepare_schema_grounding.py`；`transform_input`不接收SQL。
- 原数据：`/data/SchemaTune-Qwen/datasets/processed/cspider_reference_checked/`，保持原样。
- 新数据：`/data/SchemaTune-Qwen/datasets/processed/{sft_schema_rules,sft_qualified_schema}/{training,validation}/`。
- 数据统计与原样本对照：`data/<实验>/{summary.json,details.jsonl,sample.json}`。
- 训练配置：`/home/SFT_project/SchemaTune-Qwen/configs/cspider/<实验>/train.yaml`。
- 训练记录：`/home/SFT_project/SchemaTune-Qwen/experiments/cspider/<实验>/training/summary.json`。
- 训练日志：`/data/SchemaTune-Qwen/outputs/cspider/<实验>/logs/training.log`。
- Adapter与检查点：`/data/SchemaTune-Qwen/outputs/cspider/<实验>/adapter/`。
- 两组进程、配置/数据哈希及评价计划：本目录 `summary.json`。

两组均已完成984次更新，最佳检查点均为checkpoint-328。现已启动六组同提示验证流程，任务状态及最终结果见 [评价记录](validation/summary.json)。勿重复执行训练或评价。终端查看日志（Ctrl+C仅退出查看）：

```bash
tail -f /data/SchemaTune-Qwen/outputs/cspider/sft_schema_rules/logs/training.log
tail -f /data/SchemaTune-Qwen/outputs/cspider/sft_qualified_schema/logs/training.log
```

完整复现须先运行数据脚本；已有实验目录拒绝覆盖：

```bash
cd /home/SFT_project/SchemaTune-Qwen
CUDA_VISIBLE_DEVICES= /home/xiejinyang/miniforge3/envs/llamafactory/bin/python preprocessing/prepare_schema_grounding.py --report-dir experiments/cspider/schema_grounding/data
CUDA_VISIBLE_DEVICES=0 HF_DATASETS_CACHE=/data/SchemaTune-Qwen/cache/sft_schema_rules/datasets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/xiejinyang/miniforge3/envs/llamafactory/bin/llamafactory-cli train configs/cspider/sft_schema_rules/train.yaml
CUDA_VISIBLE_DEVICES=1 HF_DATASETS_CACHE=/data/SchemaTune-Qwen/cache/sft_qualified_schema/datasets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/xiejinyang/miniforge3/envs/llamafactory/bin/llamafactory-cli train configs/cspider/sft_qualified_schema/train.yaml
```

配置中的最终Adapter目录在训练完成、导出最佳模型后才能用于推理。下一步：训练结束后统一评价两组最佳Adapter及匹配提示的对照模型，检查字段/JOIN错误是否减少，并同时统计新增退步。

## 本轮评价进度

双卡各自顺序生成新Adapter、旧最佳Adapter、原模型的完整1034题预测，全部生成结束后顺序评分并作同提示对照。

总日志：`/data/SchemaTune-Qwen/evaluations/cspider/schema_grounding/evaluation.log`。

运行脚本：`evaluation/evaluate_schema_grounding.py`。完成后自动保存 `validation/README.md` 和 `validation/summary.json`；异常会写入failed状态及日志，未完成时不报告分数。
