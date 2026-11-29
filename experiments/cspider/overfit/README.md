# 固定16题 LoRA 过拟合验收

当前状态：已按用户确认的GPU1空闲状态启动并完成训练，过拟合验收通过。固定16道训练题的原模型和Adapter预测、评分均已完成。

## 样本

来源仅为已筛选训练集。固定 seed=42，取8条简单查询、8条包含 JOIN/GROUP BY/子查询等结构的查询，避免同库相同SQL重复抽取。共16题、14个数据库，最长890 token。不是按原模型答错情况挑题，不使用验证集或测试集。

样本：`/data/SchemaTune-Qwen/datasets/processed/cspider_reference_checked/overfit/reference.jsonl`；注册名：`cspider_overfit`。样本ID及长度在同目录 `manifest.json`。准备脚本：`preprocessing/prepare_overfit_samples.py`。

## 训练参数

配置：`configs/cspider/overfit/train.yaml`。

| 参数 | 当前值 | 用途 |
| --- | --- | --- |
| cutoff_len | 3072 | 沿用正式训练长度上限；当前16题实际均不超过890 |
| per_device_train_batch_size | 1 | 每次前后向一题，先验证训练链路 |
| gradient_accumulation_steps | 4 | 每4次前后向更新一次，单卡有效batch为4 |
| num_train_epochs | 20 | 有意反复学习这16题，验收记忆能力；共80次参数更新 |
| learning_rate | 2e-4 | 小样本过拟合用固定学习率，不直接当正式训练的最优值 |
| lora_rank / lora_alpha | 8 / 16 | 小规模LoRA；target=all，覆盖支持的线性层 |
| train_on_prompt | false | 仅对答案部分及相应结束标记计算监督Loss |

使用GPU1、FP16、梯度检查点，禁用FlashAttention；不使用量化、多卡或DeepSpeed。只保存最后Adapter，避免为80步练习积累多份检查点。

## 已执行的流程与复现命令

下列命令说明完整流程；本次按用户要求先训练，再对未修改的原始模型与Adapter各做一次同题推理。输出已存在，不要直接覆盖或重复训练。

```bash
cd /home/SFT_project/SchemaTune-Qwen

# 1. 保存原模型对同16道训练题的预测。
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python inference/predict_sql.py --config configs/cspider/overfit/base_model/inference.json --output-dir /data/SchemaTune-Qwen/evaluations/cspider/base_model/overfit

# 2. 进行LoRA-SFT；这里才会反向传播和更新参数。
CUDA_VISIBLE_DEVICES=1 /home/xiejinyang/miniforge3/envs/llamafactory/bin/llamafactory-cli train configs/cspider/overfit/train.yaml

# 3. 加载新Adapter，用相同参数回答同16题。
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python inference/predict_sql.py --config configs/cspider/overfit/lora_model/inference.json --output-dir /data/SchemaTune-Qwen/evaluations/cspider/lora_model/overfit

# 4. 分别评分。split=train说明这些是训练题，不是验证集成绩。
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python evaluation/evaluate_sql.py --split train --gold /data/SchemaTune-Qwen/datasets/processed/cspider_reference_checked/overfit/reference.jsonl --predictions /data/SchemaTune-Qwen/evaluations/cspider/base_model/overfit/predictions.jsonl --output-dir /data/SchemaTune-Qwen/evaluations/cspider/base_model/overfit/metrics
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python evaluation/evaluate_sql.py --split train --gold /data/SchemaTune-Qwen/datasets/processed/cspider_reference_checked/overfit/reference.jsonl --predictions /data/SchemaTune-Qwen/evaluations/cspider/lora_model/overfit/predictions.jsonl --output-dir /data/SchemaTune-Qwen/evaluations/cspider/lora_model/overfit/metrics
```

## 验收

1. 训练正常完成，Loss前后明显下降，无持续NaN等异常，Adapter保存并成功加载。
2. 检查相同训练题的输出与参考SQL，看是否能学会这批样本；已有答对的题不能拿来宣称新增提升。若未能学会，再针对结果调整轮数或查数据/标签。
3. 训练题成绩只证明记忆和链路有效，不证明跨数据库泛化。

本练习最长890 token，因此即使能运行，也不代表3010 token长样本的训练显存足够。下一阶段再用长样本试batch，确定正式配置。

## 本次实际结果

| 指标（同16道训练题） | 原模型 | Adapter |
| --- | ---: | ---: |
| 可执行率 | 100% | 100% |
| EX | 75%（12/16） | 100%（16/16） |
| 原始 EM | 25% | 100% |
| 别名规范化 EM | 37.5% | 100% |

训练完成20轮、80次更新，训练用时220.29秒。首步Loss约2.3407，末步日志显示0.0000（四舍五入，并非数学上严格为零）；全程平均train_loss约0.2017。Adapter保存并实际加载成功。

Adapter目录：`/data/SchemaTune-Qwen/outputs/cspider/overfit/adapter/`，其中 `training_loss.png` 为曲线，`trainer_log.jsonl` 为逐步Loss。原模型与Adapter结果分别在 `/data/SchemaTune-Qwen/evaluations/cspider/base_model/overfit/` 和 `/data/SchemaTune-Qwen/evaluations/cspider/lora_model/overfit/`。

结论仅限于训练链路与16题记忆能力。未做微调后的完整验证集评价；样本最长890 token，不代表3010 token长样本的显存验收通过。
