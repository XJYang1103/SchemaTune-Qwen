# 偏好质量改进与DPO对照

本轮不增加随机全量采样，先修复现有监督风险与标签格式线索。旧数据和Adapter保持不变，最终测试未使用。

## 数据改进

- 逐项审阅104对自然偏好、196对JOIN/投影构造偏好（共300对候选，未声称全量699对独立人工认证）。自然审核保留97对，构造审核保留183对，之后继续执行核对、去重和配比选择。
- 自然05599的chosen将warm的3条关联错当多个产品，实际上仅1产品；04595将Men suits的2条关联错当两个事件，实际只有1事件。排除，不自动改原参考或制造正例。
- 构造02900等COUNT署名行不等于不同论文；02038先JOIN再LIMIT不等于先选前三家公司；04750日期文本相减不表示真实时长。业务含义歧义也保守隔离。
- 投影构造存在“只有负例加表限定符”的线索。简单单表双方统一限定写法，逐侧确认执行结果不变，再执行正负差异检查；修改记录保留。
- 每个问题最多1对；真实模型与构造负例在train/validation内各占一半。构造部分仅选实审JOIN/投影，限制单库数量；不把其他399对未纳入本轮类别的样本称为已证实错误。

最终160对/160道问题/90库：train118对、validation42对；真实负例80、构造80。沿用旧库划分，偏好训练与偏好留出无库交集；内部留出库此前可能参加基础SFT，不是最终未见库测试。数据仍为助手审阅银标。

数据：`/data/SchemaTune-Qwen/datasets/processed/cspider_preferences/quality_reviewed_v1/`；pairs.jsonl保留来源，audit.jsonl记全部699对去留，format_changes.jsonl记格式修改，manifest.json记文件哈希。

## 两个固定方案

| 组 | GPU | 学习率 | 数据/预算 |
| --- | ---: | ---: | --- |
| A：dpo_learning_rate_5e_minus6 | 0 | 5e-6 | 相同118对，16步约两遍 |
| B：dpo_learning_rate_1e_minus6 | 1 | 1e-6 | 相同118对，16步约两遍 |

共同冻结SFT起点与参考；sigmoid DPO、beta0.1、ftx0、LoRA all/r8/alpha16/dropout0、seed42、FP16 scale8192、cutoff3072、batch1/累积16，保持原设置。小数据每轮尾批可能不足16，按固定16步终点导出，不按分数挑检查点。

与旧DPO比较时，数据质量、分布、数量与步数（旧70步）一起改变，只能检验整体质控与训练策略；新A/B之间才是学习率单变量消融。更少数据不等于更高分，不宣称提前解决问题。

## 单卡执行与评价

为两卡各跑一个实验，固定参考按真实pairwise collator/micro1预计算全部参考logp，首/中/末核对在线值一致，随后移出GPU；训练cache miss报错，绝不退回原始Qwen。未改DPO目标、未重复显存压力测试。

训练前后均记录42对内部留出偏好准确率、chosen/rejected logp变化，避免只看训练末尾95%指标。初始FP32 LoRA策略与FP16合并参考有微小差异，初始偏好准确率不要求50%。

各新模型以batch32、FP16/eager、贪心512新token在固定1034题验证生成，SQL超时10秒，报告全量EX、703题来源一致EX、可执行率、原始及规范化EM、修复/退步。复用已有同协议冻结SFT/旧DPO预测，严格比较器核对输入/数据库/配置/实际batch；若不匹配必须处理，不绕过检查。独立最终测试仍保留。

## 入口

- 构建：preprocessing/refine_sql_preferences.py。
- 审阅：preprocessing/preference_quality_reviews.json与constructed_preference_quality_reviews.json。
- 训练：training/run_cached_reference_dpo.py；协调训练和评测：training/run_quality_preferences.py。
- 配置：configs/cspider/preference_quality/{dpo_learning_rate_5e_minus6,dpo_learning_rate_1e_minus6}/train.yaml。
- 进度：本目录summary.json及progress/；结果完成后写results.md。
