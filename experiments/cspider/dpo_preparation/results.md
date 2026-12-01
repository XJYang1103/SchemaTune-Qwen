# DPO前置准备结果

四项已完成至小样本实验就绪，尚未启动正式DPO训练。最终测试集未使用。

| 前置项 | 实际产物 | 状态 |
| --- | --- | --- |
| 冻结SFT | lr2e-5第3轮Adapter只读副本、哈希、源配置快照、完整历史验证记录 | 已完成 |
| 偏好规则与种子数据 | 87题候选池，三次采样加历史贪心，逐条复核后44对/31题 | 小实验就绪 |
| 策略与参考身份 | 当前框架实际加载；参考梯度0、无共享存储，初始概率与SFT接近且区别于原始Qwen | 已核验 |
| 三方对照 | 冻结SFT、相同chosen的追加SFT、DPO配置；固定起点和8步流程预算 | 已配置，未训练 |

## 起点与身份

冻结副本：`/data/SchemaTune-Qwen/frozen/cspider/sft_reference/adapter/`。不是在源目录继续写入。沿用既定来源一致EX主指标选定lr2e-5/checkpoint-984；完整同batch32验证为全量681/1034（65.86%）、来源一致494/703（70.27%）、可执行969/1034（93.71%）。这是历史验证结果复用，不是本次新生成的完整验证；历史未保存Adapter哈希，边界已记录。

实际核验使用LLaMA Factory0.9.4、Transformers4.56.2、PEFT0.17.1、PyTorch2.6.0+cu124。策略有16515072个LoRA可训练参数，参考0个；两者不共享参数存储。三道探针的策略/参考平均绝对token log概率差为0.0021—0.0055，而参考/关闭Adapter后的原模型差为2.58—4.98。只读参考会在框架中合并为FP16权重，允许数值误差，不要求逐位相同。该核验未进行优化器更新。

显式指定ref_model和ref_model_adapters，避免框架在未指定参考时通过disable_adapter退回原始Qwen。身份核验约83秒、峰值15.31GiB。

## 偏好种子数据

初始87道派生训练题，含相似SQL的不同问句，不把候选数当成问题数。按来源训练数据库预先固定偏好训练/留出划分，候选生成后追加隔离5道有名称集合/实体集合或过敏原含义风险的题；采样原始输出保留，未为扩大样本而加入待复核项。

三次采样共261条新响应，另复用87条同源SFT历史贪心响应；SQL规范化去重后197条不同候选记录。最终44对覆盖31题：训练33对/24题，留出11对/7题。留出数据库与偏好训练数据库无交集，但这些数据库曾用于SFT，因此它不是未见库泛化测试。

偏好类型：16对确定执行错误，28对逐条记录理由的语义错误。每题最多2对，参考必须可执行且结果非空；纯列顺序协议差异不当成语义负例，结果相同也不证明语义正确。语义审核由助手完成，非独立人工认证。其余候选及排除理由在candidate_audit.jsonl；逐条语义复核记录在preprocessing/sql_preference_reviews.json。

真实例子：

- 审计长问题：chosen选择Comptroller，rejected选择Attorney_General；两条都可执行，但查询对象不同。
- 年龄不超过30岁：chosen为Age<=30，rejected为Age<30，漏掉边界。
- American Airlines问题：rejected将公司名称条件换成航司国家US/USA，混淆公司与国家。

实际框架注册表、Alpaca转换器及PairwiseDatasetProcessor均已用于检查。训练最大1163 token、留出最大468，均未截断；提示词labels为-100，只计算响应损失；chosen-only SFT的数据与DPO逐对chosen一致，包括重复次数。

数据路径：`/data/SchemaTune-Qwen/datasets/processed/cspider_preferences/pilot/`。其中train_preference.json/validation_preference.json为DPO，train_chosen_sft.json/validation_chosen_sft.json为追加SFT，pairs.jsonl保留来源与理由，dataset_info.json用于框架注册。

44对仅足够进行流程小实验，不代表正式高覆盖训练集，也不能由此宣布偏好数据问题已经全部解决。

## 对照与配置

`configs/cspider/dpo_preparation/{frozen_sft,chosen_sft,dpo}/`分别对应三组。两组train.yaml已通过真实框架参数解析；策略Adapter在参数中是列表、参考Adapter是字符串，规范化后路径相同。解析不等于已经训练通过。

小实验预设8次更新，lr5e-6、名义有效batch16、rank8/alpha16/dropout0、FP16；DPO beta0.1、sigmoid、不混SFT损失。优先micro batch4，OOM后依次减半并维持名义有效batch；尾批可能较小。两卡各32GB，不视为单进程64GB。

SFT对照使用每对中的同一chosen与相同重复次数，固定步数/有效batch/种子/终点。DPO多处理rejected和参考前向，因此不宣称严格等计算预算，正式报告要披露token、耗时、吞吐和显存。偏好留出集可供内部诊断，最终是否提升仍用固定1034题验证及703题子集判断。

## 下一阶段

下一步进行这批数据上的8步DPO与chosen-only SFT流程/显存小实验，检查loss和生成是否异常；小样本结果仅验证流程。随后再扩大经审阅的训练问题和偏好覆盖，固定正式预算。最终测试集留到方案冻结后统一评测。

## 阅读入口

1. `preprocessing/prepare_sql_preferences.py`：prepare冻结起点及划分，build执行筛选并导出DPO/SFT文件。
2. `preprocessing/sql_preference_reviews.json`：逐条语义偏好理由与追加隔离题。
3. `training/verify_dpo_reference.py`：实际策略/参考身份核验。
4. 本目录README.md：完整质量规则、对照协议和局限。
