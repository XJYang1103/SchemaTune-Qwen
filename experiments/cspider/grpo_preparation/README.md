# GRPO第一步：数据与执行奖励

状态：已固定SFT起点、生成首版候选数据并通过奖励样例检查。未加载模型、未使用GPU、未训练GRPO。旧v0文件和权重不覆盖，也未创建/切换Git分支。

## 起点与评价边界

沿用Qwen3-4B-Instruct-2507和`/data/SchemaTune-Qwen/frozen/cspider/sft_reference/adapter`。身份与哈希、固定TRL0.23.1环境、奖励规则见`configs/cspider/grpo/preparation/protocol.json`。

后续GRPO策略从该SFT初始化。如启用KL，参考必须也是该SFT；不能简单关闭SFT Adapter退回原始Qwen。优先核验合并SFT底座后添加新LoRA的实现，当前未加载验证。

开发使用固定1034题验证，另报703题子集。本步不读取测试答案；2147题已用于v0最终评价，未来复用只能称既有测试扩展比较。内部留出仍来自SFT见过的训练来源库，不是独立未见库测试。

## 数据流

```text
5233条既有SFT训练记录
  → 来源与程序风险筛选、既有审阅风险隔离
  → 复用未改写原SQL的历史执行记录，隔离空行结果
  → 首版1000题候选（144库）
      ├─ training/prompts.jsonl：779题
      ├─ validation/prompts.jsonl：221题（与训练按数据库隔离）
      └─ pilot/prompts.jsonl：从训练部分取64题
```

目录：`/data/SchemaTune-Qwen/datasets/processed/cspider_grpo/execution_reward_v1/`。audit.jsonl覆盖全部5233条去留，manifest.json记录来源和哈希。既有DPO偏好160对不直接代替GRPO训练题。

不改原始问题和答案；本步保守隔离JOIN后的COUNT(*)、集合/NULL需核查项及已知歧义，这些不是全部已证实错误。1000题中533题曾通过辅助模型参考审核，467题只有来源和程序规则检查，均不是独立人工金标。正式训练前仍需试采样奖励审计。

模型输入仅prompt中的system任务说明和user问题/Schema；reference_sql、db_id、reward_eligible等元数据单独传奖励函数，不拼进模型提示。reward_eligible仅表示本轮程序准入，不表示答案已证明正确。

## 奖励规则

奖励实现：rewards/sql_execution_reward.py，复用evaluation/evaluate_sql.py的只读执行与比较。参考可用且生成结果匹配为1，否则为0；超时10秒、严格输出列顺序、有最外层ORDER BY则比较行序，否则比较保留重复次数的多重集合。没有额外格式分、长度分或可执行奖励。

写操作/错误SQL不给分；明确finish_reason=length不给分。若训练器不提供该字段，下一步必须核验其截断mask，不能声称已经解决截断。参考失败、空行或全NULL会报错阻止更新，不能算成模型0分。候选只复用历史非空记录，全NULL等在实际奖励时拦截，未重复全量验证。

执行一致仍可能只是当前数据偶合，非空过滤不能证明语义正确；此为训练代理奖励，不冒充人工正确率或官方Spider EX。

## 实际奖励样例

cspider_train_01156，body_builder库。问题：健美运动员的名字是什么？

```sql
-- 参考/正确样例：返回5行，奖励1
SELECT T2.Name FROM body_builder AS T1
JOIN people AS T2 ON T1.People_ID = T2.People_ID;

-- 已审阅负例：多加问题没有要求的条件，返回0行，奖励0
SELECT T2.Name FROM body_builder AS T1
JOIN people AS T2 ON T1.People_ID = T2.People_ID
WHERE T1.Total > 2000;
```

15个评分案例通过，涉及4道真实训练题；另核验对话格式奖励回调和未准入样本阻断。这里只使用旧偏好中的正负SQL检查奖励，不是新模型采样或GRPO效果。逐项证据在reward_check/{summary.json,details.jsonl}。

## 阅读与复现

1. rewards/sql_execution_reward.py：先读score_sql，再读sql_execution_reward；掌握0/1分支及参考异常与预测错误的区别。
2. preprocessing/prepare_grpo_data.py：main中查看数据来源、风险筛选和selected.append的prompt/元数据分离；辅助导出可略读。
3. evaluation/check_grpo_rewards.py：main展示真实正负SQL怎样送入奖励入口，不需要背诵检查实现。

用现有llamafactory Python执行上述数据准备及奖励检查脚本；已有版本拒绝覆盖。数据源没改变时不重复全量参考执行。最初重复执行尝试已停止，未导出中间版本；最终复用历史记录，无临时模型或GPU任务。

下一步：在64题上接入在线采样和极少步GRPO，检查每组4条回答、奖励差异、截断、梯度、参考身份和保存加载。首先是流程验收，不据此宣称泛化收益。

> 后续奖励与架构已更新，见[最新奖励设计](../grpo_reward_design/README.md)；旧二元接口仅供离线兼容，在线改用绑定EOS的奖励工厂。旧代码/协议SHA仅对应当时记录，窄范围快照在新实验source_snapshot中。
