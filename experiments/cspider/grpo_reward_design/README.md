# GRPO奖励与架构：首步设计验收

状态：两套奖励已实现、CPU样例与参数检查通过；未合并/加载模型，未使用GPU，未训练GRPO。当前只完成奖励和架构的首项可检查实现，不能称GPU流程已跑通或已经提升效果。

## 两套奖励，保持单变量对照

| 分类 | A：binary | B：tiered |
| --- | ---: | ---: |
| 完整执行，结果与参考一致 | 1 | 1 |
| 完整执行成功，但结果不一致（含预测空行） | 0 | 0.1 |
| 语法/表列错误、写操作、超时、资源超限 | 0 | 0 |
| 无EOS的截断回答 | 0 | 0 |
| 参考异常、空行、全NULL或未准入 | 报错阻断更新 | 报错阻断更新 |

B的1/0.1/0借鉴Arctic-Text2SQL-R1，A保留清楚的二元基线。只改变奖励模式，不同时改数据、KL、学习率或采样预算。没有词面重合、Schema重合、长度或格式额外分；SQL围栏仅按既有提取规则去除，不因此加分。

reward_from_classification仅映射一次执行分类。新的make_sql_execution_reward绑定tokenizer EOS=151645（PAD=151643），通过completion_ids判定结束，不依赖TRL未自动提供的finish_reason。回调强制同题4项ID、数据库、参考和prompt一致；错误绑定直接失败。旧sql_execution_reward保留离线兼容，在线传completion_ids会报错，防止遗漏EOS。

## 架构

```mermaid
flowchart TD
  Q[原始Qwen3-4B] --> S[加载冻结SFT Adapter]
  S --> M[合并并重载为冻结SFT底座：待GPU核验]
  M --> L[添加全新零增量LoRA]
  L --> G[每题生成4条SQL]
  G --> R[只读执行：A或B奖励]
  R --> A[同题组相对优势]
  A --> U[更新新LoRA]
  U --> G
  M --> K[关闭新LoRA后得到SFT参考]
  K --> U
```

关闭新Adapter必须回到合并SFT，不是原始Qwen。当前TRL没有DPO式ref_adapter_name接口，所以首版选择合并SFT再加新Adapter；不要把原SFT Adapter再次叠到已合并底座上。后续Adapter的基座必须指向该merged路径。GRPO输出在线变化，不能照搬DPO全量静态reference-logp缓存。

FP16合并可能有数值差异，不能直接把原SFT预测视作合并模型的逐位相同结果。下一GPU阶段必须做加载身份探针、保存重载检查，并为merged-SFT重新生成同条件验证基线；新GRPO主要与同merged底座比较。旧SFT/DPO只先列为历史参照，跨加载方式比较须显式记录，不能绕过当前比较器路径校验。

## 固定的8步试跑配置

配置位于configs/cspider/grpo/pilot/{binary,tiered}/train.yaml。它们是项目外层配置，training_args才交给GRPOConfig，不是LLaMA Factory直接train YAML。当前已通过CPU参数解析，GPU运行入口尚未实现。

| 参数 | 两组共同设置 | 原因 |
| --- | --- | --- |
| 起点 | 同一个冻结SFT | 保留现有任务能力，便于归因 |
| LoRA | r8/alpha16/dropout0，q/k/v/o及gate/up/down | 沿用既有范围，只训练新增量 |
| 学习率 / KL | 1e-6 / beta0.02 | 小步保守更新，首轮不搜索这两个变量 |
| num_generations | 4 | 同题对比，不先放大采样成本 |
| 训练微批 / 梯度累积 | 1 / 16 | 当前新GRPO设置尚未GPU验证，不重复最大batch搜索 |
| generation_batch_size | 4 | 每次实际生成1题×4回答；不是默认16回答 |
| 每次更新 | 名义16回答、约4题 | 4次生成批累积；8步约32题次，不保证遍历64题 |
| loss_type | grpo | 显式固定，避免无意使用本地默认dapo及改变累积尺度；记录其序列长度归一偏置 |
| num_iterations / scale_rewards | 1 / group | 首版固定采样与组归一策略 |
| max_prompt_length | null，项目预检不超过3072 | 禁止默认512左截Schema；64题最大2930 tokens |
| 输出上限 | 512 | 只输出SQL，记录长度与截断 |
| temperature / top_p / top_k | 0.8 / 0.95 / 0 | 固定探索条件 |
| 精度与生成 | FP16/eager，Transformers，暂不启用vLLM | 复用V100环境，先缩小依赖范围 |
| 梯度 | checkpointing非reentrant、max_norm1、scale8192 | 借鉴已有稳定设置，仍须实际验收 |
| dropout / 截断 | disable_dropout=True，mask_truncated=True | 显式覆盖默认值 |

mask_truncated只屏蔽损失token，样本奖励仍影响组均值。回调明确给截断0分，记录截断率，不能声称mask已将其完全删除。单GPU单进程下组完整；两张卡各跑一组，不直接DDP把组拆跨rank。

## 数据与实际发现

源候选execution_reward_v1不覆盖。新视图`/data/SchemaTune-Qwen/datasets/processed/cspider_grpo/reward_design_v1/`：训练778题、内部留出221题、pilot64题；pilot全部有既有辅助模型审核，但不是独立人工金标。只修改本轮数据准入与试跑取样，不修改原问题、原SQL或v0评测。

本轮只隔离已发现的cspider_train_08503（imdb）：问题“2013年制作了多少部电影？”，参考COUNT(DISTINCT title)结果为一行0；错误的SELECT 0也会匹配拿1分。此例说明“非空行结果”不等于没有空集合偶合，title计数还有实体单位潜在歧义。新视图隔离这一题；另外两条仅程序检查的pilot题仍在候选训练池，只从本次64题试跑中替换。没有暗中宣称整个779题已重审。

单库奖励碰撞尚未解决，多数据库/合法边界实例检查留作有具体风险时的后续增强。SQL的10秒是既有协作式检查，不是磁盘I/O硬墙钟超时，实际在线被拖住后再做进程隔离。

## CPU检查结果

- 重放4道真实训练题的15个评分案例：8个匹配、4个可执行错误、2个执行失败、1个明确截断。B的4个可执行错误从0变为0.1，其余符合固定规则。
- 通过具名回调对话接口、人工EOS标记、错位组阻断、未准入参考阻断检查。这里的token标记是接口测试输入，不是假称实际模型rollout。
- 超时/资源超限只检查分类映射，不故意运行慢查询；未将部分执行误算成0.1。
- 人工组[错且可执行、错且可执行、执行失败、截断]：A全0，B为[0.1,0.1,0,0]；人工组四条均可执行但错误时B仍全0.1，双方都没有相对奖励差异。这不是测得的rollout零方差比例。
- 已复现SELECT 0碰撞，两种奖励都得1；保存为已知局限，不把它计作“语义检查通过”。

证据：reward_check/{summary.json,details.jsonl,callback_checks.json,group_examples.json,known_reward_collision.json,prompt_lengths.json}；配置解析证据：configuration_checks.json。原二元实现和旧协议仅做窄范围来源快照，保存在source_snapshot/，不用于新训练。

## 效果判断与曲线

正式训练时从真实日志画Loss、grad_norm、奖励/执行率、KL/长度/截断等必要曲线，并解释横纵轴和异常。当前没有训练日志，不伪造Loss图。重点区分：数值健康（有限梯度/无跳步）、奖励信号（全同组比例）、任务收益（同条件完整验证EX/可执行率/修复与退步）。

验证沿用1034题、另报703题来源一致子集；内部留出来自SFT见过的库。2147题已经用于v0最终评价，本步不读其答案，将来复用必须标注既有测试扩展比较。单种子、银标与执行偶合限制都保留。

## 资料与下一步

- Arctic-Text2SQL-R1论文第3节：https://arxiv.org/html/2505.20315v1
- Reasoning-SQL部分奖励与消融：https://arxiv.org/html/2503.23157v1
- Spider Test Suite：https://github.com/taoyds/test-suite-sql-eval
- 固定协议：configs/cspider/grpo/reward_design/protocol.json。
- 源码：rewards/sql_execution_reward.py；CPU验收：evaluation/compare_grpo_rewards.py。

下一步实现实际GRPO训练入口，完成SFT合并/身份核验和两组8步试跑；确认EOS/mask、分组、梯度与保存加载后，再讨论正式训练规模。GPU任务启动前单独给出预计时间。
