# SQL偏好数据扩充

**第一轮完成，规模目标未达**：新增60对，合并种子后104对/88题/57库，统一训练80对、留出24对，已通过格式与截断检查。未训练。详见[结果](results.md)。

本轮从5233条原始训练候选中排除已知审计风险与自动风险标记后，从4178条候选中按数据库×JOIN×WHERE×GROUP BY覆盖分层选取2000题，覆盖145个训练数据库。仅使用训练来源；不读取测试答案。模型使用只读冻结SFT，未使用8步pilot Adapter。

两张卡各采样2000题，temperature0.7、top_p0.9、seed101/102，batch32起步，OOM自动减半。按输入长度排序提升吞吐；预计20–40分钟，等待与硬件波动另计。日志与实际批次安排保留。

## 标签规则

正例不是直接复制全部gold：必须有模型生成响应与参考SQL的保守别名/唯一列归一化结构一致，且在当前数据库执行结果一致；参考必须成功且非空。别名归一化不改变JOIN顺序、条件、常量、DISTINCT或结果列。复杂/有歧义列保守退回文本规范化，不声称通用语义等价证明。

负例只自动接受明确表列/语法等执行错误；可执行但结果不同的项进入语义复核队列，不自动判负。截断、超时、参考风险不用于偏好标签。同题最多2对。可复用同一个源SFT的历史贪心候选，但须逐题核对原问题、Schema输入和答案未改变，并保存历史来源。

输出质量层级为silver_model_reference_agreement：原问题/参考仍可能有未检出的共同错误，模型/参考一致不是独立人工认证。抽样审阅及其风险记录完成前，不自动开始正式训练。目标数量不是门槛，不通过复制或合成明显错字段来凑1000对。

## 划分和对照

采样标签前按训练数据库固定1594题训练、406题内部留出，两者数据库无交集。SFT曾见过这些训练库，因此内部留出不是未见库泛化测试；真正跨库验证仍使用原1034题及703题来源一致子集。原验证答案不参与构造偏好对，测试未读取。

新数据位于/data/SchemaTune-Qwen/datasets/processed/cspider_preferences/expanded/：reference.jsonl为2000题，manifest.json固定来源/划分，candidate_audit.jsonl记录逐候选决定，semantic_review_queue.jsonl保留待核查，pairs.jsonl为可追溯银标对。预导出的train_preference.json和train_chosen_sft.json保持chosen及重复次数一致；最终就绪状态以summary.json和抽样审核为准。

脚本preprocessing/expand_sql_preferences.py负责准备/筛选，training/run_preference_expansion.py负责后台双卡调度。必要日志在/data/SchemaTune-Qwen/outputs/cspider/preference_expansion/logs/。本轮不训练、不产出新Adapter；保留正式候选和审计证据，不将其当作无用临时文件清理。

## 最终版本与新增审核

最终目录为/data/SchemaTune-Qwen/datasets/processed/cspider_preferences/reviewed_v1/，expanded保留本轮2000题和审核队列。审核参考正例层必须由助手逐题参考审阅与辅助模型同时放行，单独统计来源，不把所有gold补成正例。新增60对已全量做表面审阅，仍不是独立人工金标。统一数据库划分后，旧pilot内部划分不再用于本版本评价。

初筛的无支持正例、审核未放行和空结果不等于都被证明错；具体限制与下一轮方向见results.md。
