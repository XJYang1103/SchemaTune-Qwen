# DPO前置准备与对照协议

**准备完成，小实验就绪**：44对/31题，训练33对、留出11对；策略/参考身份、数据分词与配置解析已通过。尚未正式训练。见[结果](results.md)。

本阶段只冻结SFT、采样训练来源候选、构建小规模偏好种子集、核验参考身份并准备配置；未启动正式DPO训练，最终测试集不使用。

## 冻结起点

沿用既定主指标（来源一致EX）的候选：sft_learning_rate_2e_minus5/checkpoint-984。冻结副本位于/data/SchemaTune-Qwen/frozen/cspider/sft_reference/adapter/，文件哈希、来源配置和历史验证报告见frozen_sft/summary.json。冻结副本不作为训练输出，所有后续方法从该副本初始化并写入各自的新目录。

历史同batch32验证：全量681/1034、来源一致494/703、可执行969/1034。复用已有完整验证结果；历史推理未记录Adapter哈希，不宣称当前哈希追溯证明过去逐位权重。本次另做真实加载核验，固定后训练起点身份。

## 偏好数据质量

仅从已审阅的派生训练题构造首批种子数据，不直接拿原始全部参考作chosen。Class/Rank歧义、文本时长MIN、文本价格区间AVG暂不使用。保留原题、派生问句、来源ID和SQL；助手审阅不等于独立人工认证。

先按训练来源数据库固定偏好训练/留出划分，再采样和筛选。同一道题的所有候选留在同一组。留出数据库仍可能被SFT见过，这是偏好阶段内部留出，跨库泛化仍使用原项目验证集。没有用最终测试题构造样本。

- 每题从冻结SFT生成3次采样候选，temperature=0.7、top_p=0.9、seed=43/44/45；复用历史同SFT贪心候选作为补充，保留来源差异。
- chosen来自已审阅派生任务对应SQL，必须成功执行且结果非空。该条件不保证在其他数据库实例上仍完全正确。
- rejected为确定字段/表不存在、列歧义、SQL语法等错误；可执行但EX不同的候选先标记待语义复核，不自动标负。
- 可执行但语义明确违背派生问题的项，经助手逐条记录具体理由后方可纳入；纯列顺序、格式、超时、截断及有争议的等价SQL不作自动负例。
- 相同题的相同SQL去重，每题最多2对，报告唯一问题数，避免用多条重复对虚增规模。
- 单个数据库结果相同不证明语义等价；两者结果不同也不自动证明模型错。EM不作偏好标签。

数据和逐候选审核位于/data/SchemaTune-Qwen/datasets/processed/cspider_preferences/pilot/。待复核项保留在candidate_audit.jsonl，不进入训练文件。最终数量以preference_data/summary.json为准，少于100对也不补造不可靠标签。

## 参考模型身份

本机LLaMA Factory 0.9.4中，LoRA且不指定ref_model时create_ref_model返回None，DPO参考概率通过disable_adapter计算。直接继续训练SFT Adapter时，这条路径会变为原始Qwen，因此本项目显式设置：

- model_name_or_path：原始Qwen；adapter_name_or_path：冻结SFT；create_new_adapter=false。
- ref_model：同一个原始Qwen；ref_model_adapters：同一个冻结SFT。
- policy仅LoRA可训练；reference全部冻结，独立参数存储。

training/verify_dpo_reference.py使用实际load_model/create_ref_model加载，核验参数冻结、存储独立、初始响应log概率接近且区别于关闭Adapter的原始Qwen。只读参考会在当前框架合并Adapter为FP16权重，存在数值误差；不要求逐位相等。结果见reference_identity/summary.json。

## 三组对照

| 组别 | 起点 | 数据 | 更新 |
|---|---|---|---|
| frozen_sft | 冻结SFT | 无新增训练 | 0 |
| chosen_sft | 同一冻结SFT | 每个偏好对中的同一个chosen，重复次数与DPO一致 | 预先固定预算 |
| dpo | 同一冻结SFT，参考也为该SFT | 同批chosen/rejected | 与chosen_sft相同更新数和有效batch |

首轮pilot配置仅8次更新，lr5e-6、有效batch16、LoRA all/r8/alpha16/dropout0、FP16、cutoff3072、seed42、cosine/warmup0.1。DPO beta0.1、sigmoid、pref_ftx=0。此配置用于流程和显存小实验，不是宣称8步足以优化最终性能。

优先尝试每卡batch4，OOM后依次减为2/1并相应增加梯度累积，保持有效batch16；DPO包含额外冻结参考和正负两条序列，不能沿用SFT的显存结论。两卡各32GB并非单个进程自动获得64GB。训练必须使用新输出目录，不覆盖冻结副本。

主比较同一数据、种子、更新数、有效batch和固定终点；DPO每对处理两条响应且有参考前向，计算预算不会因此相同，必须同时披露token数、耗时、显存和吞吐。不能把这称为严格等计算量对照。

训练后用原项目1034题验证，固定输入、batch32起步、贪心512新token和10秒SQL超时。双方实际批次需匹配。报告全量EX、703题来源一致EX、可执行率、EM、修复及退步；偏好准确率和DPO Loss仅作训练诊断，不代替SQL泛化成绩。固定终点，不因某组Loss选择更多检查点。

先验证pilot是否运行正常，再决定正式数据扩展与训练预算。未来正式数据目标可从约1000对起步，但不作为本次准备完成的虚构产物。最终SFT/DPO方案冻结后再统一评价测试集，不使用测试结果继续选模型。

## 本轮新增隔离与清理

复核候选时又隔离5道有名称集合/实体集合或过敏类别含义风险的问题，见preference_data/summary.json。8步配置只有训练数据，偏好留出集目前单独保存，后续可作内部诊断。

本次没有保存试训练权重，没有需要保留的临时模型或专用数据缓存；候选预测、来源和必要日志作为偏好数据证据保留。请勿将这些正式候选文件误删为中间文件。已有输出时不要直接重复启动采样脚本；重建筛选用prepare_sql_preferences.py build，再运行inspect_sql_preferences.py。
