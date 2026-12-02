# 定向语义偏好构建

已完成：新增595对可执行且结果不同的程序构造负例，覆盖486题/132库。与原104对分开保存，混合集699对/574题/136库，训练547对、内部留出152对。未训练。

策略、实际数量、分层抽审范围、银标局限和对照方案见[结果](results.md)，任务状态见summary.json。构造数据不是模型自然失败，不能混淆来源。

数据位于/data/SchemaTune-Qwen/datasets/processed/cspider_preferences/{reviewed_v1,controlled_semantic_v1,mixed_semantic_v1}/。manifest记录哈希与划分。不要覆盖已有版本；构造、审核、导出阶段已运行，不要直接重复启动后台脚本。

CPU构造与过滤：preprocessing/build_targeted_preferences.py；GPU审核：training/run_targeted_preferences.py；框架格式检查复用preprocessing/inspect_sql_preferences.py。所有阶段只处理训练来源问题，模型辅助审核会看到训练题的参考SQL，但候选生成和正式验证推理不注入参考答案。
