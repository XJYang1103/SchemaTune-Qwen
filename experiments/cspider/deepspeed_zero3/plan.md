# DeepSpeed ZeRO-3 双卡 DPO 与 GAPO 实验方案

2026-12-15 制定。方案已进入执行。DeepSpeed0.17.6已安装，使用独立CUDA12.4工具链。DPO已启动，后续短程对照、GAPO和完整验证由training/run_deepspeed_experiments.py串联；实际状态见progress.json。

目标是在双 V100 32GB 上完成真实的 ZeRO-3 后训练实践，测量显存、吞吐和生成效果。SFT、数据、奖励和算法沿用现有实现。DeepSpeed 版本在兼容当前环境后锁定并记录，不预先编造显存或加速比例。

**训练路线与模型身份**

已有冻结 SFT → ZeRO-3 DPO → 合并新的 DPO → ZeRO-3 GAPO。

DPO 策略和冻结参考均从 frozen/cspider/sft_reference/adapter 初始化。参考 Adapter 保持冻结，必须在实际 collator 张量上确认初始化策略与参考的 log probability 一致。加载时先保留FP32 LoRA并确认策略与参考权重相同，避免参考单独先经FP16舍入。标准ZeRO-3 FP16引擎随后统一转为FP16计算权重，优化器保留FP32主权重。记录转换前后哈希，冻结核验以转换后、训练前为起点；实际collator批次的策略/参考log-prob必须一致。该精度行为与旧DDP的FP32 LoRA不同，作为工程路线差异披露。

GAPO 使用此次新 DPO 合并后的基座，并附加零初始化的新 LoRA。关闭新 LoRA 后就是冻结参考 DPO。合并会发生 FP16 舍入，因此同时评价合并 DPO，作为 GAPO 的匹配起点。原 DDP 模型和发布权重保留。

两项正式训练均占用两张 GPU，按顺序运行。不能把 DPO 和 GAPO 分别放一张卡后称为双卡 ZeRO-3。

**数据与固定设置**

| 项目 | DPO | GAPO |
|---|---|---|
| 数据 | quality_reviewed_v1/train_preference.json | full_quality_v1/train/prompts.jsonl |
| 数据量 | 118 对偏好 | 2,660 道不同题 |
| 训练预算 | 2 个 epoch，118 次更新 | 1,330 次更新，10,640 条采样回答 |
| 学习率 | 5e-6 | 1e-5 |
| LoRA | r8、alpha16、dropout0、七个投影模块 | 同左，新建 LoRA |
| 算法 | sigmoid DPO，beta0.1 | 现有 gapo_hdi 实现，二元执行奖励 |
| 其他算法参数 | 不新增 chosen-SFT loss | KL beta0.02、epsilon0.2、G4、temperature0.8、top_p0.95 |
| 调度 | cosine、warmup0.1、clip1 | 同左 |
| 精度与长度 | FP16、长度上限3072 | FP16、完整提示上限3072、回答上限512 |

完整数据路径分别为 /data/SchemaTune-Qwen/datasets/processed/cspider_preferences/quality_reviewed_v1/train_preference.json 和 /data/SchemaTune-Qwen/datasets/processed/cspider_grpo/full_quality_v1/train/prompts.jsonl。沿用原 manifest 和隔离规则，不新增训练题或按测试结果选样本。

**正式训练与 batch**

| 运行 | 后端 | 每卡 micro batch | 累积 | 卡数 | 全局有效 batch | 状态 |
|---|---|---:|---:|---:|---:|---|
| 现有 DPO | DDP | 1 对 | 1 | 2 | 2 对 | 已完成，复用记录 |
| 新 DPO | ZeRO-3 | 1 对 | 1 | 2 | 2 对 | 待适配、待运行 |
| 现有 DPO→GAPO | DDP | 1 条回答 | 4 | 2 | 8 条回答 | 已完成，复用记录 |
| 新 DPO→GAPO | ZeRO-3 | 2 条回答 | 2 | 2 | 8 条回答 | 待适配、待运行 |

DPO 的一对包含 chosen 和 rejected，框架计算时会展开为两条序列。DPO 原有效 batch 已是2，每卡改成2会将有效 batch 改成4，并减少两轮中的更新次数，因此本轮保持每卡1，以便比较训练后端。小样本 DPO 不为追求显存占满而扩大更新 batch。

GAPO 固定 generation_batch_size=8、num_generations=4、generation gathering 开启。每次生成对应2道问题的8条回答，每卡4条回答；每卡训练 micro2、累积2次。改变训练 micro batch 不会自动扩大生成 batch。

micro2 是候选，尚未经 ZeRO-3 实测。若实际 OOM，则退回 micro1、累积4，保留有效 batch8，并记录回退。短程对照成功后正式训练复用该设置，不再次搜索最大 batch。不默认追加 micro4 或 CPU offload 分支。

**一次短程工程对照**

为分辨后端和 micro batch 的影响，使用同一个已有 DDP 合并 DPO 起点，执行以下三组各32次真实更新。三组使用相同训练来源、数据顺序、种子、奖励、G4、生成 batch8 和全局有效 batch8，按同一1330步调度的前32步运行。

| 组别 | 后端 | micro / 累积 | 对照用途 |
|---|---|---|---|
| P1 | DDP | 1 / 4 | 新测同一口径的速度基线 |
| P2 | ZeRO-3 | 1 / 4 | P1/P2 比较后端开销和显存 |
| P3 | ZeRO-3 | 2 / 2 | P2/P3 比较 micro batch 调整 |

这三组用于工程测量，具有完整的生成、奖励及更新过程，不另做最大 batch 压力搜索，不评价1034题或保留为效果候选。前4步单列为预热，后28步统计平均与中位更新耗时、实际生成 token/s 和回答/s。RL 采样可能分化，须同时报告实际 token 数、长度和 SQL 执行耗时，不能仅按步数声称严格等量加速。短程结果不外推为正式整轮加速保证。

**ZeRO-3 接入要求**

- 当前环境固定 torch2.6.0+cu124、Transformers4.56.2、TRL0.23.1、Accelerate1.10.1、PEFT0.17.1。DeepSpeed 兼容版本安装后记录；若需改变依赖，先使用独立环境，不无故升级现有实验环境。
- 使用stage3、FP16；首轮实测出现非reentrant检查点重计算拿到空分片的问题，ZeRO-3改为reentrant检查点，旧DDP仍沿用非reentrant，并将此作为兼容适配差异披露；DPO 初始 loss scale512、GAPO8192，分别沿用对应历史设置，三个短程对照统一使用8192；初始关闭参数与优化器 CPU/NVMe offload。保持当前 attention eager 实现。
- 训练参数和 ZeRO-3 上下文须在模型加载前生效，替换当前直接整模型放到 local_rank 的加载路径。确认实际 engine 的 ZeRO stage 为3，并记录参数分片，不能仅凭配置文件或启动命令宣称已生效。
- DPO 保留同基座双 Adapter 和显式冻结 SFT 参考。GAPO 保留关闭新 Adapter 后为合并 DPO 的参考机制。涉及分片参数的比较、身份探针、Adapter 切换和保存须兼容所有 rank 的集合通信。
- 当前 GRPO Monitor 直接调用 accelerator.scaler.get_scale()，需适配 DeepSpeed loss scaler；梯度同步和裁剪交由引擎处理。记录实际更新、非有限梯度和跳步，不能以 Trainer 步数代替成功更新。
- TRL0.23.1 的 ds3_gather_for_generation=true，生成时聚合完整策略权重。分别统计生成与训练峰值，不能假定整个过程显存减半。
- Adapter 保存需聚合真实分片并保留正确 dtype，仅导出所需的策略 LoRA，不混入参考 Adapter。保存后独立加载并做一条真实 SQL 推理，确认文件可用。配置里的权重聚合开关不能代替这一步。

**记录、评价与结论边界**

每个运行保存配置、软件版本、模型与数据哈希、两卡峰值已分配/保留显存、NVML进程显存采样、加载/训练/生成/奖励/保存耗时、实际 token 数、更新步数和跳步、Loss、KL、长度及奖励日志。累计峰值从初始化开始记录，阶段峰值按同步边界重置测量；统一对照口径，不比较一个运行的瞬时 nvidia-smi 与另一个运行的训练峰值。

新 DPO、新合并 DPO 和新 GAPO 在完整1034道验证题上使用同一推理配置，报告全量 EX、703题来源一致 EX、可执行率及修复/退步题数。统一现有批量推理与评分规则。历史模型若推理口径不同，补相同口径推理，不重训。

P1/P2 是固定起点的短程后端对照，P2/P3 是固定有效 batch 的短程 micro batch 对照。正式 DPO 可对比同条件 DDP DPO。正式 GAPO 从新 DPO 出发，与旧链路可能存在起点、后端、micro batch 及采样轨迹的共同变化，结果只能说明整条路线的复现表现，不能独立归因为 ZeRO-3。

两项正式训练完成后即可交付工程实践。若需要最终测试复评，冻结全部配置和权重后对2147题做一次统一复评，同时报告2092题子集；测试已在历史项目使用，不称首次盲测，也不据其结果继续调参。单种子、小数据上的相近 EX 不能证明统计等效，ZeRO-3 不要求提升 EX 才算工程接入成功。

新权重及大型日志保存在 /data/SchemaTune-Qwen/outputs/cspider/deepspeed_zero3/ 下。实验配置放 configs/cspider/deepspeed_zero3/，结果与本方案放 experiments/cspider/deepspeed_zero3/。阶段状态明确区分配置、运行中和完成。完成后清理失败权重和一次性测量 Adapter，保留测量结果及必要日志。

**预计时间与学习范围**

| 工作 | 预计耗时 |
|---|---|
| 安装兼容版本及适配分片加载、参考、保存、监控 | 2—6小时，出现兼容问题可能更久 |
| 三组32步工程对照 | 共15—35分钟GPU时间，含加载 |
| 正式 DPO | 5—15分钟GPU时间，含加载和保存 |
| 合并新 DPO | 2—5分钟GPU时间 |
| 正式 GAPO | 约1.5—3小时GPU时间 |
| 三个模型的完整验证和评分 | 共30—90分钟，按现有吞吐粗估 |

历史 DDP DPO 入口约152秒、峰值10.565GiB；DPO→GAPO 入口约5865秒、两卡峰值18.114/18.146GiB。这些是旧后端记录，不是新 ZeRO-3 预测值。整体预留1—2个学习日；GPU任务启动前按最终配置再次告知估时，开始后用实测步速修正。

需要掌握 stage2/3 分片对象、micro/累积/全局 batch 的关系、生成时聚合的取舍、冻结参考身份，以及如何读显存与吞吐记录。工程机械部分由助手实现；不要求重写 DeepSpeed 内核。完成后简历可如实写双V100上的 DPO→GAPO ZeRO-3 实践，并仅填真实测量的收益。

官方资料使用 [Transformers4.56.2 DeepSpeed文档](https://huggingface.co/docs/transformers/v4.56.2/deepspeed) 和 [TRL0.23.1 GRPO文档](https://huggingface.co/docs/trl/v0.23.1/grpo_trainer)。

实际兼容处理使用DeepSpeed0.17.6、独立CUDA12.4.131 nvcc；原torch/Transformers/TRL/PEFT版本保持。未安装CPU offload扩展，AdamW使用PyTorch实现。ZeRO-3的参考精度转换和检查点机制与旧DDP不同，短程P1/P2衡量可运行后端方案的工程差异，不能声称只改变一个底层开关。


截至短程ZeRO-3 micro1的前4步，平均约16秒/步，明显慢于DDP。正式GAPO暂改为预留3—6小时，待micro2短程结果修正；完整验证另30—90分钟。原1.5—3小时是启动前粗估。


实际兼容修复补充：micro2第二步参考前向出现执行轨迹队列IndexError，没有OOM。项目固定DeepSpeed0.17.6，在GRPO完整前向边界作废旧轨迹，关闭跨前向执行轨迹缓存复用，保留ZeRO-3分片与梯度通信。修复后micro1/micro2均采用同一策略重新对照；原micro1记录保存在before_trace_cache_fix。没有升级Transformers5.x，也没有改奖励或数据。


短程进度说明：早期progress.json里的max_steps1330表示原学习率调度长度，engineering_stop_steps32使对照在32步结束。后续进度分别显示max_steps32和schedule_max_steps1330。短程早停时Trainer原生train_steps_per_second可能仍用1330作分子，工程吞吐只读取benchmark_results.json中按实际32步统计并剔除4步预热的结果。


兼容修复已通过双卡micro2/累积2的完整32步验证，入口380.04秒，rank0峰值21.748GiB；两rank均为stage3、轨迹边界重置128次、优化器跳步0次。已自动进入同缓存策略micro1对照，当时正式GAPO尚待该对照结束，现已全部完成。

<!-- actual-results -->
**实际执行记录**

当前状态 completed。

| 模型 | 验证EX | 703题子集EX | 可执行率 |
|---|---:|---:|---:|
| dpo | 700/1034 | 501/703 | 95.45% |
| dpo_merged | 700/1034 | 501/703 | 95.36% |
| gapo | 710/1034 | 513/703 | 95.36% |

dpo 已完成 118 次更新，入口耗时 528.5 秒，两卡峰值已分配显存 [11.423665046691895, 11.423665046691895] GiB。

gapo 已完成 1330 次更新，入口耗时 15105.4 秒，两卡峰值已分配显存 [21.780192375183105, 21.811960697174072] GiB。

<!-- final-review -->

**完成后的效果与工程结论**

两项正式训练、三组32步工程对照及三个模型的1034题完整验证均已完成。本轮没有运行测试集复评。

| 模型 | 验证EX | 703题来源一致EX | 可执行率 |
|---|---:|---:|---:|
| DDP DPO | 699/1034，67.60% | 501/703，71.27% | 95.55% |
| ZeRO-3 DPO | 700/1034，67.70% | 501/703，71.27% | 95.45% |
| DDP DPO→GAPO | 698/1034，67.50% | 503/703，71.55% | 95.45% |
| ZeRO-3 DPO→GAPO | 710/1034，68.67% | 513/703，72.97% | 95.36% |

新GAPO相对匹配的合并DPO，EX由700题提升至710题，修复27题、退步17题，净增10题（0.97个百分点）；子集由501题提升至513题。单种子、已反复使用的验证集结果，尚不能据此宣称统计显著或新的独立测试收益。

| 32步工程对照 | 每卡batch/累积 | 平均秒/更新 | 回答/秒 | 两卡最大峰值已分配GiB |
|---|---|---:|---:|---:|
| DDP | 1/4 | 4.85 | 1.650 | 18.08 |
| ZeRO-3 | 1/4 | 18.65 | 0.429 | 21.75 |
| ZeRO-3大batch | 2/2 | 11.56 | 0.692 | 21.75 |

吞吐由实际更新计时统计，剔除前4步预热，包含生成、执行奖励和参数更新；显存为含初始化与生成的全流程峰值。ZeRO-3 batch1→2的回答吞吐提升约61.4%，但仍慢于DDP，本实现也没有测得全流程峰值显存下降。结果受PCIe通信、轨迹缓存兼容处理和采样长度影响，不能推广为所有ZeRO-3实现的结论。

DPO成功轮118步、528.5秒，双卡峰值11.42GiB。GAPO成功轮1330步、15105.4秒（约4小时12分钟），双卡峰值21.78/21.81GiB；实际覆盖2660题、10640回答，成功轮无优化器跳步。GAPO首轮运行至第1136步时发生FP16跳步，协调器按既定恢复策略将初始loss scale8192降为512并从原起点重跑；这部分失败计算成本另计，不包含在成功轮4.2小时里。

需披露的兼容差异包括ZeRO-3 reentrant检查点、FP16 LoRA计算权重、关闭跨前向执行轨迹缓存以及上述loss scale恢复。旧DDP与新ZeRO-3 GAPO还具有不同的DPO起点和在线采样轨迹，因此EX变化不能单独归因为分布式后端。原发布权重保持，新增模型作为工程复现实验交付。

已清理三组短程Adapter和失败权重；保留正式DPO、合并DPO、GAPO权重、预测评分、配置、训练曲线及必要失败日志。工程记录见benchmark_results.json，逐题评价位于/data/SchemaTune-Qwen/evaluations/cspider/deepspeed_zero3/。

可用于简历的真实表述为“在双V100上完成Qwen3-4B LoRA DPO→GAPO的DeepSpeed ZeRO-3适配，解决梯度检查点、生成/参考路径轨迹缓存及FP16缩放问题；固定有效batch，将每卡batch从1增至2，较ZeRO-3 batch1配置提升回答吞吐约61%，完成1034题验证”。不能将该61%解释为相对DDP的加速。
