# Bad Case 与评测注意事项

记录数据、推理、SFT、回放与DPO中的真实问题及教学示例，不全部属于模型错误。Baseline、SFT消融和DPO均已完成验证评价；最终2147题测试已完成，最新结果见文末。后文早期记录保留当时范围，最新DPO结果见文末。

## 1. 参考答案与数据库值不一致（真实样本）

样本：`cspider_dev_00004`，询问法国歌手的平均、最小和最大年龄。

```sql
-- 参考 SQL
WHERE country = '法国'

-- 模型预测
WHERE country = 'France'
```

数据库实际存储 `France`。参考查询返回三个 NULL，模型查询返回 `(34.5, 25, 43)`。当前原始 EX 记为 0，但不能直接宣布模型答错。

处理：保留问题、参考 SQL 和原始分数；标记来源风险，另报来源一致子集 EX，不用模型答案改参考答案。

## 2. 本地化实体不能直接恢复成英文（真实数据）

原始 Spider 使用 `California`，CSpider 的问题和 SQL 却改成了“浙江”。这是实体替换，不是直译。

```text
中文问题：出生在“浙江”州以外的人的名字是什么？
中文参考条件：born_state != '浙江'
英文原始条件：born_state != 'California'
```

注意：只恢复 SQL 中的英文值，会让问题和答案不对应。当前不自动改写，按统一规则标记并筛选训练数据，评价时单独报告子集分母。

## 3. 合法 SQL 被 EM 解析器拒绝（真实样本）

样本：`cspider_dev_00002`、`cspider_dev_00003`。

```sql
SELECT s.Name, s.Country, s.Age
FROM singer s
ORDER BY s.Age DESC;
```

SQLite 能执行，EX 为 1；Spider 解析器不识别省略 AS 的别名，原始 EM 为 0，状态为 `prediction_parse_error`。

处理：仅在 EM 兼容层将 `FROM singer s` 写成 `FROM singer AS s`。保留原始 EM，另报规范化 EM，EX 仍执行原始 SQL。

## 4. 输出列别名也可能导致解析失败（真实样本）

```sql
SELECT AVG(Age) AS Average_Age FROM singer;
```

当前 Spider 解析器可能在 AS 处报错。若别名没有被引用，兼容层可移除输出列别名。

```sql
-- 这种情况下不能直接删除 years
SELECT age AS years FROM singer ORDER BY years;
```

注意：复杂查询或存在输出别名引用时保守跳过；规范化不能改变查询条件或含义。

## 5. EM 通过，不代表条件值正确（教学示例）

```sql
-- 参考
SELECT count(*) FROM head WHERE age > 56;
-- 错误预测
SELECT count(*) FROM head WHERE age > 60;
```

Spider 默认 EM 忽略条件值，两条 SQL 可能结构匹配。必须结合 EX 和具体 SQL 判断，不能只看 EM。

## 6. EX 通过，也可能只是碰巧结果相同（教学示例）

```sql
WHERE age > 56
WHERE age >= 56
```

如果数据库恰好没有 56 岁的人，两者结果相同，但逻辑不等价。单数据库 EX 不能证明所有情况下语义正确。

## 7. 比较结果值，不能只比较行数（教学示例）

`COUNT(*)` 返回计数为 1 和计数为 20 时，两条查询都只返回一行。

注意：比较实际结果值；无排序要求时忽略行顺序但保留重复次数，有最外层 ORDER BY 时比较行顺序。当前项目严格比较列顺序。

## 8. 缺失、失败和子集评分要明确分母

```text
100 题：80 题可执行，60 题结果匹配
可执行率 = 80/100，EX = 60/100

已有五题：全量 EX = 4/5
来源一致子集：EX = 4/4，覆盖率 = 4/5
```

注意：缺失、报错和超时仍计入对应集合分母；不能把子集 100% 当成全量 100%。来源一致也不是参考答案绝对正确的证明。

## 9. 配置写了非采样，实际却启用了采样（已修复）

首轮推理中，Transformers 用模型默认值覆盖了 GenerationConfig 中的 `do_sample=False`，实际采用采样。

处理：显式传入 `do_sample=False`、`use_model_defaults=False`。首轮标记无效，后续使用固定贪心配置，公平比较原模型和微调模型。

## 10. 训练与推理的消息角色要一致（已修复）

```text
system：任务要求
user：Schema + 中文问题
assistant：训练时的参考 SQL / 推理时的模型输出
```

旧数据注册会把任务要求和问题都放到 user。新训练文件显式映射 system，与推理一致。参考 SQL 不得出现在推理输入中。

## 当前阅读入口

- 当前五题逐题结果：`/data/SchemaTune-Qwen/evaluations/cspider/base_model/validation_first5/metrics/details.jsonl`
- 参考来源筛选：`preprocessing/check_cspider_references.py`
- 评分与别名兼容：`evaluation/evaluate_sql.py`
- 固定推理配置：`configs/base_inference.json`

完整验证集Baseline及后续训练已完成，以下按实验阶段保留发现的问题。

## 完整 Baseline 新增实例

- `cspider_dev_00017`：参考使用 MAX(capacity)，预测使用 MAX(Highest)。两条都能执行，字段含义不同，EX 不匹配；属于模型选择聚合字段错误。
- `cspider_dev_00123`：预测引用不存在的 cm.CountryId，执行报 no such column；属于模型表列关联错误。
- 本轮规范化 EM 仍有 312 条预测解析失败、2 条参考解析失败，需要将评分器限制与真实结构错误分开记录。

完整记录：`experiments/cspider/base_model/validation/README.md`；逐题结果：`/data/SchemaTune-Qwen/evaluations/cspider/base_model/validation/metrics/details.jsonl`。

## 首轮正式SFT的修复与退步

- 修复 `cspider_dev_00018`：原模型额外引入concert表与2023年，SFT正确使用stadium.average排序。
- 退步 `cspider_dev_00009`：SFT漏掉DISTINCT，原模型正确，微调后出现重复结果。
- 结果列顺序 `cspider_dev_00011`：SFT交换country和count的输出顺序，当前严格协议判不匹配；不是语法错误。
- 不只看EM：规范化EM升至61.51%，但全量EX基本不变且执行错误从30增至77；模型风格更贴近参考不等于整体执行更好。

来源一致子集修复85题、退步71题，净增14题（已统一10秒重评）。后续分析应同时看正负案例。

## 退步分析校正与新增案例

- 评分异常：原SFT有6条参考SQL超时，其中5条影响EX。双方统一10秒顺序重评后，来源一致EX更新为485/703（68.99%），真实退步71题；旧76题记录不再作为当前结论。
- 真实标识符错误：`cspider_dev_00049` 将PetType写成pet_type；`cspider_dev_00099` 引用不存在的cars_data.makeid并简化连接，不能靠修拼写保证查询正确。
- 去重错误：`cspider_dev_00866` 额外DISTINCT会丢失重复年级；不能因为SQL可执行就认为正确。
- 全量70条新增执行错误中，68条与字段名、限定或作用域有关；不能全部归因于数据太少或学习率，原因仍需实验验证。

完整分析见 `experiments/cspider/error_analysis/README.md`。降低学习率与仅Q/V两组消融均已完成，结果见 `experiments/cspider/training_ablations/README.md`。

## 两组消融后的注意事项

- 较低学习率的子集EX为490/703，比首轮多5题；仅Q/V为484/703，比首轮少1题。可执行率和Loss不能替代EX。
- `cspider_dev_00017`：两组都把错误的 `max(highest)` 改成 `max(capacity)`，修复聚合字段选择。
- `cspider_dev_00071`：两组都把真实字段 `pettype` 改成不存在的 `pet_type`；首轮这题正确，说明参数调整仍会产生新退步。
- 以首轮SFT为对照，较低学习率修复32条执行错误但新增30条，仅Q/V修复40条但新增23条；不能只展示修复数。
- 两组最佳检查点仍在第1轮；单随机种子的小幅收益不等于稳定显著提升，测试集保持未使用。

## 当前最佳模型的剩余问题与本轮假设

- 低学习率最佳模型仍有75条不可执行：40条字段归属/限定/作用域、20条改写字段名、7条缺表、2条缺字段、6条其他错误；另有275条可执行但EX不匹配。
- `cspider_dev_00095` 的JOIN可以执行但结果为空，说明“字段存在”还不足以证明连接关系正确。
- 本轮A强化复制与归属提示，B在A上改用全限定列和外键等式。均保持训练答案不变，验证案例不加入训练。
- 新提示也可能让旧模型受益，训练后必须补同提示对照；不能把所有分数变化归因于微调。

## 进一步降低学习率与dropout的负面结果

- lr2e-5：不可执行SQL从75降到60，但来源一致EX从490/703降到484/703；“能执行”增加不代表“答对”增加。
- dropout0.05：子集修复4题、退步15题，净少11题；本次组合没有改善泛化，不能据此认为所有dropout设置都无效。
- cspider_dev_00121：dropout模型把两列Maker、Model查询改为两个单列的UNION，结果结构错误。
- 两组仍取每轮最低验证Loss的checkpoint-328；没有评测全部轮次EX，不能声称后两轮EX也一定更差。完整结果见experiments/cspider/parameter_optimization/results.md。

## 检查点选择遗漏

- lr2e-5第3轮验证Loss高于第1轮（0.23400对0.22818），来源一致EX反而更高（493/703对484/703）。dropout组第3轮EX也高于第1轮，不能把Loss上升直接等同EX下降。
- 新候选相对旧最佳子集修复33、退步30，仅净多3题；全量净少4题。70.13%是703题来源一致子集分数，不是官方全量EX或全面稳定提升。
- 每组仅比较保留的328和984两个检查点，第二轮权重未保留，不能声称已找到整个训练过程的最优点。

## 训练样本诊断的解释边界

- 固定1024条覆盖样本，旧/新候选EX为815/814题，两者共同失败163题；这不是独立泛化成绩，不代表训练总体无偏准确率。
- cspider_train_01804：参考count(*)、name，预测name、count(*)；当前列顺序规则判错，不属于语法错误。保守确认两候选各有19/18条纯输出列顺序差异。
- cspider_train_04465：把age放到PersonFriend表中，是真实表列归属错误。共同失败题仍需区分真实错误、问题歧义与评分协议后，才能用于数据补强。
- batch32处理前992题，长样本触发OOM后16→8完成；两模型回退安排相同，未丢样本。

## 完整失败审计发现的监督风险

- cspider_train_06871：问山东航空，SQL筛选American Airlines，SQL却仍与Spider来源一致。说明还需核对问题中的实体。
- cspider_train_01296：问身高，SQL为weight；中英文问题与原SQL已有矛盾。派生训练任务改问体重，保留原题风险，不宣称修复原身高答案。
- cspider_train_01220：开始和结束日期被写成两次开始日期；cspider_train_02223/02225存在2004/2014冲突。本轮隔离，不直接复制放大。
- 审阅163条后形成90条SQL对齐派生问句、隔离73条，90不等于原题都错。数据回放实验保留相同背景、样本量和复制次数，验证/测试标签不变。

## Class与Rank的业务含义歧义

- ship_1中Class取值是Frigate/Cutter等舰船类别，Rank为Lieutenant/Midshipman等军衔。问题只说“级别”时，模型选Rank不一定是不合理的理解。
- 该派生训练例已和配对控制项同时移出正式回放。说明只有Schema字段名和SQL文字核对，仍可能漏掉业务含义；训练诊断失败不能全部算作模型能力错误。

## 审计回放的混合结果

- 最终89条派生任务进入本轮训练回放，74条原题隔离；这是短续训策略，不是重新清洗替换完整5233条训练集。原始数据不变。
- 审计组全量685/1034，优于普通回放663和起点681；来源一致488/703，优于普通479，却低于起点494。不能只挑有利指标。
- 来源一致JOIN净少3题。cspider_dev_00105遗漏continents连接却引用T1.Continent，cspider_dev_00031将排除条件中的2014等号改成不等号；需要分别处理表列归属和条件逻辑。
- 新增15条执行错误同时修复16条，只看净少1条会掩盖新退步。统一batch32的起点与旧batch16略有差别，训练效果只用同条件对照归因。
- 数据策略同时改变任务问句和回放来源，不能把整体结果归功于单项技巧；本轮保留原候选。见experiments/cspider/audited_replay/results.md。

## DPO偏好标签的注意事项

- 不把所有EX=0当rejected：纯列顺序、参考风险、超时和截断先排除。首批44对中16对为确定执行错误、28对为逐条审阅的语义错误。
- Comptroller与Attorney_General两条SQL都可执行，只有查询对象与问题一致才更好；Age<=30和Age<30存在明确边界差异。
- EXCEPT按姓名/详情做差可能不同于按实体排除；Allergy与AllergyType也不是同一个概念，暂隔离风险题。
- 当前框架LoRA-DPO默认关闭Adapter计算参考概率；继续SFT Adapter时须显式指定SFT参考，避免退回原始Qwen。实际身份核验已通过。
- 44对覆盖31题，仅用于小实验，不能当作大规模偏好数据或DPO泛化结果。详见experiments/cspider/dpo_preparation/results.md。

## DPO八步流程小实验

- batch4在DPO参考前向时OOM；同batch2下SFT峰值13.27GiB，DPO30.82GiB。负例和冻结参考增加显存，不能把SFT显存余量套给DPO。
- 默认FP16缩放时第3步梯度NaN，Loss却有限；统一将初始缩放设8192、两组重启后8步均无跳过更新。说明Loss有限不等于梯度稳定。
- 三模型7道内部困难留出题均EX1/7、可执行7/7，只证明输出链路正常，不能作为完整验证或DPO提升证据。

## 偏好数据扩充的实际瓶颈

- 2000题两次采样不等于4000偏好对：很多题始终对或始终错，严格模型正例路径仅12对；审核参考正例另列，最终新增60对。
- 工资严格边界却用BETWEEN、产品名与页面大小比较、聚合后LIMIT不限制聚合输入、问按名字却按Votes排序，都可能是参考/问题风险，不能强迫学习。
- 新增60对经助手逐项表面审阅，仍为银标；原始Qwen辅助审核也不是独立人工认证。
- 合并种子为104对/88题，统一按数据库分成80/24；旧pilot的33/11与7题分数不适用新划分。千对目标未达，不用重复或明显假错误凑数量。

## 定向语义负例构造

- 使用真实字段、能执行且结果不同，仍需核对问题/正例是否一致；本轮新增595对是程序构造，不是模型自然失败。
- 问实体数却COUNT(*)连接记录可能放大计数；当前数据去重与否碰巧相同不证明通用等价。
- 未要求输出顺序的TOP问题，如果正负仅结果排列不同，不作语义负例；两侧统一格式，避免引号等构造痕迹泄露标签。
- 混合版699对、574题，含原104对自然错误；分层60项助手审阅不是全量人工金标。
- 新最长2973 token，不能照搬1163-token八步试跑的DPO batch2显存结论。

## DPO偏好准确率高，不等于正确SQL更容易生成

教学示例：以下是同一问题下完整答案的假设概率，不是实际测量值。

| 答案 | 冻结参考概率 | DPO后概率 | 相对参考的概率比 |
| --- | ---: | ---: | ---: |
| chosen | 0.40 | 0.30 | 0.75 |
| rejected | 0.20 | 0.01 | 0.05 |

当前sigmoid DPO的隐式奖励为 `beta × (策略log概率 − 参考log概率)`，偏好准确率判断chosen奖励是否高于rejected。上例0.75大于0.05，偏好指标判对，但chosen自身概率下降。它不等于独立生成SQL的正确率，也不直接要求chosen绝对概率高于rejected。

真实日志：70步训练末尾一次记录的chosen/rejected平均奖励为-0.209/-1.647，偏好准确率约95.5%。说明该段统计中两边相对参考的平均log概率均下降、负例下降更多；不能外推所有题。95.5%不是独立留出准确率，也不是完整训练集的最终测量。

结果：冻结SFT全量EX为681/1034，DPO为668/1034；来源一致子集494/703降至479/703。能拉开训练偏好不代表生成泛化改善，不能只继续增加轮数。

证据：`experiments/cspider/mixed_preference_training/{summary.json,results.md}`；计算见`/home/SFT_project/LLaMA Factory/LlamaFactory/src/llamafactory/train/dpo/trainer.py`的`get_batch_loss_metrics`，奖励公式见当前TRL的`dpo_loss`。

## 正式偏好对：漏掉明确过滤条件

实际训练样本：`cspider_train_02492_clarified_pair_1`，movie_1库；来自真实模型输出对比。

问题：排除导演字段为文本null的记录，找出只导演过一部电影的导演姓名。

```sql
-- chosen
SELECT director FROM Movie
WHERE director != "null"
GROUP BY director HAVING count(*) = 1;
-- rejected：漏掉过滤条件
SELECT director FROM Movie
GROUP BY director HAVING count(*) = 1;
```

这里是文本`"null"`，不能随意改成`IS NOT NULL`。原始训练文件保留完整Schema；本例仅展示问题和SQL。数据见`/data/SchemaTune-Qwen/datasets/processed/cspider_preferences/mixed_semantic_v1/{train_preference.json,pairs.jsonl}`。

## 偏好学会了但生成退步：待验证原因

- 覆盖：699对中595对（约85%）为构造负例；训练仅547对，同题可能多对，不等于547种独立SQL能力。容易区分的排序、聚合错误可能掩盖真实JOIN等薄弱点。
- 分布：部分问题为对齐SQL而改写；构造错误与实际生成错误不一定同分布，格式线索也可能成为捷径。已有格式统一不代表完全消除风险。
- 标签：chosen可执行、与来源一致，都不能证明问题语义正确；参考歧义和结果偶合仍需检查。
- 目标差异：训练给定完整答案计算概率，推理要逐token独立生成；压低指定负例未必提高正确答案，剩余概率也可能分给未列出的错误答案。
- 过拟合与能力退化：窄数据重复学习可能提高训练偏好、同时损伤原能力；没有独立偏好留出结果，不能宣布偏好泛化已解决。
- 更新强度：同批chosen追加SFT学习率5e-6降到1e-6，子集EX由474/703回到492/703，接近起点494/703。提示更新强度可能参与退化，不证明低学习率DPO一定有效。

处理方向（尚未完成的新实验）：优先语义明确的原问题和真实模型负例，复核chosen、限制同题重复与题型失衡；训练偏好、留出偏好、独立SQL生成分别报告。不能提前把上述假设认定为已证实根因。

## 普通回放控制题也可能含监督错误

真实配对：派生题`cspider_train_06871_clarified`问美国航空，SQL筛选`American Airlines`；普通控制题`cspider_train_06872`仍问山东航空，却配相同SQL。两者每遍各重复4次，实际位于各组`reference.jsonl`第866—869行。

“普通控制题”只表示从原训练池匹配，不代表语义审核正确。审计回放全量EX685/1034高于普通663，但子集488/703低于续训前494；不能宣称优于干净普通数据或稳定提升原模型。保留为探索性对照，不据此替换主模型。

证据：`/data/SchemaTune-Qwen/datasets/processed/cspider_audited_replay/{audited_replay,uniform_replay}/reference.jsonl`；`experiments/cspider/audited_replay/results.md`。

## 正式DPO显存与评价条件

- 新训练最长2973 token，单卡batch2及batch1均实际OOM；双卡分别放策略和冻结SFT参考后完成70步、无优化器跳步。两卡不是一个自动合并的64GB显存池。
- 统一batch32验证：冻结SFT/追加SFT/DPO的全量EX为65.86%/63.83%/64.60%；子集为70.27%/67.43%/68.14%。DPO优于本轮追加SFT，但没有超过起点。
- 多次验证选模会增加乐观偏差；单种子小分差不等于显著稳定提升。最终测试保留到方案冻结，不根据测试结果调参；本项目EX不冒充官方Spider EX。


## 偏好质量复核的新证据与最后一轮对照

- 自然05599：warm有3条产品特性记录，却只有1个不同产品，chosen的COUNT(*)错误纳入；04595：Men suits有2条产品事件记录，却只有1个不同事件。两条均排除，不再只假设chosen可能有问题。
- 构造02038先JOIN后LIMIT3不等于先选3家公司；02900等把署名行数当论文数；04750日期文本直接相减不等于真实时长，当前结果偶合同样不能证明标签正确。
- 140对投影候选中101对仅负例额外加表限定符，存在标签捷径。新版简单单表双方统一写法，并确认各自执行结果未变；格式统一不能代替语义审核。
- 02109复核纠正：rejected实际报ambiguous column name: role_code，不是纯列顺序错误，故保留；02851子查询地址列实际NOT NULL，不能见NOT IN就一刀切剔除。
- 本轮实审300对候选，进一步去重/执行核对/平衡后160对（训练118、内部留出42），自然与构造各一半，仍为银标。两组DPO仅学习率5e-6/1e-6不同，各16步约两遍；与旧70步比较还包含数据量与预算变化，不能孤立证明质量修正的因果收益。

进度及最终结果：experiments/cspider/preference_quality/；原数据及参考答案不覆盖。

## 质控DPO完成后的修复与退步

- A（5e-6）全量689/1034、子集498/703，较同条件冻结SFT净多8/4题；B（1e-6）净多3/1题。A全量修复14却新增退步6，不能只展示修复。
- A修复00056：pet_type改回真实pettype；修复00033：按concert_name分组改为concert_id。退步00270：district被改为LOCATION；退步00135：年份过滤被改为车型过滤并多加JOIN（均为cspider_dev样本）。
- 42对内部留出，两组训练后偏好准确率均73.81%；chosen平均logp变化A+0.5842/B+0.1884，rejected为-0.4948/-0.0252。该诊断不是SQL生成正确率，初始策略/合并参考精度差异仍存在。
- 训练步数从旧70改为16，数据规模、类别和格式也改变。新版小幅正向成绩不证明清洗单项有效、问题已全部解决或跨种子显著稳定；最终测试仍需在方案冻结后统一进行。

完整结果与选择记录：experiments/cspider/preference_quality/{results.md,selection.json}。

## 最终测试与解释边界

- 测试前冻结Base/SFT/DPO，2147题/40库；全量EX依次53.47%/58.22%/59.48%。DPO对SFT修复47、退步20，净多27题，不能只展示修复；相对Base累计净多129题。
- 测试来源一致子集是2092题（97.44%覆盖），不是验证的703题；不得混用分母或把验证到测试分数下降直接归因于模型变化。
- DPO可执行率95.99%仍低于Base97.90%，EX收益不等于各维度都提升。单种子与公开基准污染限制仍在，未开展跨种子或数据库聚类显著性复验。
- 三模型无缺失、参考全正常执行、batch32及末批3完全一致，无OOM回退；冻结权重哈希未变。结果只用于最终报告，不反过来调整模型或数据。

结果：experiments/cspider/final_test/results.md；冻结证据：protocol.json；交付入口：README.md与docs/REPRODUCE.md。

## GRPO奖励设计：截断、零值偶合与配置默认值

- imdb的cspider_train_08503参考COUNT(DISTINCT title)返回一行0；错误SELECT 0也能得1。现有空行/全NULL过滤拦不住，两种奖励都存在该局限；本轮只从新训练视图隔离这一题，没有改原答案或宣称解决所有碰撞。
- TRL0.23.1不会自动传finish_reason。在线奖励改用completion_ids中的EOS=151645判截断；PAD=151643不能擅自当第二EOS，否则与Trainer mask不一致。mask_truncated仅屏蔽损失，样本奖励仍参与组归一。
- 三档奖励只对完整执行成功但错误给0.1；超时/资源超限/写操作/截断均0。预测空结果在参考非空时仍可得0.1，要监控而不暗改配方；全组0.1依然无相对奖励差异。
- max_prompt_length默认512会左截Schema，本轮明确null并预检；试跑64题最大2930 tokens。本地loss_type默认dapo，disable_dropout默认False，均须显式固定，不把默认当原始GRPO设定。
- 微批1/累积16不意味着只同时生成1条；明确generation_batch_size4后才是一题四回答，每更新约四题。后续两组8步GPU试跑已验证梯度、合并身份与保存重载；初次反传因生成上下文丢失checkpoint kwargs而失败，固定非reentrant并启用输入梯度后通过。

证据：experiments/cspider/grpo_reward_design/；旧数据保留，新视图reward_design_v1为训练778、内部留出221、试跑64。

## GRPO有效信号与奖励误判

- 训练候选128题各采样4次，94题四次执行均匹配；二元奖励25组有差异，三档仅26组。SFT已学会多数训练题时，简单增加0.1分无法充分解决全同奖励问题；训练题诊断高分也不是跨数据库泛化成绩。
- cspider_train_01817问“姓名、支票余额、存款余额”，参考却按“支票余额、存款余额、姓名”输出。不能只因严格列序EX为0，就用其强化模型；本轮隔离，不改原答案。
- cspider_train_03449用聚合后的裸commission_pct条件，碰巧匹配COUNT(commission_pct)；cspider_train_04737的EXCEPT price<avg保留等于均值的商品，碰巧匹配严格price>avg。单库满分不能证明语义正确，本轮隔离这类已发现的碰撞。
- cspider_train_05143参考仅返回NULL，运行时准入报错；必须按参考风险隔离，不能将四次评分失败算成模型四次答错。
- 定向回放只改变同一候选池内的题目频率，不产生新题。75%回放来自39道曾经部分匹配的题，可能提高有效组比例，也可能过拟合；需与同预算普通回放及同加载方式SFT的完整验证结果对照。

本轮正式对照：有效组从92/512升至249/512，但1e-6下EX没有提高。1e-5、75%三档修复18题又退步18题，可执行率提高而EX持平；增加背景至65%的组合全量净增4题、703子集净增2题。不能把奖励更高、信号更多或最低Loss单独当作效果结论；完整结果见README的GRPO扩展。

- 表列修复与语义退步同时存在：00200从CountryAbbrev改为AirportCode修复字段选择；较强更新也曾把00968/00969的COUNT(DISTINCT professional_id)改成关联后COUNT(*)，把实体数混成记录数。不能只展示修复题，也不能未经二元对照就断言0.1分是唯一原因。
- 来源一致仍可能碰巧匹配：00664的新SQL按Final_Table_Made分组、再按COUNT(*)排序，当前结果匹配参考，却不等于普遍正确的排序逻辑。
- 兼容差异单列：00929的三列EXCEPT查询只有表名大小写变化，当前conda SQLite3.54.1与系统SQLite3.46.1均复现一条报错、一条成功；一列简化查询则都成功。固定环境原分保留，不能概括为所有SQLite查询大小写敏感，也不把它算作语义推理能力提升。
- GRPO的loss可因组内优势均值抵消而接近0，同时梯度非零；较大学习率下KL增长也可使loss上升。本轮看真实梯度、跳步、奖励差异、KL、截断及独立生成结果，不要求RL loss单调下降。
