# Bad Case 与评测注意事项

目前记录的是五题真实推理中发现的问题、工程问题及教学示例，不全部属于模型错误。完整验证集 Baseline 尚未运行。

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

下一步：运行完整验证集 Baseline，再把实际模型错误按选表列、条件、JOIN、聚合等类别补充到这里。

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
