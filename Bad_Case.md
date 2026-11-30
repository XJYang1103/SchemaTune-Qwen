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
