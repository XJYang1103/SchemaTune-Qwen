# SQL 评价

当前实现 `schematune_sql_eval_v2_aliases`，保留 v1 原始评价规则并新增别名规范化 EM。输入为固定划分的参考文件和按 ID 保存的模型预测，输出逐题结果及汇总。不加载模型、不修改原始数据库。

## 三个指标

| 汇总字段 | 定义 |
| --- | --- |
| `executable_rate` | 单条查询通过解析和只读 SQLite 完整执行、未超时且未超资源限制的样本数 / 全部参考样本数 |
| `execution_accuracy` | 按项目规则，预测与参考结果匹配的样本数 / 全部参考样本数 |
| `spider_em` | 通过单查询检查后，使用固定 Spider 实现计算结构匹配的样本数 / 全部参考样本数 |

指标取值 0—1。缺失、空回答、语法错误、超时和资源限制均留在分母。参考 SQL 的执行或解析错误同样保留并单独统计，不能静默丢弃。预测 ID 重复、未知 ID、数据库错配或参考文件缺字段会中止运行，避免错误对齐。

## 项目 EX 规则

- 不比较 SQL 字符串，也不只比较返回行数；比较实际结果值。
- 列顺序严格一致，列别名不影响比较。参考 SQL 最外层有 `ORDER BY` 时比较行顺序；否则用多重集合，忽略行顺序、保留重复行次数。
- 空结果也检查结果列数，不把一列空结果与两列空结果视为相同。
- NULL 保留；字符串精确匹配；数字使用 Python 精确相等判断，不加浮点容差或四舍五入。整数与数值相等的浮点数可相等。
- 不替换预测值、不移除 DISTINCT、不做人工 SQL 纠正。仅去除包住整个回答的 Markdown SQL 代码围栏和首尾空白，记录是否处理；夹杂解释的回答不猜测截取。
- 非 UTF-8 文本使用 `surrogateescape` 无损读取，TEXT 与 BLOB 保持不同类型。
- 默认每条 SQL 10 秒、最多 100000 行、结果内容最多 16 MiB。每对 SQL 另有进程硬超时，结果超限记失败。
- 原始数据库只读打开，拒绝多语句、写入、ATTACH、PRAGMA 和扩展加载。SQLGlot 无法解析的查询计失败，因此可执行率是本评价器接受的可执行查询比例，不等同于覆盖全部 SQLite 方言的语法合法率。

本项目 EX **不是 Spider 官方 EX，也不是多数据库 Test Suite Accuracy**。项目 EX 严格比较列顺序；单个数据库可能产生偶然相同的空结果或边界结果，无法证明语义等价。排序值并列时，位置比较可能对等价查询不利。不同浮点运算写法也可能出现精度差异。比较模型时必须使用同一版本和规则，不与不同协议的榜单数值直接比较。

## Spider EM 来源与局限

固定官方仓库 `https://github.com/taoyds/spider` 的提交 `b7b5b8c890cd30e35427348bb9eb8c6d1350ca7c`，上游文件未修改，保留 Apache-2.0 LICENSE 和 README。路径、提交及哈希见 `vendor/spider/SOURCE.json`；加载前核验哈希。

包装层使用 Schema 元数据构造上游 Schema，并执行上游的外键归一化、值处理和 `Evaluator.eval_exact_match()`。沿用默认 `DISABLE_VALUE=True`、`DISABLE_DISTINCT=True`：条件值或 DISTINCT 错误可能仍获得 EM 分数。上游解析器不支持的写法即使 SQLite 能执行，也可能 EM 解析失败，单独记录。为拒绝多语句等非查询回答，进入 EM 前先执行与 EX 相同的单查询检查。

NLTK 官方分词资源固定提交和压缩包哈希写在 `fetch_eval_resources.py`。资源位于数据盘缓存，运行评价时不联网。当前环境已具备 `sqlglot`、`nltk`，没有重新安装或升级依赖。

## 输入与命令

预测文件使用 JSONL，每行一条，必须有 `id` 和字符串 `prediction`；`db_id` 可选，提供时必须与参考一致。顺序不限；缺少的 ID 按失败计入分母。

```json
{"id":"cspider_dev_00000","db_id":"concert_singer","prediction":"SELECT count(*) FROM singer;"}
```

```bash
cd /home/SFT_project/SchemaTune-Qwen

# 新环境中获取固定分词资源；本服务器已准备好，无需重复运行。
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python evaluation/fetch_eval_resources.py --data-root /data/SchemaTune-Qwen

# 以下预测路径是使用示例；真实模型预测尚未生成。
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python evaluation/evaluate_sql.py \
  --split dev \
  --predictions /data/SchemaTune-Qwen/evaluations/base_dev/predictions.jsonl \
  --output-dir /data/SchemaTune-Qwen/evaluations/base_dev/metrics
```

输出：`summary.json` 包含指标、状态分布、文件与数据库哈希、运行类型、版本及比较规则；`details.jsonl` 包含逐题预测、参考、执行状态、EX 和 EM。非空输出目录禁止覆盖。正式比较采用完整划分，`--gold` 仅用于显式子集验证；汇总字段 `full_processed_split` 标明是否与完整处理文件一致。

## 验证与当前进度

```bash
cd /home/SFT_project/SchemaTune-Qwen/evaluation
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python -m unittest -v test_evaluate_sql
```

21 项测试覆盖别名、错误条件与值、重复行、行列顺序、空结果、NULL、异常编码、代码围栏、只读限制、超时、资源限制、预测错配和缺失分母。真实验证集参考答案自检与五题混合正反例的统计见项目 `experiments/sql_evaluation_validation.json`。

参考答案自检使用参考 SQL 充当预测，只验证评价器，不是模型 Baseline，不代表模型效果。没有对正式测试集执行预测或评价。

## 当前需要阅读的代码

先读 `evaluate_sql.py` 的 `results_equal()`，理解“有排序比较列表，无排序比较多重集合”；再读 `score_pair()` 看预测与参考如何进入同一个评价流程；最后读 `summarize()` 理解固定分母。路径安全、进程生命周期与上游解析器目前可以略读。

## 别名兼容（v2）

`normalize_em_aliases()` 只处理简单 SELECT：补全表别名的 AS，并移除未被引用的输出列别名。存在嵌套 SELECT、CTE、集合运算或输出别名引用时保守跳过。不改字段、条件常量和原始预测，也不修改上游源码。参考与预测均采用相同规则。

逐题 `em` 和汇总 `spider_em` 继续保留原始 Spider 评分；新增 `em_normalized`、`spider_em_normalized` 保存别名规范化后评分，并记录实际参与评分的 SQL。它是项目适配指标，不直接等同于官方榜单 EM。EX 始终执行原始 SQL。

本次只复用五条真实预测重新评价：可执行率 100%、EX 80%、原始 EM 40%、规范化 EM 100%。结果位于 `/data/SchemaTune-Qwen/evaluations/base_dev_smoke_v2/metrics_alias_v1/`，项目记录见 `experiments/base_dev_alias_evaluation.json`。模型没有重新推理；本次仅验证这五条和必要的别名引用场景，没有重跑 v1 的 21 项测试及全量参考自检。

例如 `FROM singer s` 转成 `FROM singer AS s`；`AVG(age) AS Average_Age` 在该别名未被其他表达式引用时转成 `AVG(age)`。若存在 `ORDER BY Average_Age`，保留原样，不直接删掉别名。第 5 题中文常量与数据库内容不一致的问题仍保留，规范化 EM 通过不说明常量正确。

## 当前参考质量协议（v3）

默认读取 `cspider_reference_checked/<split>/reference.jsonl`，沿用原始 EX 与两种 EM，新增 `reliable_execution_subset` 独立记录来源一致子集的 total、coverage、execution_accuracy；不缩小全量指标分母。规则和当前有效命令见 `experiments/cspider_reference_quality/README.md`。旧版自检分数仅对应当时记录的代码版本，不代表完整 Baseline。

当前默认SQL执行超时已改为10秒：旧3秒结果出现参考SQL偶发超时，双方按统一10秒顺序重新评分，原始分数保留；当前结果见 `experiments/cspider/error_analysis/README.md`。
