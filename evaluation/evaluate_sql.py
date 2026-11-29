"""按样本 ID 对齐 SQL 预测，计算项目 EX、可执行率及 Spider 结构 EM。"""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import importlib.util
import json
import multiprocessing
from pathlib import Path
import re
import sqlite3
import sys
import time

import sqlglot
from sqlglot import exp


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract_sql(text):
    # 只去除包住整个回答的代码围栏，不猜测解释文字中哪一段才是答案。
    if not isinstance(text, str):
        raise ValueError("prediction 必须是字符串")
    text = text.strip()
    fenced = re.fullmatch(r"```(?:sql|sqlite)?\s*\n([\s\S]*?)\n```", text, flags=re.IGNORECASE)
    return (fenced.group(1).strip(), True) if fenced else (text, False)


def parse_query(sql):
    if len(sql) > 100000:
        raise ValueError("SQL 超过 100000 字符限制")
    statements = [item for item in sqlglot.parse(sql, read="sqlite") if item is not None]
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise ValueError("仅允许一条只读查询，不允许多语句或数据库修改")
    # 只看最外层 ORDER BY，子查询中的排序不强制最终结果有序。
    return statements[0].args.get("order") is not None


def execute_sql(db_path, sql, timeout=3.0, max_rows=100000, max_bytes=16777216):
    connection = None
    started = time.monotonic()
    try:
        ordered = parse_query(sql)
        connection = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, timeout=timeout)
        # 无损保留异常 UTF-8，同时区分 SQLite 的 TEXT 与 BLOB。
        connection.text_factory = lambda value: value.decode("utf-8", errors="surrogateescape")
        connection.execute("PRAGMA query_only=ON")
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}

        def authorize(action, arg1, arg2, database, source):
            if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in {"load_extension", "readfile", "writefile"}:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY

        connection.set_authorizer(authorize)
        connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, max_bytes)
        connection.set_progress_handler(lambda: int(time.monotonic() - started > timeout), 1000)
        cursor = connection.execute(sql)
        if cursor.description is None:
            raise ValueError("查询没有结果列")
        rows, size = [], 0
        while True:
            batch = cursor.fetchmany(256)
            if not batch:
                break
            rows.extend(batch)
            for row in batch:
                size += sum(len(v.encode("utf-8", errors="surrogateescape")) if isinstance(v, str) else len(v) if isinstance(v, bytes) else 16 for v in row)
            if len(rows) > max_rows or size > max_bytes:
                return {"status": "resource_limit"}
            if time.monotonic() - started > timeout:
                return {"status": "timeout"}
        return {"status": "ok", "rows": rows, "columns": len(cursor.description), "ordered": ordered}
    except Exception as error:
        status = "timeout" if "interrupted" in str(error).lower() else "error"
        return {"status": status, "error": f"{type(error).__name__}: {error}"[:500]}
    finally:
        if connection is not None:
            connection.close()


def results_equal(gold, prediction):
    if gold["status"] != "ok" or prediction["status"] != "ok":
        return False
    if gold["columns"] != prediction["columns"]:
        return False
    if gold["ordered"]:
        return gold["rows"] == prediction["rows"]
    # 使用多重集合，保留重复行次数；列顺序固定，不能把每行内部排序。
    return Counter(gold["rows"]) == Counter(prediction["rows"])


@lru_cache(maxsize=1)
def load_spider():
    vendor = Path(__file__).resolve().parent / "vendor/spider"
    source = json.loads((vendor / "SOURCE.json").read_text(encoding="utf-8"))
    for name, expected in source["files_sha256"].items():
        if file_hash(vendor / name) != expected:
            raise ValueError(f"上游评价文件被修改：{name}")
    # 上游文件使用绝对导入 process_sql，限定到本项目保存的固定版本。
    for name, filename in [("process_sql", "process_sql.py"), ("schematune_spider", "evaluation.py")]:
        spec = importlib.util.spec_from_file_location(name, vendor / filename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


def spider_em(gold_sql, predicted_sql, schema_entry):
    upstream = load_spider()
    schema_dict = {name.lower(): [] for name in schema_entry["table_names_original"]}
    for owner, column in schema_entry["column_names_original"]:
        if owner >= 0:
            schema_dict[schema_entry["table_names_original"][owner].lower()].append(column.lower())
    schema = upstream.Schema(schema_dict)
    try:
        gold = upstream.get_sql(schema, gold_sql)
    except Exception as error:
        return {"score": 0, "status": "gold_parse_error", "error": str(error)[:300]}
    try:
        prediction = upstream.get_sql(schema, predicted_sql)
    except Exception as error:
        return {"score": 0, "status": "prediction_parse_error", "error": str(error)[:300]}
    try:
        key_map = upstream.build_foreign_key_map(schema_entry)

        def rebuild(query):
            valid = upstream.build_valid_col_units(query["from"]["table_units"], schema)
            return upstream.rebuild_sql_col(valid, upstream.rebuild_sql_val(query), key_map)

        score = upstream.Evaluator().eval_exact_match(rebuild(prediction), rebuild(gold))
        return {"score": int(score), "status": "ok"}
    except Exception as error:
        return {"score": 0, "status": "comparison_error", "error": str(error)[:300]}



def normalize_em_aliases(sql):
    # 只处理简单 SELECT，复杂作用域先保留原样，避免误改别名引用。
    tree = sqlglot.parse_one(sql, read="sqlite")
    if not isinstance(tree, exp.Select) or len(list(tree.find_all(exp.Select))) != 1 or tree.args.get("with_"):
        return sql, "complex_query_skipped"
    output_aliases = {item.alias.lower() for item in tree.expressions if isinstance(item, exp.Alias)}
    if any(not column.table and column.name.lower() in output_aliases for column in tree.find_all(exp.Column)):
        return sql, "referenced_output_alias_skipped"
    has_table_alias = any(table.args.get("alias") for table in tree.find_all(exp.Table))
    if not output_aliases and not has_table_alias:
        return sql, "no_alias_change"
    # 仅移除未引用的输出列标签；保留字段、表达式、条件值与排序。
    tree.set("expressions", [item.this if isinstance(item, exp.Alias) else item for item in tree.expressions])
    # SQLite 序列化会将 FROM singer s 写成 FROM singer AS s。
    return tree.sql(dialect="sqlite"), "alias_normalized"


def normalized_spider_em(gold_sql, predicted_sql, schema_entry, original_em):
    try:
        gold, gold_reason = normalize_em_aliases(gold_sql)
        prediction, prediction_reason = normalize_em_aliases(predicted_sql)
        changed = gold != gold_sql or prediction != predicted_sql
        result = spider_em(gold, prediction, schema_entry) if changed else dict(original_em)
        return {**result, "normalization_applied": changed,
                "gold_sql": gold, "prediction_sql": prediction,
                "gold_normalization": gold_reason, "prediction_normalization": prediction_reason}
    except Exception as error:
        return {**original_em, "normalization_applied": False, "normalization_error": str(error)[:300]}


def score_pair(db_path, gold_sql, predicted_text, schema_entry, timeout=3.0, max_rows=100000, max_bytes=16777216):
    prediction_sql, fenced = extract_sql(predicted_text)
    gold = execute_sql(db_path, gold_sql, timeout, max_rows, max_bytes)
    prediction = execute_sql(db_path, prediction_sql, timeout, max_rows, max_bytes) if prediction_sql else {"status": "missing"}
    em = {"score": 0, "status": "missing"}
    if prediction_sql:
        try:
            parse_query(prediction_sql)
        except Exception:
            em = {"score": 0, "status": "invalid_single_query"}
        else:
            em = spider_em(gold_sql, prediction_sql, schema_entry)
    em_normalized = normalized_spider_em(gold_sql, prediction_sql, schema_entry, em) if prediction_sql and em["status"] != "invalid_single_query" else dict(em)
    return {"prediction_sql": prediction_sql, "removed_code_fence": fenced,
            "gold_execution": {k: v for k, v in gold.items() if k != "rows"},
            "prediction_execution": {k: v for k, v in prediction.items() if k != "rows"},
            "gold_result_rows": len(gold["rows"]) if gold["status"] == "ok" else None,
            "prediction_result_rows": len(prediction["rows"]) if prediction["status"] == "ok" else None,
            "execution_match": int(results_equal(gold, prediction)), "em": em, "em_normalized": em_normalized}


def _worker(sender, args):
    try:
        sender.send(score_pair(*args))
    except Exception as error:
        sender.send({"execution_match": 0, "gold_execution": {"status": "worker_error"},
                     "prediction_execution": {"status": "worker_error", "error": str(error)[:500]},
                     "em": {"score": 0, "status": "worker_error"}})
    finally:
        sender.close()


def score_isolated(*args):
    # 独立进程提供硬超时；即使 SQL 解析或 EM 解析卡住，也不会阻塞整批评价。
    context = multiprocessing.get_context("fork" if sys.platform != "win32" else "spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(sender, args))
    process.start()
    sender.close()
    try:
        if receiver.poll(2 * args[4] + 10):
            try:
                return receiver.recv()
            except EOFError:
                pass
        return {"execution_match": 0, "gold_execution": {"status": "worker_incomplete"},
                "prediction_execution": {"status": "worker_timeout" if process.is_alive() else "worker_error"},
                "em": {"score": 0, "status": "worker_incomplete"}}
    finally:
        receiver.close()
        process.join(.1)
        if process.is_alive():
            process.terminate()
            process.join(.5)
        if process.is_alive():
            process.kill()
            process.join()


def align_predictions(gold_rows, prediction_rows):
    references = {row["id"]: row for row in gold_rows}
    if len(references) != len(gold_rows) or not gold_rows:
        raise ValueError("参考样本为空或 ID 重复")
    predictions = {}
    for row in prediction_rows:
        sample_id = row["id"]
        if sample_id in predictions or sample_id not in references:
            raise ValueError(f"预测 ID 重复或不在参考集合：{sample_id}")
        if row.get("db_id", references[sample_id]["db_id"]) != references[sample_id]["db_id"]:
            raise ValueError(f"预测数据库与参考不符：{sample_id}")
        if not isinstance(row.get("prediction"), str):
            raise ValueError(f"prediction 字段必须是字符串：{sample_id}")
        predictions[sample_id] = row["prediction"]
    return [(row, predictions.get(row["id"], ""), row["id"] not in predictions) for row in gold_rows]


def summarize(details):
    total = len(details)
    if not total:
        raise ValueError("不能评价空集合")
    executable = sum(row["prediction_execution"]["status"] == "ok" for row in details)
    ex = sum(row["execution_match"] for row in details)
    em = sum(row["em"]["score"] for row in details)
    normalized_em = sum(row.get("em_normalized", row["em"])["score"] for row in details)
    return {"total": total, "executable_count": executable, "execution_match_count": ex, "em_count": em,
            "executable_rate": executable / total, "execution_accuracy": ex / total, "spider_em": em / total,
            "spider_em_normalized": normalized_em / total,
            "em_normalized_status_counts": dict(Counter(row.get("em_normalized", row["em"])["status"] for row in details)),
            "missing_prediction_count": sum(row.get("prediction_missing", False) for row in details),
            "prediction_status_counts": dict(Counter(row["prediction_execution"]["status"] for row in details)),
            "gold_status_counts": dict(Counter(row["gold_execution"]["status"] for row in details)),
            "em_status_counts": dict(Counter(row["em"]["status"] for row in details))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/SchemaTune-Qwen"))
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--gold", type=Path, help="显式指定子集仅用于冒烟验证；汇总会记录文件哈希及是否完整划分")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-kind", choices=["model_evaluation", "reference_self_check", "fixture_smoke"], default="model_evaluation")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--max-rows", type=int, default=100000)
    parser.add_argument("--max-result-bytes", type=int, default=16777216)
    args = parser.parse_args()
    if min(args.timeout, args.max_rows, args.max_result_bytes) <= 0:
        parser.error("超时和结果大小限制必须为正数")
    split_directory = {"train": "training", "dev": "validation", "test": "test"}[args.split]
    default_gold = args.data_root / f"datasets/processed/cspider_reference_checked/{split_directory}/reference.jsonl"
    gold_path = args.gold or default_gold
    gold_rows = read_jsonl(gold_path)
    aligned = align_predictions(gold_rows, read_jsonl(args.predictions))
    expected_prefix = f"cspider_{args.split}_"
    if any(not row["id"].startswith(expected_prefix) for row in gold_rows):
        raise ValueError("参考样本 ID 与 --split 不符")
    raw = args.data_root / "datasets/raw/cspider/full_CSpider/CSpider"
    schema_path = raw / ("test_data/tables_test.json" if args.split == "test" else "tables.json")
    schemas = {row["db_id"]: row for row in json.loads(schema_path.read_text(encoding="utf-8"))}
    db_root = raw / ("test_database" if args.split == "test" else "database")
    for row in gold_rows:
        if row["db_id"] not in schemas or not (db_root / row["db_id"] / f"{row['db_id']}.sqlite").is_file():
            raise ValueError(f"Schema 或数据库缺失：{row['id']}")
        if not isinstance(row.get("output"), str) or not row["output"].strip():
            raise ValueError(f"参考 SQL 缺失：{row['id']}")
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise ValueError("输出目录非空，拒绝覆盖已有实验")
    import nltk
    nltk.data.path.insert(0, str(args.data_root / "cache/nltk_data"))
    # 提前检查资源，禁止将缺依赖造成的全部失败误当模型指标。
    nltk.word_tokenize("SELECT count(*) FROM head")
    load_spider()
    details = []
    for index, (row, predicted, missing) in enumerate(aligned, 1):
        path = db_root / row["db_id"] / f"{row['db_id']}.sqlite"
        result = score_isolated(path, row["output"], predicted, schemas[row["db_id"]], args.timeout, args.max_rows, args.max_result_bytes)
        details.append({"id": row["id"], "db_id": row["db_id"], "gold_sql": row["output"], "prediction_raw": predicted, "prediction_missing": missing, "reference_quality": row.get("reference_quality", {}), **result})
        if index % 100 == 0:
            print(f"已评价 {index}/{len(aligned)}", flush=True)
    summary = summarize(details)
    eligible = [row for row in details if row.get("reference_quality", {}).get("execution_eligible") is True]
    summary["reliable_execution_subset"] = {
        "total": len(eligible),
        "coverage": len(eligible) / len(details),
        "execution_match_count": sum(row["execution_match"] for row in eligible),
        "execution_accuracy": sum(row["execution_match"] for row in eligible) / len(eligible) if eligible else None,
        "note": "按参考来源一致性预先筛选，单独报告分母；不等同官方全量 EX，也不保证所有参考语义正确。",
    }
    summary["reference_quality_counts"] = dict(Counter(row.get("reference_quality", {}).get("reason", "not_checked") for row in details))
    from importlib.metadata import version
    summary.update({"metric_version": "schematune_sql_eval_v3_reference_checked", "split": args.split, "run_kind": args.run_kind,
                    "full_processed_split": {(r["id"], r["db_id"]) for r in gold_rows} == {(r["id"], r["db_id"]) for r in read_jsonl(default_gold)},
                    "matches_default_reference_file": file_hash(gold_path) == file_hash(default_gold),
                    "gold_file": str(gold_path.resolve()), "gold_sha256": file_hash(gold_path),
                    "predictions_file": str(args.predictions.resolve()), "predictions_sha256": file_hash(args.predictions),
                    "schema_sha256": file_hash(schema_path), "timeout_seconds": args.timeout,
                    "evaluator_sha256": file_hash(Path(__file__)),
                    "database_sha256": {db_id: file_hash(db_root / db_id / f"{db_id}.sqlite") for db_id in sorted({row["db_id"] for row in gold_rows})},
                    "max_rows": args.max_rows, "max_result_bytes": args.max_result_bytes,
                    "ex_rules": {"column_order": "strict", "row_order": "ordered_if_gold_has_outer_order_by_otherwise_multiset",
                                 "duplicates": "preserved", "values": "exact_python_equality_no_rounding_no_gold_value_injection",
                                 "empty_results": "require_equal_column_count", "text_decoding": "utf8_surrogateescape"},
                    "em_alias_normalization": "简单 SELECT 补全表别名 AS、移除未引用的输出列别名；原始 EM 和 EX 保留；不改条件值；复杂查询或引用输出别名时跳过",
                    "spider_em_rules": {"disable_value": True, "disable_distinct": True, "upstream": json.loads((Path(__file__).parent / "vendor/spider/SOURCE.json").read_text())},
                    "versions": {"python": sys.version, "sqlite": sqlite3.sqlite_version, "sqlglot": version("sqlglot"), "nltk": version("nltk")},
                    "note": "项目 EX 不是 Spider 官方 EX 或 Test Suite Accuracy；缺失、失败及参考不可执行均保留在分母，错误单独记录。"})
    output.mkdir(parents=True, exist_ok=True)
    with (output / "details.jsonl").open("w", encoding="utf-8") as stream:
        for row in details:
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ["total", "executable_rate", "execution_accuracy", "spider_em", "spider_em_normalized", "missing_prediction_count"]}, ensure_ascii=False), flush=True)
    print("结果目录：", output, flush=True)


if __name__ == "__main__":
    main()
