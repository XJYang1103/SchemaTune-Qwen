"""核查官方 CSpider，生成可追溯的训练数据；只使用 Python 标准库。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import zipfile


ARCHIVE_SHA256 = "edea769706e91bd71741e61de30c41ab8da97b365e15eb492c02ed281f3ebaf8"
SOURCE_URL = "https://drive.usercontent.google.com/download?id=1ecF1YUhbvFgN6lXzzIQeEwdiuhWj_o32&export=download&confirm=t"
INSTRUCTION = "根据给定的数据库 Schema 回答中文问题，生成一条 SQLite 查询。只输出 SQL，不要解释，也不要使用 Markdown 代码块。"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def extract_checked(archive, target):
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError("原始压缩包 SHA256 不匹配，停止处理")
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            destination = (target / member.filename).resolve()
            if not destination.is_relative_to(target.resolve()):
                raise ValueError(f"压缩包包含越界路径：{member.filename}")
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"压缩包包含符号链接：{member.filename}")
        bad_member = bundle.testzip()
        if bad_member:
            raise ValueError(f"压缩包 CRC 校验失败：{bad_member}")
        for member in bundle.infolist():
            destination = target / member.filename
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            content = bundle.read(member)
            if destination.exists():
                if destination.read_bytes() != content:
                    raise ValueError(f"原始文件被修改，拒绝覆盖：{destination}")
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)


def schema_text(schema):
    # 使用真实标识符，保留字段类型与主外键；不把归一化名称当作真实列名。
    tables = schema["table_names_original"]
    columns = schema["column_names_original"]
    types = schema["column_types"]
    quote = lambda name: '"' + name.replace('"', '""') + '"'
    primary_keys = set(schema["primary_keys"])
    blocks = []
    for table_index, name in enumerate(tables):
        fields = []
        for column_index, (owner, column) in enumerate(columns):
            if owner == table_index:
                suffix = " [PRIMARY KEY]" if column_index in primary_keys else ""
                fields.append(f"  {quote(column)} {types[column_index]}{suffix}")
        blocks.append(f"TABLE {quote(name)} (\n" + ",\n".join(fields) + "\n)")
    for left, right in schema["foreign_keys"]:
        lt, lc = columns[left]
        rt, rc = columns[right]
        blocks.append(f"FOREIGN KEY {quote(tables[lt])}.{quote(lc)} -> {quote(tables[rt])}.{quote(rc)}")
    return "\n\n".join(blocks)


def readonly_connection(path, timeout):
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=timeout)
    # 部分原始数据库含非 UTF-8 文本，按字节读取，避免把解码错误误报成 SQL 错误。
    conn.text_factory = bytes
    conn.execute("PRAGMA query_only = ON")
    # 只允许查询、函数调用和 CTE，禁止写入、ATTACH、PRAGMA 等副作用。
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    conn.set_authorizer(lambda action, *args: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
    deadline = time.monotonic() + timeout
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
    return conn


def execute_reference(db_path, query, timeout):
    started = time.monotonic()
    conn = None
    try:
        conn = readonly_connection(db_path, timeout)
        cursor = conn.execute(query)
        if cursor.description is None:
            raise ValueError("参考 SQL 没有返回查询结果")
        count = 0
        # 分批读取，核查完整执行，同时限制 Python 端内存。
        while True:
            batch = cursor.fetchmany(1000)
            if not batch:
                break
            count += len(batch)
            if time.monotonic() - started > timeout:
                raise TimeoutError("读取结果超时")
        return {"status": "ok", "result_rows": count, "elapsed_seconds": round(time.monotonic() - started, 4)}
    except (sqlite3.Error, ValueError, TimeoutError) as error:
        return {"status": "timeout" if "interrupt" in str(error) or isinstance(error, TimeoutError) else "error", "error": str(error)}
    finally:
        if conn is not None:
            conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--sql-timeout", type=float, default=3.0)
    args = parser.parse_args()
    raw = args.data_root / "datasets/raw/cspider"
    archive = raw / "full_CSpider.zip"
    extract_checked(archive, raw)
    root = raw / "full_CSpider/CSpider"
    processed = args.data_root / "datasets/processed/cspider_v1"
    splits_dir = args.data_root / "datasets/splits/cspider_v1"
    audit_dir = args.data_root / "datasets/audit/cspider_v1"
    schema_files = {"train_dev": root / "tables.json", "test": root / "test_data/tables_test.json"}
    schemas = {}
    for name, path in schema_files.items():
        rows = load_json(path)
        mapping = {row["db_id"]: row for row in rows}
        if len(mapping) != len(rows):
            raise ValueError(f"Schema 出现重复 db_id：{path}")
        schemas[name] = mapping
        
    split_paths = {"train": root / "train.json", "dev": root / "dev.json", "test": root / "test_data/test.json"}
    datasets = {name: load_json(path) for name, path in split_paths.items()}
    db_sets = {name: {row["db_id"] for row in rows} for name, rows in datasets.items()}
    overlaps = {f"{left}_{right}": sorted(db_sets[left] & db_sets[right]) for left, right in [("train", "dev"), ("train", "test"), ("dev", "test")]}
    if any(overlaps.values()):
        raise ValueError(f"数据库划分泄漏：{overlaps}")
    report = {"archive_sha256": ARCHIVE_SHA256, "source_url": SOURCE_URL, "sqlite_version": sqlite3.sqlite_version,
                "sql_timeout_seconds": args.sql_timeout, "database_overlap": overlaps, "splits": {},
                "policy": {"train": "标准化数据仅删除同库、同问题、同 SQL 的完全重复项；SFT 文件另外排除参考 SQL 执行失败项，不修改原 SQL",
                        "dev_test": "保留官方全部样本和分母，包括重复项和参考 SQL 执行失败项；不得用于训练或偏好数据构造",
                        "test_access": "仅核查完整性和参考 SQL，不进行模型预测、提示词调优或语义错误分析"}}
    for split, rows in datasets.items():
        mapping = schemas["test" if split == "test" else "train_dev"]
        database_dir = root / ("test_database" if split == "test" else "database")
        records, execution, manifest, duplicate_ids, seen = [], [], [], [], set()
        question_targets = {}
        question_records = {}
        schema_mismatches = {}
        for index, row in enumerate(rows):
            sample_id = f"cspider_{split}_{index:05d}"
            for key in ["db_id", "question", "query"]:
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"字段缺失或为空：{sample_id} {key}")
            db_id = row["db_id"]
            schema = mapping[db_id]
            db_path = database_dir / db_id / f"{db_id}.sqlite"
            if not db_path.is_file():
                raise FileNotFoundError(db_path)
            if db_id not in schema_mismatches:
                with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
                    physical = {name.casefold(): name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    problems = []
                    for table_id, table in enumerate(schema["table_names_original"]):
                        if table.casefold() not in physical:
                            problems.append({"missing_table": table})
                            continue
                        escaped = physical[table.casefold()].replace('"', '""')
                        actual = {r[1].casefold() for r in conn.execute(f'PRAGMA table_info("{escaped}")')}
                        for owner, column in schema["column_names_original"]:
                            if owner == table_id and column.casefold() not in actual:
                                problems.append({"table": table, "missing_column": column})
                    schema_mismatches[db_id] = problems
            result = execute_reference(db_path, row["query"], args.sql_timeout)
            execution.append({"id": sample_id, "db_id": db_id, **result})
            key = (db_id, row["question"], row["query"])
            duplicate = key in seen
            seen.add(key)
            if duplicate:
                duplicate_ids.append(sample_id)
            question_targets.setdefault((db_id, row["question"]), set()).add(row["query"])
            question_records.setdefault((db_id, row["question"]), []).append({"id": sample_id, "query": row["query"]})
            keep = split != "train" or not duplicate
            manifest.append({"id": sample_id, "source_index": index, "db_id": db_id, "keep": keep,
                            "reason": "exact_duplicate" if not keep else "retained", "reference_execution": result["status"],
                            "sft_keep": split == "train" and keep and result["status"] == "ok"})
            if keep:
                prompt = "数据库 Schema：\n" + schema_text(schema) + "\n\n问题：\n" + row["question"]
                records.append({
                    "id": sample_id, 
                    "db_id": db_id, 
                    "instruction": INSTRUCTION,
                    "input": prompt, 
                    "output": row["query"], 
                    "reference_execution": result["status"]})
        write_jsonl(processed / f"{split}.jsonl", records)
        # 只有训练集生成框架注册文件，防止把测试集误选成训练数据。
        if split == "train":
            sft_rows = [row for row in records if row["reference_execution"] == "ok"]
            write_jsonl(processed / "train_sft.jsonl", sft_rows)
            write_json(processed / "train_alpaca.json", [{k: row[k] for k in ["instruction", "input", "output"]} for row in sft_rows])
            write_json(processed / "dataset_info.json", {"cspider_train_v1": {"file_name": "train_alpaca.json", "formatting": "alpaca", "columns": {"prompt": "instruction", "query": "input", "response": "output"}}})
            write_json(audit_dir / "train_same_question_multiple_sql.json", [{"db_id": key[0], "question": key[1], "records": question_records[key]} for key, targets in question_targets.items() if len(targets) > 1])
        write_jsonl(splits_dir / f"{split}_manifest.jsonl", manifest)
        write_jsonl(audit_dir / f"{split}_reference_execution.jsonl", execution)
        summary = {"original_samples": len(rows), "processed_samples": len(records), "databases": len(db_sets[split]),
                    "exact_duplicate_rows": len(duplicate_ids), "same_question_multiple_sql_groups": sum(len(v) > 1 for v in question_targets.values()),
                    "reference_execution": dict(Counter(r["status"] for r in execution)),
                    "schema_database_mismatch_count": sum(bool(v) for v in schema_mismatches.values())}
        report["splits"][split] = summary
        if split == "train":
            summary["sft_samples"] = len(sft_rows)
        write_json(audit_dir / f"{split}_schema_mismatches.json", {k: v for k, v in schema_mismatches.items() if v})
        print(split, json.dumps(summary, ensure_ascii=False), flush=True)
    inventory = [{"path": str(path.relative_to(raw)), "bytes": path.stat().st_size, "sha256": digest(path)} for path in sorted(root.rglob("*")) if path.is_file()]
    write_json(raw / "source_manifest.json", {"official_page": "https://taolusi.github.io/CSpider-explorer/", "download_url": SOURCE_URL,
                "archive": archive.name, "archive_bytes": archive.stat().st_size, "archive_sha256": ARCHIVE_SHA256,
                "license_as_declared_on_official_page": "CC BY-SA 4.0", "note": "保存原始包和原始 README；引用 CSpider、Spider 及 README 要求的来源；许可声明不代表逐项核验底层数据库权利。", "files": inventory})
    report["source_files_sha256"] = {str(path.relative_to(root)): digest(path) for path in [*split_paths.values(), *schema_files.values()]}
    report["processed_files_sha256"] = {path.name: digest(path) for path in sorted(processed.iterdir()) if path.is_file()}
    write_json(args.report_dir / "cspider_data_audit.json", report)
    print("报告：", args.report_dir / "cspider_data_audit.json", flush=True)


if __name__ == "__main__":
    main()
