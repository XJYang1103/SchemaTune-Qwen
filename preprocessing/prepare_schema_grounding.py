"""固定两组Schema忠实性实验的数据；只改输入，不修改问题、SQL答案或筛选集合。"""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments
from inspect_lengths import summarize
from prepare_cspider import write_json, write_jsonl


GROUNDING_RULES = " 表名、列名必须逐字使用Schema中的原始标识符，不得自行改写拼写、增删下划线或虚构字段；每个字段须属于对应表或别名。多表查询优先依据给定外键选择连接条件，并核对中间连接表。"
EXPERIMENTS = {"sft_schema_rules": "original", "sft_qualified_schema": "qualified"}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qualified_schema(schema):
    # 每列带真实所属表；外键改为等式，不增加推测关系或数据库内容。
    tables = schema["table_names_original"]
    columns = schema["column_names_original"]
    primary = set(schema["primary_keys"])
    quote = lambda name: '"' + name.replace('"', '""') + '"'
    lines = []
    owners = set()
    for index, (owner, column) in enumerate(columns):
        if owner < 0:
            continue
        owners.add(owner)
        suffix = " PRIMARY KEY" if index in primary else ""
        lines.append(f"{quote(tables[owner])}.{quote(column)} {schema['column_types'][index]}{suffix}")
    # 保留理论上没有字段的表，不能因表示变化删除Schema信息。
    for index, table in enumerate(tables):
        if index not in owners:
            lines.append(f"TABLE {quote(table)}")
    lines.append("外键连接：")
    for left, right in schema["foreign_keys"]:
        lt, lc = columns[left]
        rt, rc = columns[right]
        lines.append(f"{quote(tables[lt])}.{quote(lc)} = {quote(tables[rt])}.{quote(rc)}")
    return "\n".join(lines)


def transform_input(instruction, user_input, schema, representation):
    # 函数不接收参考SQL，确保新提示只由原提示及Schema构造。
    system = instruction + GROUNDING_RULES
    if representation == "original":
        return system, user_input
    schema_text, separator, question = user_input.partition("\n\n问题：\n")
    if not separator or not schema_text.startswith("数据库 Schema：\n"):
        raise ValueError("输入缺少固定Schema或问题分隔符")
    return system, "数据库 Schema：\n" + qualified_schema(schema) + separator + question


def alpaca(rows):
    return [{"system": row["instruction"], "instruction": row["input"], "input": "", "output": row["output"]} for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/SchemaTune-Qwen"))
    parser.add_argument("--model-path", type=Path, default=Path("/data/qwen-project/models/Qwen3-4B-Instruct-2507"))
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    source = args.data_root / "datasets/processed/cspider_reference_checked"
    source_files = {"training": source / "training/train_sft.jsonl", "validation": source / "validation/reference.jsonl"}
    originals = {split: read_rows(path) for split, path in source_files.items()}
    assert len(originals["training"]) == 5233 and len(originals["validation"]) == 1034
    assert {r["db_id"] for r in originals["training"]}.isdisjoint({r["db_id"] for r in originals["validation"]})
    assert all(row["reference_quality"]["execution_eligible"] for row in originals["training"])
    schemas_path = args.data_root / "datasets/raw/cspider/full_CSpider/CSpider/tables.json"
    schemas = {s["db_id"]: s for s in json.loads(schemas_path.read_text())}
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    template = get_template_and_fix_tokenizer(tokenizer, DataArguments(template="qwen3_nothink"))
    report = {"source_files": {k: {"path": str(p), "sha256": digest(p)} for k, p in source_files.items()},
              "schemas_sha256": digest(schemas_path), "template": "qwen3_nothink", "cutoff_len": 4096,
              "test_set_read": False, "training_validation_database_overlap": [], "grounding_rules": GROUNDING_RULES,
              "definition": "实际LF模板完整输入+答案长度；只改输入，训练与验证ID、SQL和质量标记不变；不读取测试集。", "experiments": {}}
    for name, representation in EXPERIMENTS.items():
        target = args.data_root / "datasets/processed" / name
        if target.exists():
            raise ValueError(f"实验数据目录已存在，拒绝覆盖：{target}")
        stats = {}; details = []; samples = {}
        for split, original_rows in originals.items():
            rows = []
            for original in original_rows:
                system, user = transform_input(original["instruction"], original["input"], schemas[original["db_id"]], representation)
                row = original | {"instruction": system, "input": user}
                assert row["input"].split("\n\n问题：\n", 1)[1] == original["input"].split("\n\n问题：\n", 1)[1]
                assert all(row[k] == original[k] for k in ["id", "db_id", "output", "reference_quality"])
                messages = [{"role": "user", "content": user}, {"role": "assistant", "content": row["output"]}]
                prompt, answer = template.encode_oneturn(tokenizer, messages, system=system)
                total = len(prompt) + len(answer) + int(template.efficient_eos)
                if total > 4096:
                    raise ValueError(f"样本超过4096，须先确定长度策略：{row['id']}={total}")
                details.append({"split": split, "id": row["id"], "db_id": row["db_id"], "total_tokens": total})
                rows.append(row)
            stats[split] = summarize([r["total_tokens"] for r in details if r["split"] == split])
            write_jsonl(target / split / "reference.jsonl", rows)
            if split == "training":
                write_json(target / split / "train_alpaca.json", alpaca(rows))
            else:
                eligible = [r for r in rows if r["reference_quality"]["execution_eligible"]]
                assert len(eligible) == 703
                write_jsonl(target / split / "reliable_reference.jsonl", eligible)
                write_json(target / split / "eval_alpaca.json", alpaca(eligible))
            samples[split] = {"id": rows[0]["id"], "before": original_rows[0], "after": rows[0]}
        registry = {
            "cspider_training": {"file_name": "train_alpaca.json", "formatting": "alpaca", "columns": {"system": "system", "prompt": "instruction", "query": "input", "response": "output"}},
            "cspider_validation": {"file_name": str(target / "validation/eval_alpaca.json"), "formatting": "alpaca", "columns": {"system": "system", "prompt": "instruction", "query": "input", "response": "output"}},
        }
        write_json(target / "training/dataset_info.json", registry)
        manifest = {"experiment": name, "representation": representation, "splits": stats,
                    "files_sha256": {str(p.relative_to(target)): digest(p) for p in sorted(target.rglob("*")) if p.is_file()},
                    "source_files": report["source_files"], "question_sql_and_quality_unchanged": True, "test_set_read": False}
        write_json(target / "manifest.json", manifest)
        out = args.report_dir / name
        write_json(out / "summary.json", manifest)
        write_json(out / "sample.json", samples)
        write_jsonl(out / "details.jsonl", details)
        report["experiments"][name] = manifest
        print(name, json.dumps(stats, ensure_ascii=False), flush=True)
    write_json(args.report_dir / "summary.json", report)


if __name__ == "__main__":
    main()
