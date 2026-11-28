"""核对 CSpider 与官方 Spider 参考 SQL，生成保守筛选的数据，不改写问题或答案。"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

import sqlglot


SOURCE_URL = "https://drive.usercontent.google.com/download?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t"
SOURCE_SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def signature(sql, mask_literals=False):
    # 保留字符串大小写与数值；只忽略非引用标识符大小写、空白及结尾分号。
    tokens = []
    for token in sqlglot.Tokenizer(dialect="sqlite").tokenize(sql):
        if token.token_type.name == "SEMICOLON":
            continue
        quoted = sql[token.start:token.start + 1] in {"'", '"'}
        value = "<quoted>" if mask_literals and quoted else token.text if quoted else token.text.lower()
        tokens.append(("quoted" if quoted else token.token_type.name, value))
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/SchemaTune-Qwen"))
    args = parser.parse_args()
    root = args.data_root
    raw = root / "datasets/raw/spider"
    archive = raw / "spider_data.zip"
    raw.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        with urllib.request.urlopen(SOURCE_URL, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SOURCE_SHA256:
            raise ValueError("Spider 下载结果 SHA256 不匹配")
        archive.write_bytes(content)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Spider 原始包与固定版本不符")
    with zipfile.ZipFile(archive) as bundle:
        sources = {}
        for name in ["train_spider.json", "train_others.json", "dev.json", "test.json"]:
            content = bundle.read("spider_data/" + name)
            (raw / name).write_bytes(content)
            sources[name] = json.loads(content)
    english = {"train": sources["train_spider.json"] + sources["train_others.json"],
               "dev": sources["dev.json"], "test": sources["test.json"]}
    original = root / "datasets/raw/cspider/full_CSpider/CSpider"
    processed = root / "datasets/processed/cspider_reference_checked"
    audits = root / "datasets/audit/cspider_reference_checked"
    report = {"policy": "不恢复英文常量、不改中文问题。训练仅保留参考 SQL 与原始来源一致且可执行、没有同题多答案风险的样本；全量评价保留官方分母，可靠 EX 子集独立报告。此一致性检查不是语义正确性证明。",
              "source_url": SOURCE_URL, "source_sha256": SOURCE_SHA256, "splits": {}}
    for split, label in [("train", "training"), ("dev", "validation"), ("test", "test")]:
        raw_path = original / ("test_data/test.json" if split == "test" else f"{split}.json")
        cn = json.loads(raw_path.read_text(encoding="utf-8"))
        en = english[split]
        if len(cn) != len(en):
            raise ValueError(f"{split} 原始中英文样本数不一致，拒绝按位置配对")
        rows = [json.loads(line) for line in (root / f"datasets/processed/cspider_v1/{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        targets = defaultdict(set)
        for row in rows:
            targets[(row["db_id"], row["input"])].add(row["output"])
        reference_rows, eligible, records = [], [], []
        for row in rows:
            index = int(row["id"].rsplit("_", 1)[-1])
            source = en[index]
            reason = "source_sql_consistent"
            if row["db_id"] != source["db_id"]:
                reason = "source_database_mismatch"
            else:
                try:
                    if signature(row["output"]) != signature(source["query"]):
                        reason = "changed_quoted_values" if signature(row["output"], True) == signature(source["query"], True) else "changed_structure_or_numbers"
                except Exception:
                    reason = "source_comparison_error"
            if row["reference_execution"] != "ok":
                reason = "reference_execution_failed"
            if split == "train" and len(targets[(row["db_id"], row["input"])]) > 1:
                reason = "same_question_multiple_answers"
            quality = {"execution_eligible": reason == "source_sql_consistent", "reason": reason,
                       "source_index": index, "source_file": "train_spider.json" if split == "train" and index < 7000 else "train_others.json" if split == "train" else "dev.json" if split == "dev" else "test.json"}
            reference_rows.append({**row, "reference_quality": quality})
            if quality["execution_eligible"]:
                eligible.append(reference_rows[-1])
            # 记录所有排除原因，但不向模型提供英文问题或原始 SQL 提示。
            records.append({"id": row["id"], "db_id": row["db_id"], **quality})
        write_jsonl(processed / label / "reference.jsonl", reference_rows)
        write_jsonl(processed / label / "reliable_reference.jsonl", eligible)
        write_jsonl(audits / label / "details.jsonl", records)
        counts = dict(Counter(row["reason"] for row in records))
        stats = {"official_samples": len(cn), "standardized_samples": len(rows), "eligible_samples": len(eligible), "reasons": counts}
        write_json(audits / label / "summary.json", stats)
        report["splits"][label] = stats
        if split == "train":
            write_jsonl(processed / label / "train_sft.jsonl", eligible)
            # 与推理一致：任务要求放 system，Schema 与问题放 user。
            alpaca = [{"system": row["instruction"], "instruction": row["input"], "input": "", "output": row["output"]} for row in eligible]
            write_json(processed / label / "train_alpaca.json", alpaca)
            write_json(processed / label / "dataset_info.json", {"cspider_reference_checked": {"file_name": "train_alpaca.json", "formatting": "alpaca", "columns": {"system": "system", "prompt": "instruction", "query": "input", "response": "output"}}})
        print(label, stats, flush=True)
    write_json(raw / "source_manifest.json", {"official_page": "https://yale-lily.github.io/spider", "download_url": SOURCE_URL,
               "archive_sha256": SOURCE_SHA256, "license_declared_by_official_page": "CC BY-SA 4.0",
               "files_sha256": {name: hashlib.sha256((raw / name).read_bytes()).hexdigest() for name in sources}})
    project = Path(__file__).resolve().parents[1]
    write_json(project / "experiments/cspider_reference_quality/summary.json", report)
    write_json(processed / "manifest.json", report)


if __name__ == "__main__":
    main()
