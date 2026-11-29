"""从已筛选的训练集固定抽取过拟合样本，不使用验证集或测试集。"""

import hashlib
import json
from pathlib import Path
import random
import re


def main():
    root = Path("/data/SchemaTune-Qwen/datasets/processed/cspider_reference_checked")
    source = root / "training/train_sft.jsonl"
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    lengths_path = Path(__file__).resolve().parents[1] / "experiments/cspider/sequence_lengths/details.jsonl"
    lengths = {row["id"]: row["total_tokens"] for row in map(json.loads, lengths_path.read_text().splitlines()) if row["split"] == "training"}
    eligible = [row for row in rows if lengths[row["id"]] <= 1024]
    rng = random.Random(42)
    rng.shuffle(eligible)
    # 各取八条简单与复杂查询，避免仅抽到已很容易的单表计数题。
    selected, counts, seen_sql = [], {"simple": 0, "complex": 0}, set()
    for row in eligible:
        kind = "complex" if re.search(r"\b(JOIN|GROUP BY|INTERSECT|UNION|EXCEPT)\b|\(\s*SELECT\b", row["output"], re.IGNORECASE) else "simple"
        key = (row["db_id"], row["output"])
        if counts[kind] >= 8 or key in seen_sql:
            continue
        selected.append(row)
        counts[kind] += 1
        seen_sql.add(key)
        if len(selected) == 16:
            break
    if len(selected) != 16:
        raise ValueError("候选样本不足以构造固定16题")
    output = root / "overfit"
    output.mkdir(parents=True, exist_ok=True)
    reference_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected)
    # 已固定的练习集不在后续重复运行时悄悄换题。
    target = output / "reference.jsonl"
    if target.exists() and target.read_text(encoding="utf-8") != reference_text:
        raise ValueError("已有过拟合样本与本次不同，拒绝覆盖")
    target.write_text(reference_text, encoding="utf-8")
    alpaca = [{"system": row["instruction"], "instruction": row["input"], "input": "", "output": row["output"]} for row in selected]
    registry = {"cspider_overfit": {"file_name": "train_alpaca.json", "formatting": "alpaca", "columns": {"system": "system", "prompt": "instruction", "query": "input", "response": "output"}}}
    manifest = {"purpose": "仅用于训练链路和记忆能力验收，不代表泛化效果", "seed": 42, "source_file": str(source),
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "samples": 16,
                "databases": len({row["db_id"] for row in selected}), "query_groups": counts,
                "maximum_tokens": max(lengths[row["id"]] for row in selected),
                "samples_manifest": [{"id": row["id"], "db_id": row["db_id"], "total_tokens": lengths[row["id"]]} for row in selected]}
    for name, value in [("train_alpaca.json", alpaca), ("dataset_info.json", registry), ("manifest.json", manifest)]:
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ["samples", "databases", "query_groups", "maximum_tokens"]}, ensure_ascii=False))
    print("固定样本目录：", output)


if __name__ == "__main__":
    main()
