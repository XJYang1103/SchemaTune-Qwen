"""使用本地模型 Tokenizer 统计训练和验证序列长度，不加载模型、不使用 GPU。"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    report = {"model_path": str(args.model_path), "definition": "system=instruction，user=input，assistant=output，计入模型原生 Chat Template 特殊 token；不截断", "splits": {}}
    for split in ["train", "dev"]:
        filename = "train_sft" if split == "train" else "dev"
        path = args.data_root / f"datasets/processed/cspider_v1/{filename}.jsonl"
        values = []
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            messages = [{"role": "system", "content": row["instruction"]}, {"role": "user", "content": row["input"]}, {"role": "assistant", "content": row["output"]}]
            length = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False))
            values.append((length, row["id"]))
        lengths = sorted(length for length, _ in values)
        quantile = lambda p: lengths[min(len(lengths) - 1, int((len(lengths) - 1) * p))]
        report["splits"][split] = {"samples": len(lengths), "min": lengths[0], "p50": quantile(.5), "p90": quantile(.9), "p95": quantile(.95), "p99": quantile(.99), "max": lengths[-1],
                                    "over_cutoff": {str(limit): sum(n > limit for n in lengths) for limit in [1024, 2048, 3072, 4096]},
                                    "over_4096_ids": [sample_id for length, sample_id in values if length > 4096]}
        print(split, report["splits"][split], flush=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "cspider_token_lengths.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
