"""按实际 LLaMA Factory 模板统计当前训练与验证序列长度，不加载模型权重。"""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments


def summarize(values):
    lengths = sorted(values)
    if not lengths:
        raise ValueError("输入数据为空")
    quantile = lambda p: lengths[int((len(lengths) - 1) * p)]
    return {"samples": len(lengths), "min": lengths[0], "p50": quantile(.5), "p90": quantile(.9),
            "p95": quantile(.95), "p99": quantile(.99), "max": lengths[-1],
            "over_cutoff": {str(limit): sum(value > limit for value in lengths) for limit in [1024, 2048, 3072, 4096]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/SchemaTune-Qwen"))
    parser.add_argument("--model-path", type=Path, default=Path("/data/qwen-project/models/Qwen3-4B-Instruct-2507"))
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--template", default="qwen3_nothink")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    template = get_template_and_fix_tokenizer(tokenizer, DataArguments(template=args.template))
    root = args.data_root / "datasets/processed/cspider_reference_checked"
    sources = {"training": root / "training/train_sft.jsonl", "validation": root / "validation/reference.jsonl"}
    report = {"model_path": str(args.model_path), "template": args.template,
              "definition": "实际训练模板；system=instruction，user=input，assistant=output；包含角色标记与结束符；完整编码、不截断、不补齐到固定长度。",
              "splits": {}}
    details = []
    for split, path in sources.items():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        split_details = []
        for row in rows:
            messages = [{"role": "user", "content": row["input"]}, {"role": "assistant", "content": row["output"]}]
            # 使用与训练相同的模板编码，避免只按字符数或仅按问题长度估算。
            prompt_ids, response_ids = template.encode_oneturn(tokenizer, messages, system=row["instruction"])
            ending = 1 if template.efficient_eos else 0
            split_details.append({"split": split, "id": row["id"], "db_id": row["db_id"],
                                  "prompt_tokens": len(prompt_ids), "response_tokens": len(response_ids) + ending,
                                  "total_tokens": len(prompt_ids) + len(response_ids) + ending})
        stats = summarize([row["total_tokens"] for row in split_details])
        stats["prompt_max"] = max(row["prompt_tokens"] for row in split_details)
        stats["response_max"] = max(row["response_tokens"] for row in split_details)
        stats["longest_samples"] = sorted(split_details, key=lambda row: row["total_tokens"], reverse=True)[:5]
        stats["source_file"] = str(path)
        stats["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report["splits"][split] = stats
        details.extend(split_details)
        print(split, json.dumps({k: stats[k] for k in ["samples", "p50", "p95", "p99", "max", "over_cutoff"]}), flush=True)
    maximum = max(stats["max"] for stats in report["splits"].values())
    choices = [1024, 2048, 3072, 4096]
    cutoff = next((value for value in choices if value >= maximum), None)
    if cutoff is None:
        raise ValueError("存在超过 4096 的样本，需要先明确长样本策略")
    report["recommended_cutoff_len"] = cutoff
    report["note"] = "cutoff_len 约束完整输入加答案，不等于 max_new_tokens；动态 padding 不会把每条短样本都补到 cutoff_len。当前仅统计，尚未开展训练或显存测试。"
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.report_dir / "details.jsonl").open("w", encoding="utf-8") as stream:
        for row in details:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("建议 cutoff_len：", cutoff, flush=True)
    print("报告目录：", args.report_dir, flush=True)


if __name__ == "__main__":
    main()
