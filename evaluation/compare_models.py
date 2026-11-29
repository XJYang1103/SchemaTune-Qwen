"""在相同参考数据和评价协议下，比较两个模型的成绩及逐题修复和退步。"""

import argparse
from collections import Counter
import json
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="含metrics和run_config.json的原模型结果目录")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metrics-dir-name", default="metrics", help="本次对比使用的评分子目录")
    args = parser.parse_args()
    reports = [json.loads((path / args.metrics_dir_name / "summary.json").read_text()) for path in [args.baseline, args.candidate]]
    configs = [json.loads((path / "run_config.json").read_text()) for path in [args.baseline, args.candidate]]
    for key in ["gold_sha256", "schema_sha256", "metric_version", "timeout_seconds", "max_rows", "max_result_bytes", "ex_rules", "database_sha256"]:
        if reports[0][key] != reports[1][key]:
            raise ValueError(f"参考数据或评分条件不同：{key}")
    for key in ["model_path", "data_file", "dtype", "attn_implementation", "max_new_tokens", "do_sample", "seed", "use_model_defaults"]:
        if configs[0]["config"][key] != configs[1]["config"][key]:
            raise ValueError(f"生成设置不同：{key}")
    # 同型号卡允许并行运行，物理编号属于运行位置；型号和数值精度仍须一致。
    if not configs[0].get("gpu_name") or configs[0]["gpu_name"] != configs[1].get("gpu_name"):
        raise ValueError("GPU型号缺失或不一致")
    if configs[0]["chat_roles"] != configs[1]["chat_roles"] or configs[0]["input_sha256"] != configs[1]["input_sha256"]:
        raise ValueError("提示词角色或实际输入文件不同")
    if configs[0].get("requested_batch_size", 1) != configs[1].get("requested_batch_size", 1) or configs[0].get("actual_batch_sizes") != configs[1].get("actual_batch_sizes"):
        raise ValueError("实际推理batch安排不同，需要统一batch后比较")
    original = read_jsonl(args.baseline / args.metrics_dir_name / "details.jsonl")
    candidate = {row["id"]: row for row in read_jsonl(args.candidate / args.metrics_dir_name / "details.jsonl")}
    if {row["id"] for row in original} != set(candidate):
        raise ValueError("两次评价的样本ID不一致")
    details = []
    for before in original:
        after = candidate[before["id"]]
        if before["gold_sql"] != after["gold_sql"] or before.get("reference_quality") != after.get("reference_quality"):
            raise ValueError(f"单题参考或子集筛选发生变化：{before['id']}")
        pair = (before["execution_match"], after["execution_match"])
        category = {(0, 1): "fixed", (1, 0): "regressed", (1, 1): "both_correct", (0, 0): "both_wrong"}[pair]
        details.append({"id": before["id"], "db_id": before["db_id"], "category": category,
                        "execution_eligible": before.get("reference_quality", {}).get("execution_eligible", False),
                        "gold_sql": before["gold_sql"], "baseline_sql": before.get("prediction_sql", before.get("prediction_raw", "")), "candidate_sql": after.get("prediction_sql", after.get("prediction_raw", ""))})
    summary = {"baseline": str(args.baseline), "candidate": str(args.candidate), "conditions_match": True, "metrics_directory_name": args.metrics_dir_name,
               "runtime_gpu_placement": {"baseline": configs[0]["config"]["gpu_index"], "candidate": configs[1]["config"]["gpu_index"], "gpu_name": configs[0]["gpu_name"]},
               "metrics": {}, "full_set_changes": dict(Counter(row["category"] for row in details)),
               "reliable_subset_changes": dict(Counter(row["category"] for row in details if row["execution_eligible"]))}
    for name in ["executable_rate", "execution_accuracy", "spider_em", "spider_em_normalized"]:
        before, after = reports[0][name], reports[1][name]
        summary["metrics"][name] = {"baseline": before, "candidate": after, "change_percentage_points": (after - before) * 100}
    before, after = [row["reliable_execution_subset"] for row in reports]
    if before["total"] != after["total"]:
        raise ValueError("来源一致子集分母不同")
    summary["metrics"]["reliable_subset_execution_accuracy"] = {"baseline": before["execution_accuracy"], "candidate": after["execution_accuracy"],
        "total": before["total"], "coverage": before["coverage"], "baseline_correct": before["execution_match_count"], "candidate_correct": after["execution_match_count"],
        "change_percentage_points": (after["execution_accuracy"] - before["execution_accuracy"]) * 100}
    summary["parser_status"] = {"baseline": reports[0]["em_normalized_status_counts"], "candidate": reports[1]["em_normalized_status_counts"]}
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("对比输出目录非空，拒绝覆盖")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "details.jsonl").open("w", encoding="utf-8") as stream:
        for row in details:
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
