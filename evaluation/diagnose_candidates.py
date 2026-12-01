"""比较两个候选的验证错误，并用固定训练样本诊断拟合与跨库泛化风险。"""
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.run_parameter_experiments import save, run_cpu, free_gpus
from analyze_model_errors import execution_error, executable_difference

DATA = Path("/data/SchemaTune-Qwen")
REPORT = ROOT / "experiments/cspider/candidate_diagnostics"
PLAN = REPORT / "summary.json"
WORDS = ["WHERE", "JOIN", "GROUP BY"]


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(sql):
    return tuple(bool(re.search(r"\b" + word + r"\b", sql, re.I)) for word in WORDS)


def structure_counts(records, key):
    return {word: {"count": sum(features(r[key])[i] for r in records), "fraction": sum(features(r[key])[i] for r in records) / len(records)} for i, word in enumerate(WORDS)}


def score_groups(records):
    result = {}
    for scope, selected in [("full", records), ("reference_consistent", [r for r in records if r["reference_quality"]["execution_eligible"]])]:
        groups = {"all": selected} | {word: [r for r in selected if features(r["gold_sql"])[i]] for i, word in enumerate(WORDS)}
        result[scope] = {label: {"total": len(rs), "correct": sum(r["execution_match"] for r in rs), "executable": sum(r["prediction_execution"]["status"] == "ok" for r in rs)} for label, rs in groups.items()}
    return result


def prepare():
    source = DATA / "datasets/processed/cspider_reference_checked"
    training = rows(source / "training/train_sft.jsonl")
    validation = rows(source / "validation/reference.jsonl")
    assert len(training) == 5233 and len(validation) == 1034
    assert {r["db_id"] for r in training}.isdisjoint({r["db_id"] for r in validation})
    rng = random.Random(42); buckets = defaultdict(list)
    for row in training:
        assert row["id"].startswith("cspider_train_") and row["reference_quality"]["execution_eligible"]
        buckets[(row["db_id"], features(row["output"]))].append(row)
    selected = []; remaining = []
    for key in sorted(buckets):
        group = buckets[key][:];rng.shuffle(group);selected.append(group[0]);remaining.extend(group[1:])
    if len(selected) > 1024:
        raise RuntimeError("结构层数超过诊断样本预算")
    rng.shuffle(remaining);selected.extend(remaining[:1024-len(selected)])
    # 按输入长度分组减少padding；排序不使用SQL答案，两个模型顺序完全相同。
    selected.sort(key=lambda r: (len(r["input"]), r["id"]))
    sample = DATA / "datasets/processed/cspider_training_diagnostics/reference.jsonl"
    if sample.exists():
        raise RuntimeError("诊断数据已存在，拒绝静默换样本")
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected))
    assert len(selected) == 1024 and len({r["id"] for r in selected}) == 1024
    manifest = {"seed":42, "samples":1024, "databases":len({r["db_id"] for r in selected}), "strata":len(buckets), "selection":"每个训练库×WHERE/JOIN/GROUP BY组合至少一题，其余随机补齐；按输入字符长度排序。非总体无偏样本。", "source_file":str(source/"training/train_sft.jsonl"), "source_sha256":sha(source/"training/train_sft.jsonl"), "sample_sha256":sha(sample), "ids":[r["id"] for r in selected], "test_set_used":False}
    save(sample.parent / "manifest.json", manifest)
    save(REPORT / "training_sample/summary.json", manifest)
    schemas = {s["db_id"]:s for s in read(DATA / "datasets/raw/cspider/full_CSpider/CSpider/tables.json")}
    models = [
        ("best_full_ex", "sft_lower_learning_rate", DATA/"outputs/cspider/sft_lower_learning_rate/adapter/checkpoint-328", DATA/"evaluations/cspider/sft_lower_learning_rate/validation_batch16"),
        ("best_subset_ex", "sft_learning_rate_2e_minus5", DATA/"outputs/cspider/sft_learning_rate_2e_minus5/adapter/checkpoint-984", DATA/"evaluations/cspider/sft_learning_rate_2e_minus5/checkpoint_selection/epoch_3"),
    ]
    plan = {"status":"prepared", "purpose":"先分析已完成验证预测，再检查训练样本拟合；不能把训练诊断高分当泛化收益。", "training_sample":manifest, "feature_method":"SQL关键字粗分，类型可重叠，不是独立难度分组。", "test_set_used":False, "training_started":False, "models":[]}
    distributions = {"before_filter":structure_counts(rows(source/"training/reference.jsonl"),"output"), "after_filter":structure_counts(training,"output"), "diagnostic_sample":structure_counts(selected,"output"), "validation":structure_counts(validation,"output")}
    save(REPORT/"data_coverage/summary.json", distributions)
    for gpu,(label,name,checkpoint,valdir) in enumerate(models):
        assert (checkpoint/"adapter_model.safetensors").exists()
        config = read(ROOT/"configs/cspider"/name/"inference.json")
        config.update(adapter_path=str(checkpoint), data_file=str(sample), batch_size=32, gpu_index=gpu, run_kind="training_diagnostics_"+label)
        cfg = ROOT/"configs/cspider/candidate_diagnostics"/label/"inference.json";save(cfg,config)
        details = rows(valdir/"metrics_timeout10/details.jsonl")
        failures = [r for r in details if r["prediction_execution"]["status"] != "ok"]
        analysis = {"scores":score_groups(details), "execution_errors":dict(Counter(execution_error(r["prediction_execution"].get("error",""),schemas[r["db_id"]]) for r in failures)), "executable_wrong":sum(r["prediction_execution"]["status"]=="ok" and not r["execution_match"] for r in details)}
        save(REPORT/"validation"/label/"summary.json",analysis)
        plan["models"].append({"label":label,"gpu_index":gpu,"status":"queued", "checkpoint":str(checkpoint),"config":str(cfg),"validation_directory":str(valdir),"validation_analysis":analysis,"output":str(DATA/"evaluations/cspider/candidate_diagnostics"/label/"training_sample")})
    return plan


def generate(job):
    gpu=job["gpu_index"]
    while gpu not in free_gpus():
        print(f"等待GPU{gpu}空闲",flush=True);time.sleep(15)
    output=Path(job["output"]);output.parent.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM="false",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    log=output.parent/"inference.log"
    with log.open("w") as stream:
        process=subprocess.Popen([sys.executable,"-u",str(ROOT/"inference/predict_sql.py"),"--config",job["config"],"--output-dir",str(output)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        save(REPORT/job["label"]/"progress.json",{"status":"generating","pid":process.pid,"gpu_index":gpu,"log":str(log)})
        code=process.wait()
    metadata=read(output/"run_config.json") if (output/"run_config.json").exists() else {}
    if code or not metadata.get("completed") or metadata.get("sample_count")!=1024:
        raise RuntimeError(f"诊断生成未完成，查看{log}")
    save(REPORT/job["label"]/"progress.json",{"status":"generated","generation_seconds":metadata["generation_seconds"],"actual_batch_sizes":metadata["actual_batch_sizes"],"batch_size_changes":metadata["batch_size_changes"],"peak_gpu_memory_gib":metadata["peak_gpu_memory_gib"]})
    print(job["label"],"训练样本生成完成",flush=True)


def main():
    lockpath=DATA/"evaluations/cspider/candidate_diagnostics/runner.lock";lockpath.parent.mkdir(parents=True,exist_ok=True)
    lock=lockpath.open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if PLAN.exists():raise RuntimeError("任务记录已存在，拒绝重复启动")
    plan=prepare();plan.update(status="generating",pid=os.getpid());save(PLAN,plan)
    a,b=plan["models"]
    compare=DATA/"evaluations/cspider/candidate_diagnostics/validation_error_analysis"
    run_cpu([ROOT/"evaluation/analyze_model_errors.py","--baseline",Path(a["validation_directory"])/"metrics_timeout10/details.jsonl","--candidate",Path(b["validation_directory"])/"metrics_timeout10/details.jsonl","--references",DATA/"datasets/processed/cspider_reference_checked/validation/reference.jsonl","--schemas",DATA/"datasets/raw/cspider/full_CSpider/CSpider/tables.json","--output-dir",compare],compare.parent/"validation_analysis.log")
    save(REPORT/"validation/comparison/summary.json",read(compare/"summary.json"))
    for job in plan["models"]:
        job["status"]="waiting_or_generating"
    save(PLAN,plan)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(generate,j):j for j in plan["models"]}
        for future in concurrent.futures.as_completed(futures):
            future.result();futures[future]["status"]="generated";save(PLAN,plan)
    plan["status"]="scoring";save(PLAN,plan)
    table=[]
    for job in plan["models"]:
        output=Path(job["output"])
        run_cpu([ROOT/"evaluation/evaluate_sql.py","--split","train","--gold",output/"evaluation_gold.jsonl","--predictions",output/"predictions.jsonl","--timeout","10","--output-dir",output/"metrics_timeout10"],output.parent/"evaluation.log")
        m=read(output/"metrics_timeout10/summary.json");detail=rows(output/"metrics_timeout10/details.jsonl")
        job.update(status="completed",training_metrics=m,training_group_scores=score_groups(detail),batch_metadata=read(REPORT/job["label"]/"progress.json"))
        save(REPORT/"training_sample"/job["label"]/"summary.json",job)
        table.append({"model":job["label"],"training_ex":m["execution_accuracy"],"training_executable":m["executable_rate"],"reference_status":m["gold_status_counts"]})
        print(job["label"],json.dumps(table[-1],ensure_ascii=False),flush=True)
        save(PLAN,plan)
    metadata=[read(Path(j["output"])/"run_config.json") for j in plan["models"]]
    same_batches=metadata[0]["actual_batch_sizes"]==metadata[1]["actual_batch_sizes"]
    plan.update(status="completed",results=table,actual_batch_schedules_match=same_batches,needs_reference_review=any(j["training_metrics"]["gold_status_counts"]!={"ok":1024} or j["training_metrics"]["missing_prediction_count"] for j in plan["models"]))
    save(PLAN,plan)
    lines=["# 候选模型诊断结果","","训练样本1024条，覆盖145个训练库与779个库×结构层。分层覆盖样本不是总体无偏抽样；训练高分不能作为泛化证据。验证集预测复用既有batch16结果，训练诊断从batch32开始并按OOM自动减半，两个场景不能作为严格同分布差值比较。","","| 候选 | 训练诊断EX | 训练诊断可执行率 | 参考执行状态 |","| --- | ---: | ---: | --- |"]
    for row in table:lines.append(f"| {row['model']} | {row['training_ex']:.2%} | {row['training_executable']:.2%} | {row['reference_status']} |")
    lines += ["",f"训练推理实际batch安排相同：{same_batches}。如不相同，不把两模型训练分数差视为严格batch匹配实验结论。参考失败或缺失预测需先复核，不能把它们直接当模型错误解释。","","验证错误类型和题型得分见validation/；训练分组得分见training_sample/；覆盖变化见data_coverage/summary.json。关键词分类可重叠，数据分布变化与错误表现相关不等于已证明因果。本轮没有修改训练集、训练模型或使用测试集。"]
    (REPORT/"results.md").write_text("\n".join(lines)+"\n")
    print("候选诊断结束",flush=True)


if __name__=="__main__":
    try:main()
    except Exception:
        save(REPORT/"runner_failure.json",{"status":"failed","error":traceback.format_exc()})
        if PLAN.exists():
            p=read(PLAN);p["status"]="failed";save(PLAN,p)
        raise
