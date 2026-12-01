"""按空闲GPU运行参数实验；训练后自动加载最佳Adapter，统一评分和对照。"""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/data/SchemaTune-Qwen")
REPORT = ROOT / "experiments/cspider/parameter_optimization"
PLAN = REPORT / "summary.json"
PYTHON = sys.executable


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(plan):
    save(PLAN, plan)
    for job in plan["experiments"]:
        save(ROOT / "experiments/cspider" / job["name"] / "training/summary.json", job)


def check_sources(plan):
    for path, expected in plan["source_files_sha256"].items():
        if sha(Path(path)) != expected:
            raise RuntimeError(f"固定数据已发生变化：{path}")


def free_gpus():
    listing = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"], text=True)
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True)
    occupied = set(processes.splitlines())
    available = []
    for line in listing.splitlines():
        index, uuid, name = [item.strip() for item in line.split(",", 2)]
        if index in {"0", "1"} and "V100" in name and uuid not in occupied:
            available.append(int(index))
    return sorted(available, key=lambda index: index != 1)


def start(job, gpu, plan):
    check_sources(plan)
    logdir = Path(job["output_directory"]).parent / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", HF_DATASETS_CACHE=str(DATA / "cache" / job["name"] / "datasets"))
    if job["status"] == "queued_training":
        if sha(Path(job["config"])) != job["config_sha256"]:
            raise RuntimeError("排队期间训练配置发生变化")
        command = [str(Path(PYTHON).parent / "llamafactory-cli"), "train", job["config"]]
        stage = "training"
    else:
        config_path = Path(job["inference_config"])
        config = read(config_path)
        config.update(gpu_index=gpu, adapter_path=job["best_checkpoint"])
        save(config_path, config)
        command = [PYTHON, "-u", str(ROOT / "inference/predict_sql.py"), "--config", str(config_path), "--output-dir", job["evaluation_directory"]]
        stage = "inference"
    logpath = logdir / (stage + ".log")
    stream = logpath.open("w")
    try:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    finally:
        stream.close()
    job.update(status=stage, gpu_index=gpu, pid=process.pid, current_log=str(logpath))
    job.setdefault("process_history", []).append({"stage": stage, "gpu_index": gpu, "pid": process.pid, "log": str(logpath)})
    print(f"GPU{gpu} {job['name']} {stage} PID={process.pid}", flush=True)
    return process


def finish(job, code):
    if code != 0:
        raise RuntimeError(f"进程退出码{code}，请查看{job['current_log']}")
    if job["status"] == "training":
        output = Path(job["output_directory"])
        state = read(output / "trainer_state.json")
        if state["global_step"] != state["max_steps"] or state["global_step"] != 984:
            raise RuntimeError("训练没有完成预定984次更新")
        checkpoint = Path(state["best_model_checkpoint"])
        if not (checkpoint / "adapter_model.safetensors").exists():
            raise RuntimeError("最佳Adapter文件缺失")
        job.update(status="queued_inference", last_observed_step=984, best_checkpoint=str(checkpoint), best_eval_loss=state["best_metric"],
                   epoch_evaluations=[r for r in state["log_history"] if "eval_loss" in r], train_results=read(output / "train_results.json"))
    else:
        metadata = read(Path(job["evaluation_directory"]) / "run_config.json")
        if not metadata.get("completed") or metadata["sample_count"] != 1034:
            raise RuntimeError("推理未完整生成1034题")
        job.update(status="generated", inference_metadata={key: metadata[key] for key in ["generation_seconds", "peak_gpu_memory_gib", "actual_batch_sizes", "batch_size_changes"]})


def run_cpu(arguments, log):
    with log.open("w") as stream:
        result = subprocess.run([PYTHON, *map(str, arguments)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"评分或比较失败，查看{log}")


def score(job, plan):
    output = Path(job["evaluation_directory"])
    logdir = Path(job["output_directory"]).parent / "logs"
    run_cpu([ROOT / "evaluation/evaluate_sql.py", "--split", "dev", "--timeout", "10", "--gold", output / "evaluation_gold.jsonl", "--predictions", output / "predictions.jsonl", "--output-dir", output / "metrics_timeout10"], logdir / "evaluation.log")
    metrics = read(output / "metrics_timeout10/summary.json")
    if metrics["gold_status_counts"] != {"ok": 1034} or metrics["missing_prediction_count"]:
        raise RuntimeError("存在参考SQL执行失败或缺失预测，不能直接得出可信结论")
    dest = ROOT / "experiments/cspider" / job["name"] / "validation"
    save(dest / "summary.json", metrics)
    comparisons = {}
    for label, baseline in plan["baseline_evaluations"].items():
        comparison = output.parent / "comparisons" / label
        run_cpu([ROOT / "evaluation/compare_models.py", "--baseline", baseline, "--candidate", output, "--metrics-dir-name", "metrics_timeout10", "--output-dir", comparison], logdir / ("comparison_" + label + ".log"))
        comparisons[label] = read(comparison / "summary.json")
        save(dest.parent / "comparisons" / label / "summary.json", comparisons[label])
    run_cpu([ROOT / "evaluation/analyze_model_errors.py", "--baseline", Path(plan["baseline_evaluations"]["current_best"]) / "metrics_timeout10/details.jsonl", "--candidate", output / "metrics_timeout10/details.jsonl", "--references", DATA / "datasets/processed/cspider_reference_checked/validation/reference.jsonl", "--schemas", DATA / "datasets/raw/cspider/full_CSpider/CSpider/tables.json", "--output-dir", output.parent / "error_analysis"], logdir / "error_analysis.log")
    save(dest.parent / "error_analysis/summary.json", read(output.parent / "error_analysis/summary.json"))
    job.update(status="completed", metrics={k: metrics[k] for k in ["execution_accuracy", "executable_rate", "spider_em", "spider_em_normalized", "reliable_execution_subset"]}, comparisons=comparisons, test_set_used=False)
    print(job["name"], json.dumps(job["metrics"], ensure_ascii=False), flush=True)


def main():
    lockpath = DATA / "outputs/cspider/parameter_optimization/runner.lock"
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    lock = lockpath.open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = read(PLAN)
    if plan["status"] != "prepared":
        raise RuntimeError("任务已启动，拒绝重复执行；重试前须核查已有进程和输出")
    for job in plan["experiments"]:
        for path in [Path(job["output_directory"]), Path(job["evaluation_directory"])]:
            if path.exists() and any(path.iterdir()):
                raise RuntimeError(f"输出非空，拒绝覆盖：{path}")
    check_sources(plan)
    plan.update(status="gpu_work_running", runner_pid=os.getpid(), runner_script_sha256=sha(Path(__file__)))
    record(plan)
    active = {}; last_report = 0
    while any(j["status"] not in {"generated", "failed"} for j in plan["experiments"]):
        for gpu, (job, process) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            try:
                finish(job, code)
            except Exception:
                job.update(status="failed", error=traceback.format_exc())
                print(job["error"], flush=True)
            del active[gpu]
            record(plan)
        available = [g for g in free_gpus() if g not in active]
        waiting = sorted([j for j in plan["experiments"] if j["status"] in {"queued_training", "queued_inference"}], key=lambda j: j["status"] != "queued_inference")
        for gpu, job in zip(available, waiting):
            active[gpu] = (job, start(job, gpu, plan))
            record(plan)
        if time.monotonic() - last_report >= 60:
            for job, process in active.values():
                if job["status"] == "training":
                    contents = Path(job["current_log"]).read_text(errors="replace")[-16000:]
                    steps = re.findall(r"(\d+)/984", contents)
                    if steps:
                        job["last_observed_step"] = int(steps[-1])
            print("状态", [(j["name"], j["status"], j.get("last_observed_step")) for j in plan["experiments"]], flush=True)
            record(plan); last_report = time.monotonic()
        if active or waiting:
            time.sleep(10)
    plan["status"] = "scoring"; record(plan)
    # 等所有本轮GPU工作结束，再顺序执行SQL评分，减少CPU竞争。
    for job in plan["experiments"]:
        if job["status"] == "generated":
            try:
                check_sources(plan); score(job, plan)
            except Exception:
                job.update(status="failed", error=traceback.format_exc())
                print(job["error"], flush=True)
            record(plan)
    plan["status"] = "completed" if all(j["status"] == "completed" for j in plan["experiments"]) else "failed"
    record(plan)
    lines = ["# 学习率与dropout实验结果", "", "各组保持原始提示、5233条训练、相同训练预算与选模规则。测试集未使用。", "", "| 模型 | 全量EX | 来源一致EX | 可执行率 |", "| --- | ---: | ---: | ---: |", "| 旧最佳 | 66.15% | 69.70% | 92.75% |"]
    for job in plan["experiments"]:
        if job["status"] == "completed":
            m = job["metrics"]
            lines.append(f"| {job['name']} | {m['execution_accuracy']:.2%} | {m['reliable_execution_subset']['execution_accuracy']:.2%} | {m['executable_rate']:.2%} |")
    lines += ["", "全量1034题、来源一致子集703题（覆盖率67.99%），不是官方EX。原始与规范化EM、修复/退步及错误统计见summary.json和各实验目录。单种子小幅提升不等于稳定显著提升；若有失败，先查summary和日志，不把缺失结果当有效分数。"]
    (REPORT / "results.md").write_text("\n".join(lines) + "\n")
    print("本轮流程结束：", plan["status"], flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # 启动器异常保留已有进程信息，不操作其他项目的任务。
        failure = {"status": "runner_failed", "error": traceback.format_exc()}
        save(REPORT / "runner_failure.json", failure)
        raise
