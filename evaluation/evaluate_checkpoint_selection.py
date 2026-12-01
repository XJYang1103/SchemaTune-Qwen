"""比较三组已保留的第1/3轮Adapter，不训练、不使用测试集。"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.run_parameter_experiments import free_gpus, save, run_cpu

REPORT = ROOT / "experiments/cspider/checkpoint_selection"
PLAN = REPORT / "summary.json"
DATA = Path("/data/SchemaTune-Qwen")


def read(path):
    return json.loads(path.read_text())


def main():
    lockpath = DATA / "evaluations/cspider/checkpoint_selection/runner.lock"
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    lock = lockpath.open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = read(PLAN)
    if plan["status"] != "prepared":
        raise RuntimeError("任务已经启动，拒绝重复运行")
    for job in plan["jobs"]:
        output = Path(job["output"])
        if output.exists() and any(output.iterdir()):
            raise RuntimeError(f"输出已存在，拒绝覆盖：{output}")
    plan.update(status="generating", pid=os.getpid())
    save(PLAN, plan)
    active = {}; last_report = 0
    while any(j["status"] not in {"generated", "failed"} for j in plan["jobs"]):
        for gpu, (job, process) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            meta_path = Path(job["output"]) / "run_config.json"
            if code == 0 and meta_path.exists() and read(meta_path).get("completed") and read(meta_path)["sample_count"] == 1034:
                job["status"] = "generated"
            else:
                job.update(status="failed", error=f"推理未完整完成，退出码{code}，查看{job['log']}")
            del active[gpu]
            save(PLAN, plan)
        available = [g for g in free_gpus() if g not in active]
        queued = [j for j in plan["jobs"] if j["status"] == "queued"]
        for gpu, job in zip(available, queued):
            cfgpath = Path(job["config"]);cfg = read(cfgpath);cfg["gpu_index"] = gpu;save(cfgpath, cfg)
            job.update(gpu_index=gpu, config_sha256=hashlib.sha256(cfgpath.read_bytes()).hexdigest())
            output = Path(job["output"]);output.parent.mkdir(parents=True, exist_ok=True)
            log = output.parent / "epoch_3_inference.log"
            env = os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false")
            with log.open("w") as stream:
                process = subprocess.Popen([sys.executable, "-u", str(ROOT / "inference/predict_sql.py"), "--config", str(cfgpath), "--output-dir", str(output)], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            job.update(status="generating", pid=process.pid, log=str(log))
            active[gpu] = (job, process)
            print(f"GPU{gpu}: {job['name']} checkpoint-984 开始完整1034题生成", flush=True)
            save(PLAN, plan)
        if time.monotonic() - last_report >= 60:
            print([(j["name"], j["status"]) for j in plan["jobs"]], flush=True);last_report=time.monotonic()
        if active or queued:
            time.sleep(10)
    plan["status"] = "scoring";save(PLAN, plan)
    table = []
    for job in plan["jobs"]:
        if job["status"] == "failed":
            continue
        try:
            output = Path(job["output"])
            print(job["name"], "开始顺序评分", flush=True)
            run_cpu([ROOT / "evaluation/evaluate_sql.py", "--split", "dev", "--timeout", "10", "--gold", output / "evaluation_gold.jsonl", "--predictions", output / "predictions.jsonl", "--output-dir", output / "metrics_timeout10"], output.parent / "epoch_3_evaluation.log")
            metrics = read(output / "metrics_timeout10/summary.json")
            if metrics["gold_status_counts"] != {"ok": 1034} or metrics["missing_prediction_count"]:
                raise RuntimeError("存在参考SQL失败或缺失预测，需先核查评分")
            comparison = output.parent / "epoch_1_vs_epoch_3"
            run_cpu([ROOT / "evaluation/compare_models.py", "--baseline", job["baseline"], "--candidate", output, "--metrics-dir-name", "metrics_timeout10", "--output-dir", comparison], output.parent / "comparison.log")
            before = read(Path(job["baseline"]) / "metrics_timeout10/summary.json")
            job.update(status="completed", metrics=metrics, comparison=read(comparison / "summary.json"), observed_epoch3_subset_gain=metrics["reliable_execution_subset"]["execution_match_count"]-before["reliable_execution_subset"]["execution_match_count"])
            save(REPORT / job["name"] / "epoch_3/summary.json", metrics)
            save(REPORT / job["name"] / "comparison/summary.json", job["comparison"])
            for epoch, report in [(1, before), (3, metrics)]:
                table.append({"name":job["name"], "epoch":epoch, "execution_accuracy":report["execution_accuracy"], "subset_ex":report["reliable_execution_subset"]["execution_accuracy"], "subset_correct":report["reliable_execution_subset"]["execution_match_count"], "executable_rate":report["executable_rate"]})
        except Exception:
            job.update(status="failed", error=traceback.format_exc());print(job["error"], flush=True)
        save(PLAN, plan)
    plan.update(status="completed" if all(j["status"]=="completed" for j in plan["jobs"]) else "failed", results=table)
    save(PLAN, plan)
    lines=["# 检查点选模核查结果", "", "相同原始输入、每配置两个保留检查点；第1轮复用既有结果，第3轮新评测。未使用测试集。", "", "| 配置 | 轮次 | 全量EX | 来源一致EX | 可执行率 |", "| --- | ---: | ---: | ---: | ---: |"]
    for row in table:
        lines.append(f"| {row['name']} | {row['epoch']} | {row['execution_accuracy']:.2%} | {row['subset_ex']:.2%}（{row['subset_correct']}/703） | {row['executable_rate']:.2%} |")
    lines += ["", "完整1034题、子集703题（覆盖率67.99%），项目EX不等同官方EX；统一batch16、贪心、FP16、512新token和10秒SQL超时。修复/退步及条件核对见summary.json和各组comparison。", "", "只核查保留的第1/3轮，不能推断第2轮或第一轮内部效果。单种子差异保守解释；不因验证集候选增多就宣称稳定提升。"]
    (REPORT / "results.md").write_text("\n".join(lines)+"\n")
    print("检查点核查结束：",plan["status"],flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        save(REPORT / "runner_failure.json", {"status":"failed", "error":traceback.format_exc()})
        raise
