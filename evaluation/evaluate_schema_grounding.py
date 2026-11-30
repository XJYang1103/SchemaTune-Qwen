"""双卡完成Schema实验的同提示对照，所有生成结束后顺序评分。"""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/data/SchemaTune-Qwen")
REPORT = ROOT / "experiments/cspider/schema_grounding/validation"
NAMES = ["sft_schema_rules", "sft_qualified_schema"]
MODELS = ["candidate", "previous_model", "base_model"]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text())


def run(arguments, log, gpu=None):
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["TOKENIZERS_PARALLELISM"] = "false"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        result = subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"任务失败：{arguments[0]}，查看日志 {log}")


def location(name, model):
    return DATA / "evaluations/cspider" / name / "validation" / model


def generate(name, gpu):
    for model in MODELS:
        config = ROOT / "configs/cspider" / name / ("inference.json" if model == "candidate" else model + "/inference.json")
        output = location(name, model)
        save(REPORT / name / "summary.json", {"status": "generating", "current_model": model, "output": str(output)})
        print(f"GPU{gpu} {name}/{model} 开始完整生成", flush=True)
        run([ROOT / "inference/predict_sql.py", "--config", config, "--output-dir", output], output.parent / (model + "_inference.log"), gpu)
        metadata = read(output / "run_config.json")
        if not metadata.get("completed") or metadata["sample_count"] != 1034:
            raise RuntimeError(f"推理未完整完成：{output}")
        print(f"{name}/{model} 完成1034题生成", flush=True)
    save(REPORT / name / "summary.json", {"status": "generated"})


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    # 启动前确认检查点及所有输出目录；不覆盖旧结果。
    for name in NAMES:
        state = read(DATA / "outputs/cspider" / name / "adapter/trainer_state.json")
        if state["global_step"] != state["max_steps"]:
            raise RuntimeError(f"训练未完成：{name}")
        for model in MODELS:
            out = location(name, model)
            if out.exists() and any(out.iterdir()):
                raise RuntimeError(f"输出已存在，拒绝重复：{out}")
    save(REPORT / "summary.json", {"status": "generating", "experiments": NAMES, "models": MODELS, "test_set_used": False})
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(generate, name, gpu) for gpu, name in enumerate(NAMES)]
        for future in futures:
            future.result()
    save(REPORT / "summary.json", {"status": "scoring", "test_set_used": False})
    results = []
    for name in NAMES:
        for model in MODELS:
            output = location(name, model)
            print(f"{name}/{model} 开始顺序评分", flush=True)
            run([ROOT / "evaluation/evaluate_sql.py", "--split", "dev", "--timeout", "10", "--gold", output / "evaluation_gold.jsonl", "--predictions", output / "predictions.jsonl", "--output-dir", output / "metrics_timeout10"], output.parent / (model + "_evaluation.log"))
            scores = read(output / "metrics_timeout10/summary.json")
            if scores["gold_status_counts"] != {"ok": 1034} or scores["missing_prediction_count"]:
                raise RuntimeError(f"评分存在参考失败或缺失预测，需核查：{output}")
            save(REPORT / name / model / "summary.json", scores)
            results.append({"experiment": name, "model": model, "execution_accuracy": scores["execution_accuracy"], "executable_rate": scores["executable_rate"], "spider_em": scores["spider_em"], "spider_em_normalized": scores["spider_em_normalized"], "reliable_execution_subset": scores["reliable_execution_subset"], "data_directory": str(output)})
        for control in ["previous_model", "base_model"]:
            comparison = DATA / "evaluations/cspider" / name / "comparisons" / (control + "_same_prompt")
            run([ROOT / "evaluation/compare_models.py", "--baseline", location(name, control), "--candidate", location(name, "candidate"), "--metrics-dir-name", "metrics_timeout10", "--output-dir", comparison], comparison.parent / (control + "_same_prompt.log"))
            save(REPORT / name / "comparisons" / control / "summary.json", read(comparison / "summary.json"))
        save(REPORT / name / "summary.json", {"status": "completed", "results": [r for r in results if r["experiment"] == name]})
    summary = {"status": "completed", "test_set_used": False, "total_per_run": 1034, "subset_size": 703, "results": results, "note": "每组在完全相同提示下对比三个模型；跨组Schema不同，不能声称输入相同。"}
    save(REPORT / "summary.json", summary)
    lines = ["# Schema实验：同提示验证结果", "", summary["note"], "", "| 实验 | 模型 | 全量EX | 来源一致EX | 可执行率 | 原始EM | 规范化EM |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in results:
        lines.append(f"| {r['experiment']} | {r['model']} | {r['execution_accuracy']:.2%} | {r['reliable_execution_subset']['execution_accuracy']:.2%} | {r['executable_rate']:.2%} | {r['spider_em']:.2%} | {r['spider_em_normalized']:.2%} |")
    lines += ["", "每次评价1034题；来源一致子集703题、覆盖率67.99%。统一贪心生成、FP16、batch16及SQL超时10秒，失败保留在分母。测试集未使用。", "", "逐题数据路径见summary.json；同提示修复和退步见各实验comparisons目录。单种子结果不等于稳定显著提升。"]
    (REPORT / "README.md").write_text("\n".join(lines) + "\n")
    print("全部六组生成、评分及同提示比较已完成。", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        save(REPORT / "summary.json", {"status": "failed", "error": traceback.format_exc(), "test_set_used": False})
        raise
