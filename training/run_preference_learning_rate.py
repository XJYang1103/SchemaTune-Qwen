"""在GPU1单独检验追加SFT低学习率，复用同数据、同起点和同70步设置。"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import yaml
os.environ["CUDA_VISIBLE_DEVICES"]=""
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save
DATA=Path("/data/SchemaTune-Qwen")
REPORT=ROOT/"experiments/cspider/preference_learning_rate"
OUTPUT=DATA/"outputs/cspider/preference_learning_rate"
CONFIG=ROOT/"configs/cspider/preference_learning_rate"
EVAL=DATA/"evaluations/cspider/preference_learning_rate/validation"
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def command(args,name,gpu=None):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),TOKENIZERS_PARALLELISM="false",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",HF_DATASETS_CACHE=str(DATA/"cache/preference_learning_rate"))
    log=OUTPUT/"logs"/(name+".log");log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("w") as f:
        p=subprocess.Popen([sys.executable,"-u",*map(str,args)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        save(REPORT/"progress.json",{"phase":name,"status":"running","pid":p.pid,"gpu":gpu,"log":str(log)})
        code=p.wait()
    save(REPORT/"progress.json",{"phase":name,"status":"completed" if code==0 else "failed","returncode":code,"log":str(log)})
    if code:raise RuntimeError(f"{name}失败，详见{log}")
def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=(OUTPUT/"runner.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (REPORT/"summary.json").exists():raise RuntimeError("已有实验，拒绝重复启动")
    source=ROOT/"configs/cspider/mixed_preference_training/chosen_sft/train.yaml"
    cfg=yaml.safe_load(source.read_text());original=dict(cfg)
    cfg.update(learning_rate=1e-6,output_dir=str(OUTPUT/"adapter"))
    changed=[k for k in cfg if cfg[k]!=original.get(k)]
    assert set(changed)=={"learning_rate","output_dir"}
    assert cfg["per_device_train_batch_size"]==1 and cfg["gradient_accumulation_steps"]==16 and cfg["max_steps"]==70
    frozen=read(ROOT/"experiments/cspider/dpo_preparation/frozen_sft/summary.json")
    for name,h in frozen["adapter_sha256"].items():assert sha(Path(frozen["frozen_adapter"])/name)==h
    dataset=Path(cfg["dataset_dir"])
    for name,h in read(dataset/"manifest.json")["files_sha256"].items():assert sha(dataset/name)==h
    CONFIG.mkdir(parents=True,exist_ok=True)
    path=CONFIG/"train.yaml";path.write_text("# 只改变追加SFT学习率；沿用已验证batch，不重复显存试跑。\n"+yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
    state={"status":"training","pid":os.getpid(),"hypothesis":"较低追加SFT学习率可能减少原有能力退化，需要完整验证判断。","control_config":str(source),"control_config_sha256":sha(source),"changed_hyperparameter":{"learning_rate":{"control":5e-6,"candidate":1e-6}},"fixed":{"train_rows":547,"max_steps":70,"micro_batch":1,"gradient_accumulation":16,"seed":42},"estimated_minutes":[14,22],"test_used":False,"dataset_pairs_sha256":sha(dataset/"pairs.jsonl"),"initial_adapter":frozen["frozen_adapter"]}
    save(REPORT/"summary.json",state)
    command([ROOT/"training/run_preference_pilot.py","--train",path],"training",1)
    assert read(OUTPUT/"adapter/trainer_state.json")["global_step"]==70
    state.update(status="validation_generation",profile=read(OUTPUT/"training_profile.json"));save(REPORT/"summary.json",state)
    inference=read(ROOT/"configs/cspider/mixed_preference_training/chosen_sft/inference.json")
    inference.update(gpu_index=1,run_kind="preference_learning_rate_validation",adapter_path=str(OUTPUT/"adapter"))
    save(CONFIG/"inference.json",inference)
    command([ROOT/"inference/predict_sql.py","--config",CONFIG/"inference.json","--output-dir",EVAL],"inference",1)
    state["status"]="evaluation";save(REPORT/"summary.json",state)
    command([ROOT/"evaluation/evaluate_sql.py","--split","dev","--gold",EVAL/"evaluation_gold.jsonl","--predictions",EVAL/"predictions.jsonl","--output-dir",EVAL/"metrics_timeout10","--timeout","10"],"evaluation")
    m=read(EVAL/"metrics_timeout10/summary.json");assert m["total"]==1034 and m["missing_prediction_count"]==0 and m["gold_status_counts"]=={"ok":1034}
    state["metrics"]=m;state["comparisons"]={}
    for label in ["frozen_sft","chosen_sft","dpo"]:
        base=DATA/"evaluations/cspider/mixed_preference_training"/label/"validation"
        # 等现有协调器完成同协议评分，避免抢跑或重复计算。
        deadline=time.monotonic()+1800
        while not (base/"metrics_timeout10/summary.json").exists():
            if time.monotonic()>deadline:raise RuntimeError("等待原实验评分超时")
            time.sleep(5)
        out=DATA/"evaluations/cspider/preference_learning_rate/comparisons"/label
        command([ROOT/"evaluation/compare_models.py","--baseline",base,"--candidate",EVAL,"--metrics-dir-name","metrics_timeout10","--output-dir",out],"compare_"+label)
        state["comparisons"][label]=read(out/"summary.json")
    for name,h in frozen["adapter_sha256"].items():assert sha(Path(frozen["frozen_adapter"])/name)==h
    state.update(status="completed",frozen_adapter_unchanged=True);save(REPORT/"summary.json",state)
    lines=["# 追加SFT学习率消融","","从同一冻结SFT出发，同547条chosen、70步、batch1/累积16，仅学习率5e-6改为1e-6。最终测试未使用。","","| 模型 | 全量EX | 来源一致EX | 可执行率 |","| --- | ---: | ---: | ---: |"]
    rows={label:read(DATA/"evaluations/cspider/mixed_preference_training"/label/"validation/metrics_timeout10/summary.json") for label in ["frozen_sft","chosen_sft","dpo"]};rows["chosen_sft_lr1e-6"]=m
    for label,v in rows.items():lines.append(f"| {label} | {v['execution_accuracy']:.2%} | {v['reliable_execution_subset']['execution_accuracy']:.2%} | {v['executable_rate']:.2%} |")
    lines.extend(["","同协议逐题差异见comparisons。只支持本次固定种子设置；单次分数变化不等于稳定收益。"])
    (REPORT/"results.md").write_text("\n".join(lines)+"\n")
    cache=DATA/"cache/preference_learning_rate"
    if cache.exists():shutil.rmtree(cache)
    save(REPORT/"cleanup.json",{"removed":str(cache),"preserved":"正式Adapter、配置、日志、预测、评分与比较"})
if __name__=="__main__":
    try:main()
    except Exception:
        error=traceback.format_exc();save(REPORT/"failure.json",{"error":error})
        if (REPORT/"summary.json").exists():
            s=read(REPORT/"summary.json")
            if s.get("pid")==os.getpid():s.update(status="failed",error=error);save(REPORT/"summary.json",s)
        raise
