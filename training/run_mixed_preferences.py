"""复用已验证batch直接双卡训练混合偏好SFT/DPO，实际OOM后才回退。"""
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import yaml
os.environ["CUDA_VISIBLE_DEVICES"]=""
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save
DATA=Path("/data/SchemaTune-Qwen");REPORT=ROOT/"experiments/cspider/mixed_preference_training";OUTPUT=DATA/"outputs/cspider/mixed_preference_training";DATASET=DATA/"datasets/processed/cspider_preferences/mixed_semantic_v1"
LABELS=["chosen_sft","dpo"]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def command(args,log,gpu,phase):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),TOKENIZERS_PARALLELISM="false",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",HF_DATASETS_CACHE=str(DATA/"cache/mixed_preference_training"/phase))
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("w") as f:
        p=subprocess.Popen([sys.executable,"-u",*map(str,args)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        save(REPORT/"progress"/(phase+".json"),{"status":"running","pid":p.pid,"gpu":gpu,"log":str(log)})
        code=p.wait()
    save(REPORT/"progress"/(phase+".json"),{"status":"completed" if code==0 else "failed","returncode":code,"gpu":gpu,"log":str(log)})
    return code

def train(label,gpu,micro):
    cfg=yaml.safe_load((ROOT/f"configs/cspider/preference_pilot/{label}/train.yaml").read_text())
    cfg.update(dataset_dir=str(DATASET),per_device_train_batch_size=micro,gradient_accumulation_steps=16//micro,max_steps=70,group_by_length=False,output_dir=str(OUTPUT/label/"adapter"),logging_steps=5)
    path=ROOT/f"configs/cspider/mixed_preference_training/{label}/train.yaml";path.parent.mkdir(parents=True,exist_ok=True);path.write_text("# 直接复用已验证batch，不进行例行显存测试；FP16初始scale8192由运行入口设置。\n"+yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
    code=command([ROOT/"training/run_preference_pilot.py","--train",path],OUTPUT/label/"logs"/f"training_batch{micro}.log",gpu,"training_"+label)
    text=(OUTPUT/label/"logs"/f"training_batch{micro}.log").read_text(errors="replace")
    oom=code!=0 and "out of memory" in text.lower()
    if code and not oom:raise RuntimeError(f"非OOM异常：{label}")
    return {"label":label,"micro_batch":micro,"returncode":code,"oom":oom}

def generate(label,gpu):
    out=DATA/"evaluations/cspider/mixed_preference_training"/label/"validation"
    cfg=read(ROOT/"configs/cspider/dpo_preparation/frozen_sft/inference.json")
    cfg.update(gpu_index=gpu,run_kind="mixed_preference_validation",adapter_path=str(OUTPUT/label/"adapter") if label!="frozen_sft" else str(DATA/"frozen/cspider/sft_reference/adapter"))
    path=ROOT/f"configs/cspider/mixed_preference_training/{label}/inference.json";save(path,cfg)
    if command([ROOT/"inference/predict_sql.py","--config",path,"--output-dir",out],OUTPUT/label/"logs/inference.log",gpu,"inference_"+label):raise RuntimeError(f"推理失败：{label}")
    return out

def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);lock=(OUTPUT/"runner.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    resuming="--resume-dual-gpu" in sys.argv
    previous=read(REPORT/"summary.json") if (REPORT/"summary.json").exists() else None
    if previous and not (resuming and previous["status"]=="failed"):raise RuntimeError("已有任务，拒绝重复启动")
    source=read(ROOT/"experiments/cspider/dpo_preparation/frozen_sft/summary.json")
    for name,h in source["adapter_sha256"].items():assert sha(Path(source["frozen_adapter"])/name)==h
    manifest=read(DATASET/"manifest.json")
    for name,h in manifest["files_sha256"].items():assert sha(DATASET/name)==h
    if resuming:
        state=previous
        state.pop("error",None)
        state.update(status="training",pid=os.getpid(),execution_mode="policy_gpu0_reference_gpu1")
        save(REPORT/"summary.json",state)
        assert read(OUTPUT/"chosen_sft/adapter/trainer_state.json")["global_step"]==70
        assert (OUTPUT/"chosen_sft/adapter/adapter_model.safetensors").exists()
        cfg_path=ROOT/"configs/cspider/mixed_preference_training/dpo/train.yaml"
        cfg=yaml.safe_load(cfg_path.read_text())
        assert cfg["per_device_train_batch_size"]==1 and cfg["gradient_accumulation_steps"]==16
        assert not (OUTPUT/"dpo/adapter/adapter_model.safetensors").exists()
        print("保留已完成SFT，双卡分别放策略与冻结参考，直接运行DPO70步，batch1累积16。",flush=True)
        code=command([ROOT/"training/run_dual_gpu_dpo.py",cfg_path],OUTPUT/"dpo/logs/training_dual_gpu.log","0,1","training_dpo_dual_gpu")
        state["attempts"].append({"label":"dpo","execution_mode":"policy_gpu0_reference_gpu1","micro_batch":1,"returncode":code})
        save(REPORT/"summary.json",state)
        if code:raise RuntimeError("双卡DPO运行异常，详见training_dual_gpu.log")
    else:
        state={"status":"training","pid":os.getpid(),"steps":70,"train_pairs":547,"dataset":str(DATASET),"dataset_pairs_sha256":sha(DATASET/"pairs.jsonl"),"initial_adapter":source["frozen_adapter"],"selection":"固定70步终点，不按Loss额外选检查点","test_used":False,"estimated_minutes":[30,65],"attempts":[]};save(REPORT/"summary.json",state)
        for micro in [2,1]:
            print(f"直接启动两组正式70步：batch{micro}，累积{16//micro}，不做显存预检。",flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fs=[pool.submit(train,label,gpu,micro) for gpu,label in enumerate(LABELS)];attempt=[f.result() for f in fs]
            state["attempts"].append(attempt);save(REPORT/"summary.json",state)
            if not any(r["oom"] for r in attempt):break
            if micro==1:raise RuntimeError("真实训练batch1仍OOM，需要针对日志采取内存优化，不重复压测")
            for label in LABELS:
                path=OUTPUT/label/"adapter"
                if path.exists():shutil.rmtree(path)
            print("真实训练发生OOM，两组统一回退batch1并从冻结起点重新开始。",flush=True)
    state["profiles"]={label:read(OUTPUT/label/"training_profile.json") for label in LABELS}
    for label in LABELS:assert read(OUTPUT/label/"adapter/trainer_state.json")["global_step"]==70
    state["status"]="validation_generation";save(REPORT/"summary.json",state)
    print("训练完成，开始完整验证推理，预计10–20分钟含评分。",flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fs=[pool.submit(generate,label,gpu) for gpu,label in enumerate(LABELS)]
        for f in fs:f.result()
    generate("frozen_sft",0)
    state["metrics"]={}
    for label in ["frozen_sft",*LABELS]:
        out=DATA/"evaluations/cspider/mixed_preference_training"/label/"validation"
        if command([ROOT/"evaluation/evaluate_sql.py","--split","dev","--gold",out/"evaluation_gold.jsonl","--predictions",out/"predictions.jsonl","--output-dir",out/"metrics_timeout10","--timeout","10"],OUTPUT/label/"logs/evaluation.log",None,"evaluation_"+label):raise RuntimeError("评分失败")
        m=read(out/"metrics_timeout10/summary.json");assert m["total"]==1034 and m["gold_status_counts"]=={"ok":1034} and m["missing_prediction_count"]==0
        state["metrics"][label]=m
    state["comparisons"]={}
    for before,after in [("frozen_sft","chosen_sft"),("frozen_sft","dpo"),("chosen_sft","dpo")]:
        label=before+"_vs_"+after;base=DATA/"evaluations/cspider/mixed_preference_training"
        if command([ROOT/"evaluation/compare_models.py","--baseline",base/before/"validation","--candidate",base/after/"validation","--metrics-dir-name","metrics_timeout10","--output-dir",base/"comparisons"/label],OUTPUT/"logs"/(label+".log"),None,label):raise RuntimeError("严格比较失败")
        state["comparisons"][label]=read(base/"comparisons"/label/"summary.json")
    for name,h in source["adapter_sha256"].items():assert sha(Path(source["frozen_adapter"])/name)==h
    state["status"]="completed";save(REPORT/"summary.json",state)
    lines=["# 混合偏好训练结果","","同一冻结SFT起点，547对、固定70步，追加SFT与DPO对照；699对中595对为构造数据。最终测试未使用。","","| 模型 | 全量EX | 来源一致EX | 可执行率 |","| --- | ---: | ---: | ---: |"]
    for label,m in state["metrics"].items():lines.append(f"| {label} | {m['execution_accuracy']:.2%} | {m['reliable_execution_subset']['execution_accuracy']:.2%} | {m['executable_rate']:.2%} |")
    lines += ["","DPO多处理负例与参考前向，不能声称等计算成本。数据为银标；结果只支持本轮设置。运行条件、真实OOM回退、显存及更新记录在summary.json。"]
    (REPORT/"results.md").write_text("\n".join(lines)+"\n")
    cache=DATA/"cache/mixed_preference_training"
    if cache.exists():shutil.rmtree(cache)
    save(REPORT/"cleanup.json",{"status":"completed","removed_regenerable_cache":str(cache),"preserved":"正式Adapter、配置、日志、预测和评分"})
if __name__=="__main__":
    try:main()
    except Exception:
        error=traceback.format_exc();save(REPORT/"failure.json",{"error":error})
        if (REPORT/"summary.json").exists():
            s=read(REPORT/"summary.json")
            if s.get("pid")==os.getpid():s.update(status="failed",error=error);save(REPORT/"summary.json",s)
        raise
