"""双卡运行8步偏好训练小实验，记录显存并进行小样本生成验收。"""
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save
DATA=Path("/data/SchemaTune-Qwen");REPORT=ROOT/"experiments/cspider/preference_pilot";OUTPUT=DATA/"outputs/cspider/preference_pilot"
LABELS=["chosen_sft","dpo"]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def child(config):
    import torch
    from transformers import TrainerCallback
    from accelerate import Accelerator
    from accelerate.utils import GradScalerKwargs
    original_init=Accelerator.__init__;accelerators=[]
    def init_with_scale(self,*args,**kwargs):
        kwargs["kwargs_handlers"]=[*kwargs.get("kwargs_handlers",[]),GradScalerKwargs(init_scale=8192.0)]
        original_init(self,*args,**kwargs);accelerators.append(self)
    Accelerator.__init__=init_with_scale
    from llamafactory.train.tuner import run_exp
    cfg=yaml.safe_load(config.read_text());metrics=[];updates=[];started=time.perf_counter()
    class MemoryCallback(TrainerCallback):
        def on_step_end(self,args,state,control,**kwargs):
            accelerator=accelerators[-1]
            updates.append({"step":state.global_step,"optimizer_step_skipped":bool(accelerator.optimizer_step_was_skipped),"loss_scale":accelerator.scaler.get_scale()})
        def on_log(self,args,state,control,logs=None,**kwargs):
            if logs:
                item={"step":state.global_step,**logs};metrics.append(item)
                if any(k in logs and not math.isfinite(float(logs[k])) for k in ["loss","grad_norm"]):raise RuntimeError("Loss或梯度范数出现非有限值")
    run_exp(args=cfg,callbacks=[MemoryCallback()])
    if any(u["optimizer_step_skipped"] for u in updates):raise RuntimeError("FP16跳过了优化器更新，需要复核")
    save(Path(cfg["output_dir"]).parent/"training_profile.json",{"elapsed_seconds":round(time.perf_counter()-started,2),"peak_allocated_gib":round(torch.cuda.max_memory_allocated()/1024**3,3),"peak_reserved_gib":round(torch.cuda.max_memory_reserved()/1024**3,3),"logs":metrics,"fp16_initial_scale":8192,"optimizer_updates":updates,"micro_batch":cfg["per_device_train_batch_size"],"gradient_accumulation":cfg["gradient_accumulation_steps"],"max_steps":cfg.get("max_steps",-1)})

def command(args,log,gpu,phase):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM="false",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",HF_DATASETS_CACHE=str(DATA/"cache/preference_pilot"/phase))
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("w") as stream:
        proc=subprocess.Popen([sys.executable,"-u",*map(str,args)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        save(REPORT/"progress"/(phase+".json"),{"status":"running","pid":proc.pid,"gpu":gpu,"log":str(log)})
        code=proc.wait()
    save(REPORT/"progress"/(phase+".json"),{"status":"completed" if code==0 else "failed","returncode":code,"gpu":gpu,"log":str(log)})
    return code

def train(label,gpu,micro):
    cfg=yaml.safe_load((ROOT/f"configs/cspider/dpo_preparation/{label}/train.yaml").read_text())
    cfg.update(per_device_train_batch_size=micro,gradient_accumulation_steps=16//micro)
    path=ROOT/f"configs/cspider/preference_pilot/{label}/train.yaml";path.parent.mkdir(parents=True,exist_ok=True);path.write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
    log=OUTPUT/label/"logs"/f"training_batch{micro}.log"
    code=command([Path(__file__),"--train",path],log,gpu,"training_"+label)
    oom=bool(code and "out of memory" in log.read_text(errors="replace").lower())
    if code and not oom:raise RuntimeError(f"训练异常，详见{log}")
    return {"label":label,"micro_batch":micro,"returncode":code,"oom":oom,"log":str(log)}

def generate(label,gpu):
    cfg=read(ROOT/"configs/cspider/dpo_preparation/frozen_sft/inference.json")
    cfg.update(data_file=str(OUTPUT/"generation_reference.jsonl"),gpu_index=gpu,run_kind="preference_pilot_output_check",adapter_path=str(DATA/"frozen/cspider/sft_reference/adapter") if label=="frozen_sft" else str(OUTPUT/label/"adapter"))
    path=ROOT/f"configs/cspider/preference_pilot/{label}/inference.json";save(path,cfg)
    out=DATA/"evaluations/cspider/preference_pilot"/label
    code=command([ROOT/"inference/predict_sql.py","--config",path,"--output-dir",out],OUTPUT/label/"logs/inference.log",gpu,"inference_"+label)
    if code:raise RuntimeError(f"输出检查推理失败：{label}")
    return out

def main():
    import fcntl
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=(OUTPUT/"runner.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=read(REPORT/"summary.json") if (REPORT/"summary.json").exists() else None
    if previous and (previous["status"]=="completed" or Path(f"/proc/{previous['pid']}").exists()):raise RuntimeError("已有完成或运行中的实验，拒绝重复启动")
    frozen=read(ROOT/"experiments/cspider/dpo_preparation/frozen_sft/summary.json")
    for name,h in frozen["adapter_sha256"].items():assert sha(Path(frozen["frozen_adapter"])/name)==h
    state=previous or {"status":"training","max_steps":8,"test_used":False,"formal_large_scale_training":False,"attempts":[]}
    state.update(status="training",pid=os.getpid());save(REPORT/"summary.json",state)
    first_micro=2  # 已有实际DPO batch4 OOM记录；本次仅修复FP16缩放，不重复显存失败尝试。
    for micro in [m for m in [4,2,1] if m<=first_micro]:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fs=[pool.submit(train,label,gpu,micro) for gpu,label in enumerate(LABELS)];attempt=[f.result() for f in fs]
        state["attempts"].append(attempt);save(REPORT/"summary.json",state)
        if not any(x["oom"] for x in attempt):break
        for label in LABELS:
            adapter=OUTPUT/label/"adapter"
            if adapter.exists():shutil.rmtree(adapter)
        if micro==1:raise RuntimeError("batch1仍OOM")
        print("OOM后两组统一较小batch并从冻结起点重新运行8步。",flush=True)
    state["profiles"]={}
    for label in LABELS:
        assert read(OUTPUT/label/"adapter/trainer_state.json")["global_step"]==8
        assert (OUTPUT/label/"adapter/adapter_model.safetensors").exists()
        state["profiles"][label]=read(OUTPUT/label/"training_profile.json")
    state["status"]="output_check";save(REPORT/"summary.json",state)
    dataset=DATA/"datasets/processed/cspider_preferences/pilot"
    pairs=[json.loads(x) for x in (dataset/"pairs.jsonl").read_text().splitlines()];ids={r["prompt_id"] for r in pairs if r["split"]=="validation"}
    rs=[json.loads(x) for x in (dataset/"reference.jsonl").read_text().splitlines()];rs=[r for r in rs if r["id"] in ids]
    (OUTPUT/"generation_reference.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rs))
    print(f"训练完成；三模型各{len(rs)}题推理验收，预计2–5分钟。",flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fs=[pool.submit(generate,label,gpu) for gpu,label in enumerate(LABELS)]
        for f in fs:f.result()
    generate("frozen_sft",0)
    state["output_metrics"]={}
    for label in ["frozen_sft",*LABELS]:
        out=DATA/"evaluations/cspider/preference_pilot"/label
        code=command([ROOT/"evaluation/evaluate_sql.py","--split","train","--gold",out/"evaluation_gold.jsonl","--predictions",out/"predictions.jsonl","--output-dir",out/"metrics_timeout10","--timeout","10"],OUTPUT/label/"logs/evaluation.log",0,"evaluation_"+label)
        if code:raise RuntimeError("SQL检查失败")
        m=read(out/"metrics_timeout10/summary.json");assert m["total"]==len(rs) and m["missing_prediction_count"]==0 and m["gold_status_counts"]=={"ok":len(rs)}
        state["output_metrics"][label]={k:m[k] for k in ["total","execution_match_count","executable_count","execution_accuracy","executable_rate"]}
    for name,h in frozen["adapter_sha256"].items():assert sha(Path(frozen["frozen_adapter"])/name)==h
    state.update(status="completed",frozen_adapter_unchanged=True,scope="8步流程及显存实验；7题偏好内部留出输出检查，非完整验证泛化结论。")
    cache=DATA/"cache/preference_pilot"
    if cache.exists():shutil.rmtree(cache)
    save(REPORT/"cleanup.json",{"status":"completed","removed_regenerable_cache":str(cache),"preserved":"最终8步Adapter、配置、训练日志、预测、评分及来源"})
    save(REPORT/"summary.json",state)
    lines=["# 偏好训练8步小实验","","两组8步完成；这是流程、显存与内部留出输出检查，不代表完整验证集收益。","","| 组别 | 每卡batch | 累积 | 总运行秒 | 峰值已分配GiB |","| --- | ---: | ---: | ---: | ---: |"]
    for label,p in state["profiles"].items():lines.append(f"| {label} | {p['micro_batch']} | {p['gradient_accumulation']} | {p['elapsed_seconds']} | {p['peak_allocated_gib']} |")
    lines += ["","三模型对同样7道偏好内部留出题做贪心推理，不使用最终测试。", "", "| 模型 | 可执行 | EX正确 |", "| --- | ---: | ---: |"]
    for label,m in state["output_metrics"].items():lines.append(f"| {label} | {m['executable_count']}/{m['total']} | {m['execution_match_count']}/{m['total']} |")
    lines += ["","Loss数值与逐步日志见summary.json.profiles。SFT与DPO目标不同，不能直接比较两种Loss大小。名义有效batch16，尾批可能较小；同起点、数据chosen重复次数及8步终点，不是等计算量实验。","","冻结SFT哈希未变化。正式评估应使用完整1034题验证及703题来源一致子集；当前数据仅33对训练，不据此声称DPO泛化提升。","","配置：configs/cspider/preference_pilot/{chosen_sft,dpo}/train.yaml。训练实际调用当前LLaMA Factory run_exp，额外回调只记录日志和显存，不改目标函数。","","数据、权重、日志与预测保留；可再生专用数据缓存已清理。"]
    (REPORT/"results.md").write_text("\n".join(lines)+"\n")
    print("小实验与输出验收完成。",flush=True)

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--train":child(Path(sys.argv[2]))
    else:
        try:main()
        except Exception:
            save(REPORT/"failure.json",{"error":traceback.format_exc()})
            if (REPORT/"summary.json").exists():
                s=read(REPORT/"summary.json");s.update(status="failed",error=traceback.format_exc());save(REPORT/"summary.json",s)
            raise
