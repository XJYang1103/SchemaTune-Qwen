"""双卡各运行一个质控DPO学习率方案，随后统一生成、评分和严格对照。"""
import concurrent.futures
import fcntl
import hashlib
import json
import math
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
DATA=Path("/data/SchemaTune-Qwen");REPORT=ROOT/"experiments/cspider/preference_quality";OUTPUT=DATA/"outputs/cspider/preference_quality";DATASET=DATA/"datasets/processed/cspider_preferences/quality_reviewed_v1"
LABELS={"dpo_learning_rate_5e_minus6":5e-6,"dpo_learning_rate_1e_minus6":1e-6}
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def command(args,log,gpu,phase):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),TOKENIZERS_PARALLELISM="false",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",HF_DATASETS_CACHE=str(DATA/"cache/preference_quality"/phase))
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("w") as f:
        p=subprocess.Popen([sys.executable,"-u",*map(str,args)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        save(REPORT/"progress"/(phase+".json"),{"status":"running","pid":p.pid,"gpu":gpu,"log":str(log)})
        code=p.wait()
    save(REPORT/"progress"/(phase+".json"),{"status":"completed" if code==0 else "failed","returncode":code,"gpu":gpu,"log":str(log)})
    if code:raise RuntimeError(f"任务失败{phase}，详见{log}")
def train(label,gpu,steps):
    cfg=yaml.safe_load((ROOT/"configs/cspider/mixed_preference_training/dpo/train.yaml").read_text())
    cfg.update(dataset_dir=str(DATASET),eval_dataset="sql_preference_validation",do_eval=False,per_device_eval_batch_size=1,
               learning_rate=LABELS[label],max_steps=steps,per_device_train_batch_size=1,gradient_accumulation_steps=16,output_dir=str(OUTPUT/label/"adapter"),logging_steps=1)
    path=ROOT/f"configs/cspider/preference_quality/{label}/train.yaml";path.parent.mkdir(parents=True,exist_ok=True);path.write_text("# 同质控数据，仅改变学习率；固定两遍数据预算，缓存冻结SFT参考，不进行显存压测。\n"+yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
    command([ROOT/"training/run_cached_reference_dpo.py",path],OUTPUT/label/"logs/training.log",gpu,"training_"+label)
    assert read(OUTPUT/label/"adapter/trainer_state.json")["global_step"]==steps
    return {"profile":read(OUTPUT/label/"training_profile.json"),"reference":read(OUTPUT/label/"reference_cache_summary.json"),"preference_before":read(OUTPUT/label/"preference_validation_before/summary.json"),"preference_after":read(OUTPUT/label/"preference_validation_after/summary.json"),"preference_change":read(OUTPUT/label/"preference_validation_change.json")}
def generate(label,gpu):
    cfg=read(ROOT/"configs/cspider/mixed_preference_training/dpo/inference.json")
    cfg.update(gpu_index=gpu,adapter_path=str(OUTPUT/label/"adapter"),run_kind="quality_preference_validation")
    path=ROOT/f"configs/cspider/preference_quality/{label}/inference.json";save(path,cfg)
    out=DATA/"evaluations/cspider/preference_quality"/label/"validation"
    command([ROOT/"inference/predict_sql.py","--config",path,"--output-dir",out],OUTPUT/label/"logs/inference.log",gpu,"inference_"+label)
    return out

def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);lock=(OUTPUT/"runner.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (REPORT/"summary.json").exists():raise RuntimeError("已有实验，拒绝重复启动")
    manifest=read(DATASET/"manifest.json")
    for name,h in manifest["files_sha256"].items():assert sha(DATASET/name)==h
    frozen=read(ROOT/"experiments/cspider/dpo_preparation/frozen_sft/summary.json")
    for name,h in frozen["adapter_sha256"].items():assert sha(Path(frozen["frozen_adapter"])/name)==h
    count=manifest["splits"]["train"];steps=math.ceil(count/16)*2
    state={"status":"training","pid":os.getpid(),"dataset":str(DATASET),"data_summary":manifest,"max_steps":steps,"train_pairs":count,"budget":"约两遍数据；每轮尾部有效batch可能不足16，按固定终点导出","labels":LABELS,"initial_adapter":frozen["frozen_adapter"],"frozen_adapter_sha256":frozen["adapter_sha256"],"test_used":False,"estimated_minutes":[15,35],"scope":"A/B同数据同预算，仅学习率不同；与旧DPO比较同时改变质量、分布、数据规模和步数，不能孤立归因。"}
    save(REPORT/"summary.json",state)
    print(f"质控数据{count}对训练，{steps}步，GPU0/1各一个DPO；训练含缓存粗估5–15分钟，之后同协议完整验证。",flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fs={label:pool.submit(train,label,gpu,steps) for gpu,label in enumerate(LABELS)}
        state["training"]={label:f.result() for label,f in fs.items()}
    state["status"]="validation_generation";save(REPORT/"summary.json",state)
    print("两组训练完成，完整验证推理及评分预计10–20分钟。",flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fs=[pool.submit(generate,label,gpu) for gpu,label in enumerate(LABELS)]
        for f in fs:f.result()
    state["status"]="scoring";save(REPORT/"summary.json",state);state["metrics"]={}
    for label in LABELS:
        out=DATA/"evaluations/cspider/preference_quality"/label/"validation"
        command([ROOT/"evaluation/evaluate_sql.py","--split","dev","--gold",out/"evaluation_gold.jsonl","--predictions",out/"predictions.jsonl","--output-dir",out/"metrics_timeout10","--timeout","10"],OUTPUT/label/"logs/evaluation.log",None,"evaluation_"+label)
        m=read(out/"metrics_timeout10/summary.json");assert m["total"]==1034 and m["missing_prediction_count"]==0 and m["gold_status_counts"]=={"ok":1034}
        state["metrics"][label]=m
    old=DATA/"evaluations/cspider/mixed_preference_training"
    destinations={"frozen_sft":old/"frozen_sft/validation","old_dpo":old/"dpo/validation"}
    destinations.update({label:DATA/"evaluations/cspider/preference_quality"/label/"validation" for label in LABELS})
    state["comparisons"]={}
    comparisons=[(base,label) for base in ["frozen_sft","old_dpo"] for label in LABELS]+[(list(LABELS)[0],list(LABELS)[1])]
    for base,label in comparisons:
        key=base+"_vs_"+label;out=DATA/"evaluations/cspider/preference_quality/comparisons"/key
        command([ROOT/"evaluation/compare_models.py","--baseline",destinations[base],"--candidate",destinations[label],"--metrics-dir-name","metrics_timeout10","--output-dir",out],OUTPUT/"logs"/(key+".log"),None,key)
        state["comparisons"][key]=read(out/"summary.json")
    for name,h in frozen["adapter_sha256"].items():assert sha(Path(frozen["frozen_adapter"])/name)==h
    state.update(status="completed",frozen_adapter_unchanged=True);save(REPORT/"summary.json",state)
    lines=["# 偏好数据质控与DPO学习率对照","",f"训练{count}对，内部留出{manifest['splits']['validation']}对；同冻结SFT起点，固定{steps}步（约两遍），仅A/B学习率不同。", "","| 模型 | 全量EX | 来源一致EX | 可执行率 |","| --- | ---: | ---: | ---: |"]
    allmetrics={k:read(destinations[k]/"metrics_timeout10/summary.json") for k in ["frozen_sft","old_dpo"]};allmetrics.update(state["metrics"])
    for label,m in allmetrics.items():lines.append(f"| {label} | {m['execution_accuracy']:.2%} ({m['execution_match_count']}/1034) | {m['reliable_execution_subset']['execution_accuracy']:.2%} ({m['reliable_execution_subset']['execution_match_count']}/703) | {m['executable_rate']:.2%} |")
    lines += ["","## 偏好内部留出诊断","","| 组别 | 训练前/后偏好准确率 | chosen平均logp变化 | rejected平均logp变化 |","| --- | ---: | ---: | ---: |"]
    for label,t in state["training"].items():lines.append(f"| {label} | {t['preference_before']['preference_accuracy']:.2%} / {t['preference_after']['preference_accuracy']:.2%} | {t['preference_change']['chosen_logp_delta_mean']:.4f} | {t['preference_change']['rejected_logp_delta_mean']:.4f} |")
    lines += ["","留出仍来自此前SFT见过的训练来源数据库，不是独立最终测试；初始策略FP32 LoRA与合并FP16参考有数值差异，初始偏好准确率不等于50%。", "","## 解释边界","","数据逐项助手审阅及执行核对，仍为银标。新旧数据数量、类别、重复遍数和步数不同，旧DPO对照只检验整体策略变化；新A/B才是单学习率变量对照。单种子，不声称统计显著。测试集未使用，项目EX不等于官方Spider EX。", "","冻结参考按实际collator预计算常量，首/中/末核对在线等价；训练cache miss报错，不退回Base，未改DPO目标。各组耗时、显存、更新及偏好诊断见summary.json。"]
    (REPORT/"results.md").write_text("\n".join(lines)+"\n")
    cache=DATA/"cache/preference_quality"
    if cache.exists():shutil.rmtree(cache)
    save(REPORT/"cleanup.json",{"removed_regenerable_cache":str(cache),"preserved":"正式Adapter、配置、源审核、reference常量证据、训练日志、预测评分和比较"})
    print("两组训练、留出诊断与完整验证评价已完成。",flush=True)
if __name__=="__main__":
    try:main()
    except Exception:
        error=traceback.format_exc();save(REPORT/"failure.json",{"error":error})
        if (REPORT/"summary.json").exists():
            state=read(REPORT/"summary.json")
            if state.get("pid")==os.getpid():state.update(status="failed",error=error);save(REPORT/"summary.json",state)
        raise
