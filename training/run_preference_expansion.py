"""独立后台双卡采样并自动构建扩充偏好候选；不启动DPO训练。"""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
os.environ["CUDA_VISIBLE_DEVICES"]=""
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save
DATA=Path("/data/SchemaTune-Qwen");REPORT=ROOT/"experiments/cspider/preference_expansion";OUTPUT=DATA/"outputs/cspider/preference_expansion"
def read(p):return json.loads(p.read_text())
def run(args,log,gpu,phase):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),TOKENIZERS_PARALLELISM="false",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("w") as f:
        p=subprocess.Popen([sys.executable,"-u",*map(str,args)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        save(REPORT/"progress"/(phase+".json"),{"status":"running","pid":p.pid,"gpu":gpu,"log":str(log)})
        code=p.wait()
    save(REPORT/"progress"/(phase+".json"),{"status":"completed" if code==0 else "failed","returncode":code,"gpu":gpu,"log":str(log)})
    if code:raise RuntimeError(f"任务失败：{log}")
def sample(k):
    out=DATA/f"evaluations/cspider/preference_expansion/sample_{k}"
    cfg=ROOT/f"configs/cspider/preference_expansion/sample_{k}/inference.json"
    run([ROOT/"inference/predict_sql.py","--config",cfg,"--output-dir",out],OUTPUT/"logs"/f"sample_{k}.log",k-1,f"sample_{k}")
def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);lock=(OUTPUT/"runner.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (REPORT/"summary.json").exists():raise RuntimeError("已有任务记录，拒绝重复启动")
    state={"status":"sampling","pid":os.getpid(),"questions":2000,"new_responses_planned":4000,"estimated_minutes":[20,40],"training_started":False,"test_used":False};save(REPORT/"summary.json",state)
    print("双卡候选采样启动，各2000题，预计推理加筛选20–40分钟。",flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fs=[pool.submit(sample,k) for k in [1,2]]
        for f in fs:f.result()
    state["status"]="candidate_screening";save(REPORT/"summary.json",state)
    run([ROOT/"preprocessing/expand_sql_preferences.py","build"],OUTPUT/"logs/build_preferences.log",None,"build_preferences")
    state.update(status="silver_candidates_ready_pending_sample_audit",data_summary=read(REPORT/"preference_data/summary.json"));save(REPORT/"summary.json",state)
    save(REPORT/"cleanup.json",{"status":"completed","removed":[],"note":"未生成训练权重或专用缓存；正式候选、筛选依据、审核队列与日志必须保留。"})
    print("双卡采样和保守筛选完成，等待抽样语义审阅；未启动正式训练。",flush=True)
if __name__=="__main__":
    try:main()
    except Exception:
        error=traceback.format_exc();save(REPORT/"failure.json",{"error":error})
        if (REPORT/"summary.json").exists():
            s=read(REPORT/"summary.json")
            if s.get("pid")==os.getpid():s.update(status="failed",error=error);save(REPORT/"summary.json",s)
        raise
