"""双卡审核已构造语义对的正例；只准备数据，不启动训练。"""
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
DATA=Path("/data/SchemaTune-Qwen");REPORT=ROOT/"experiments/cspider/targeted_preferences";OUTPUT=DATA/"outputs/cspider/targeted_preferences"
def command(args,log,gpu,phase):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),TOKENIZERS_PARALLELISM="false",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("w") as f:
        p=subprocess.Popen([sys.executable,"-u",*map(str,args)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        save(REPORT/"progress"/(phase+".json"),{"status":"running","pid":p.pid,"gpu":gpu,"log":str(log)})
        code=p.wait()
    save(REPORT/"progress"/(phase+".json"),{"status":"completed" if code==0 else "failed","returncode":code,"log":str(log)})
    if code:raise RuntimeError(str(log))
def review(part):
    command([ROOT/"inference/predict_sql.py","--config",ROOT/f"configs/cspider/targeted_preferences/part_{part}/inference.json","--output-dir",DATA/f"evaluations/cspider/targeted_preferences/part_{part}"],OUTPUT/f"logs/reference_review_{part}.log",part-1,f"reference_review_{part}")
def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);lock=(OUTPUT/"runner.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (REPORT/"summary.json").exists():raise RuntimeError("已存在任务记录，拒绝重复启动")
    state={"status":"reference_review","pid":os.getpid(),"questions":600,"draft_pairs":732,"estimated_minutes":[5,12],"test_used":False,"training_started":False};save(REPORT/"summary.json",state)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fs=[pool.submit(review,k) for k in [1,2]]
        for f in fs:f.result()
    state["status"]="filtering";save(REPORT/"summary.json",state)
    command([ROOT/"preprocessing/build_targeted_preferences.py","finalize"],OUTPUT/"logs/finalize.log",None,"finalize")
    state.update(status="controlled_candidates_pending_surface_audit",data_summary=json.loads((REPORT/"controlled_dataset/summary.json").read_text()));save(REPORT/"summary.json",state)
    print("辅助审核与初步过滤完成，待规则核对和抽审，不训练。",flush=True)
if __name__=="__main__":
    try:main()
    except Exception:
        error=traceback.format_exc();save(REPORT/"failure.json",{"error":error})
        if (REPORT/"summary.json").exists():
            p=json.loads((REPORT/"summary.json").read_text())
            if p.get("pid")==os.getpid():p.update(status="failed",error=error);save(REPORT/"summary.json",p)
        raise
