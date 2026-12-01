"""双卡完成DPO参考身份核验与训练来源候选采样，不启动正式训练。"""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
os.environ["CUDA_VISIBLE_DEVICES"]=""
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save
DATA=Path("/data/SchemaTune-Qwen");REPORT=ROOT/"experiments/cspider/dpo_preparation"

def run(args,log,gpu):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM="false",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("w") as stream:
        p=subprocess.Popen([sys.executable,"-u",*map(str,args)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        save(REPORT/"progress"/(log.stem+".json"),{"status":"running","pid":p.pid,"gpu":gpu,"log":str(log)})
        code=p.wait()
    save(REPORT/"progress"/(log.stem+".json"),{"status":"completed" if code==0 else "failed","returncode":code,"gpu":gpu,"log":str(log)})
    if code:raise RuntimeError(str(log))

def sample(k,gpu):
    path=ROOT/f"configs/cspider/dpo_preparation/candidates/sample_{k}/inference.json"
    cfg=json.loads(path.read_text());cfg["gpu_index"]=gpu;save(path,cfg)
    out=DATA/f"evaluations/cspider/dpo_preparation/candidates/sample_{k}"
    run([ROOT/"inference/predict_sql.py","--config",path,"--output-dir",out],out.parent/f"sample_{k}.log",gpu)

def first():
    run([ROOT/"training/verify_dpo_reference.py"],DATA/"outputs/cspider/dpo_preparation/logs/reference_identity.log",0)
    sample(2,0)

def second():
    sample(1,1);sample(3,1)

def main():
    save(REPORT/"summary.json",{"status":"gpu_preparation","formal_dpo_training_started":False,"estimated_gpu_minutes":[7,17],"test_used":False})
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fs=[pool.submit(first),pool.submit(second)]
        for f in fs:f.result()
    run([ROOT/"preprocessing/prepare_sql_preferences.py","build"],DATA/"outputs/cspider/dpo_preparation/logs/build_preferences.log",0)
    save(REPORT/"summary.json",{"status":"candidates_and_identity_completed","formal_dpo_training_started":False,"test_used":False})
if __name__=="__main__":main()
