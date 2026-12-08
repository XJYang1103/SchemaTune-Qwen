"""执行事先冻结的三模型最终测试；不根据测试成绩调整模型与协议。"""
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
os.environ["CUDA_VISIBLE_DEVICES"]=""
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save
DATA=Path("/data/SchemaTune-Qwen");REPORT=ROOT/"experiments/cspider/final_test";OUTPUT=DATA/"evaluations/cspider/final_test"
LABELS=["base_model","sft_model","dpo_model"]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def command(args,log,gpu,phase):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),TOKENIZERS_PARALLELISM="false",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("w") as f:
        proc=subprocess.Popen([sys.executable,"-u",*map(str,args)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        save(REPORT/"progress"/(phase+".json"),{"status":"running","pid":proc.pid,"gpu":gpu,"log":str(log)})
        code=proc.wait()
    save(REPORT/"progress"/(phase+".json"),{"status":"completed" if code==0 else "failed","returncode":code,"log":str(log)})
    if code:raise RuntimeError(f"{phase}失败，详见{log}")
def generate(label,gpu,batch,attempt,protocol):
    cfg=protocol["generation"]|{"batch_size":batch,"model_path":protocol["base_model"],"data_file":protocol["test_file"],"gpu_index":gpu,"run_kind":"frozen_final_test"}
    if protocol["models"][label]["adapter"]:cfg["adapter_path"]=protocol["models"][label]["adapter"]
    path=ROOT/f"configs/cspider/final_test/attempt_{attempt}/{label}/inference.json";save(path,cfg)
    out=OUTPUT/f"attempt_{attempt}"/label
    command([ROOT/"inference/predict_sql.py","--config",path,"--output-dir",out],OUTPUT/"logs"/f"attempt_{attempt}_{label}_inference.log",gpu,f"inference_attempt_{attempt}_{label}")
    return out

def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);lock=(OUTPUT/"runner.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (REPORT/"summary.json").exists():raise RuntimeError("已有最终测试任务，拒绝重复启动")
    protocol=read(REPORT/"protocol.json")
    for name,h in protocol["implementation_sha256"].items():assert sha(ROOT/name)==h
    for model in protocol["models"].values():
        for name,h in model.get("adapter_sha256",{}).items():assert sha(Path(model["adapter"])/name)==h
    test=Path(protocol["test_file"]);rs=[json.loads(l) for l in test.read_text().splitlines() if l.strip()]
    assert len(rs)==2147 and len({r["db_id"] for r in rs})==40
    state={"status":"generation","pid":os.getpid(),"protocol_sha256":sha(REPORT/"protocol.json"),"test_file_sha256":sha(test),"test_rows":len(rs),"test_databases":40,"estimated_minutes":[30,60],"attempts":[]};save(REPORT/"summary.json",state)
    batch=protocol["generation"]["batch_size"]
    for attempt in range(1,8):
        print(f"最终测试第{attempt}轮，batch{batch}；GPU0原模型后DPO，GPU1 SFT，不查看成绩决定重跑。",flush=True)
        def worker0():
            return {label:generate(label,0,batch,attempt,protocol) for label in ["base_model","dpo_model"]}
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            a=pool.submit(worker0);b=pool.submit(generate,"sft_model",1,batch,attempt,protocol)
            locations=a.result();locations["sft_model"]=b.result()
        configs={k:read(v/"run_config.json") for k,v in locations.items()}
        assert all(v["completed"] and v["sample_count"]==2147 for v in configs.values())
        schedules=[v["actual_batch_sizes"] for v in configs.values()]
        state["attempts"].append({"attempt":attempt,"requested_batch":batch,"actual_batch_sizes":{k:v["actual_batch_sizes"] for k,v in configs.items()},"batch_changes":{k:v["batch_size_changes"] for k,v in configs.items()}});save(REPORT/"summary.json",state)
        if all(x==schedules[0] for x in schedules):break
        smaller=min([batch]+[c["to"] for v in configs.values() for c in v["batch_size_changes"]])
        if smaller>=batch:raise RuntimeError("实际批次不同但无OOM回退依据，不能绕过条件检查")
        batch=smaller
        print(f"真实OOM导致批次不一致，三模型统一已运行的batch{batch}重生成，不比较不一致输出。",flush=True)
    else:raise RuntimeError("无法统一实际批次")
    state.update(status="scoring",selected_attempt=attempt,model_directories={k:str(v) for k,v in locations.items()});save(REPORT/"summary.json",state)
    state["metrics"]={}
    for label in LABELS:
        out=locations[label]
        command([ROOT/"evaluation/evaluate_sql.py","--split","test","--gold",out/"evaluation_gold.jsonl","--predictions",out/"predictions.jsonl","--output-dir",out/"metrics_timeout10","--timeout","10"],OUTPUT/"logs"/(label+"_evaluation.log"),None,"evaluation_"+label)
        m=read(out/"metrics_timeout10/summary.json");assert m["total"]==2147 and m["missing_prediction_count"]==0
        state["metrics"][label]=m;save(REPORT/"summary.json",state)
    state["comparisons"]={}
    for before,after in [("base_model","sft_model"),("base_model","dpo_model"),("sft_model","dpo_model")]:
        name=before+"_vs_"+after;out=OUTPUT/"comparisons"/name
        command([ROOT/"evaluation/compare_models.py","--baseline",locations[before],"--candidate",locations[after],"--metrics-dir-name","metrics_timeout10","--output-dir",out],OUTPUT/"logs"/(name+".log"),None,name)
        state["comparisons"][name]=read(out/"summary.json")
    for model in protocol["models"].values():
        for name,h in model.get("adapter_sha256",{}).items():assert sha(Path(model["adapter"])/name)==h
    state.update(status="completed",frozen_adapters_unchanged=True);save(REPORT/"summary.json",state)
    lines=["# 三模型最终测试","","模型与协议先冻结，再对CSpider保留测试集2147题/40库评价。未据测试分数调参或重新选择检查点。","","| 模型 | 全量EX | 来源一致子集EX | 子集分母/覆盖率 | 可执行率 | 原始EM | 规范化EM |","| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label,m in state["metrics"].items():
        sub=m["reliable_execution_subset"]
        lines.append(f"| {label} | {m['execution_accuracy']:.2%} ({m['execution_match_count']}/2147) | {sub['execution_accuracy']:.2%} | {sub['total']} / {sub['coverage']:.2%} | {m['executable_rate']:.2%} | {m['spider_em']:.2%} | {m['spider_em_normalized']:.2%} |")
    lines += ["","## 逐题变化","","| 对照 | 全量修复/退步 | 子集修复/退步 |","| --- | ---: | ---: |"]
    for name,c in state["comparisons"].items():
        a=c["full_set_changes"];b=c["reliable_subset_changes"];lines.append(f"| {name} | {a.get('fixed',0)} / {a.get('regressed',0)} | {b.get('fixed',0)} / {b.get('regressed',0)} |")
    lines += ["","## 协议与限制","","项目EX严格按既定列/行/重复规则比较，不等于官方Spider EX或Test Suite Accuracy；Spider EM存在解析限制，不能单独判语义正确。子集由预先固定来源规则筛选，不是人工金标，分母与覆盖率必须独立报告。","","训练仅一个随机种子，多次验证集选模；公开数据可能被预训练见过，不能声称显著稳定提升或无预训练污染。参考异常与缺失计数见summary.json，未静默缩小分母。","","protocol.json保存测试前冻结身份和规则；summary.json保存真实批次、模型路径、评分与比较。没有产生新的训练权重。测试只用于最终报告，不用于后续训练。"]
    (REPORT/"results.md").write_text("\n".join(lines)+"\n")
    save(REPORT/"cleanup.json",{"status":"completed","removed":[],"reason":"本轮无训练中间权重或专用数据缓存；保留正式预测、评分、必要日志与批次回退证据。"})
    print("最终测试完成。",flush=True)
if __name__=="__main__":
    try:main()
    except Exception:
        error=traceback.format_exc();save(REPORT/"failure.json",{"error":error})
        if (REPORT/"summary.json").exists():
            state=read(REPORT/"summary.json")
            if state.get("pid")==os.getpid():state.update(status="failed",error=error);save(REPORT/"summary.json",state)
        raise
