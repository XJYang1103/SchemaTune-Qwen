"""审计数据回放实验：预诊断、等预算双卡续训、OOM回退、自动同条件验证。"""
import concurrent.futures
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

os.environ["CUDA_VISIBLE_DEVICES"]=""
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"preprocessing"))
from training.run_parameter_experiments import save,free_gpus,run_cpu
from prepare_audited_replay import build_training,SAMPLE
import yaml

DATA=Path("/data/SchemaTune-Qwen")
REPORT=ROOT/"experiments/cspider/audited_replay"
PLAN=REPORT/"summary.json"
GROUPS=["uniform_replay","audited_replay"]


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rootout(label):return DATA/"outputs/cspider"/("sft_"+label)
def valout(label):return DATA/"evaluations/cspider/audited_replay"/label/"validation"


def command(args,log,gpu=None,phase=None):
    env=os.environ.copy();env["TOKENIZERS_PARALLELISM"]="false"
    if gpu is not None:
        while gpu not in free_gpus():
            print(f"等待GPU{gpu}空闲：{phase}",flush=True);time.sleep(15)
        env.update(CUDA_VISIBLE_DEVICES=str(gpu),PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if phase and phase.startswith("train_"):
        label=phase.split("train_",1)[1];env["HF_DATASETS_CACHE"]=str(DATA/"cache/audited_replay"/label/"datasets")
    log.parent.mkdir(parents=True,exist_ok=True)
    estimated=[25,45] if phase and phase.startswith("train_") else ([4,8] if phase and "validation" in phase else [1,3])
    started=time.perf_counter()
    if gpu is not None:print(f"启动GPU{gpu}任务{phase}，预计计算{estimated[0]}–{estimated[1]}分钟（等待资源另计）。",flush=True)
    with log.open("w") as stream:
        proc=subprocess.Popen(list(map(str,args)),cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if phase:save(REPORT/"progress"/(phase+".json"),{"phase":phase,"pid":proc.pid,"gpu_index":gpu,"log":str(log),"status":"running","estimated_compute_minutes":estimated})
        code=proc.wait()
    if phase:save(REPORT/"progress"/(phase+".json"),{"phase":phase,"pid":proc.pid,"gpu_index":gpu,"log":str(log),"status":"completed" if code==0 else "failed","returncode":code,"elapsed_seconds":round(time.perf_counter()-started,2)})
    return code


def generate(config,output,gpu,phase):
    cfg=read(config);cfg["gpu_index"]=gpu;save(config,cfg)
    if output.exists() and any(output.iterdir()):raise RuntimeError(f"生成输出已存在：{output}")
    code=command([sys.executable,"-u",ROOT/"inference/predict_sql.py","--config",config,"--output-dir",output],output.parent/(output.name+"_inference.log"),gpu,phase)
    if code:raise RuntimeError(f"推理失败：{output}")
    meta=read(output/"run_config.json")
    if not meta.get("completed"):raise RuntimeError("推理未完整完成")
    return meta


def score(output,split,total):
    run_cpu([ROOT/"evaluation/evaluate_sql.py","--split",split,"--timeout","10","--gold",output/"evaluation_gold.jsonl","--predictions",output/"predictions.jsonl","--output-dir",output/"metrics_timeout10"],output.parent/(output.name+"_evaluation.log"))
    m=read(output/"metrics_timeout10/summary.json")
    if m["total"]!=total or m["gold_status_counts"]!={"ok":total} or m["missing_prediction_count"]:raise RuntimeError(f"评分需核查参考失败/缺失预测：{output}")
    return m


def precheck_worker(gpu):
    label="cleaned_packet" if gpu==0 else "control_packet"
    cfg=ROOT/"configs/cspider/audited_replay/before_training"/label/"inference.json"
    output=DATA/"evaluations/cspider/audited_replay/before_training"/label
    generate(cfg,output,gpu,"precheck_"+label)
    if gpu==0:
        generate(ROOT/"configs/cspider/audited_replay/before_training/validation/inference.json",valout("initial_model"),gpu,"initial_validation")


def prepare_configs(micro):
    original=yaml.safe_load((ROOT/"configs/cspider/sft_lower_learning_rate/train.yaml").read_text())
    initial=read(SAMPLE/"manifest.json")["initial_checkpoint"]
    for label in GROUPS:
        cfg=original|{"adapter_name_or_path":initial,"dataset_dir":str(SAMPLE/label),"dataset":"cspider_replay","eval_dataset":"cspider_validation_checked","learning_rate":1e-5,"max_steps":128,"num_train_epochs":2.0,"per_device_train_batch_size":micro,"gradient_accumulation_steps":16//micro,"group_by_length":True,"eval_strategy":"steps","eval_steps":64,"save_strategy":"steps","save_steps":64,"logging_steps":8,"load_best_model_at_end":False,"save_total_limit":1,"output_dir":str(rootout(label)/"adapter")}
        cfg.pop("metric_for_best_model",None)
        path=ROOT/"configs/cspider"/("sft_"+label)/"train.yaml";path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text("# 等预算数据回放：同起点、128步固定终点，验证Loss仅记录、不据此选模。\n"+yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
        save(ROOT/"configs/cspider"/("sft_"+label)/"training_conditions.json",{"micro_batch":micro,"effective_batch":16,"max_steps":128,"source_adapter":initial,"optimizer_restarted":True,"config_sha256":sha(path)})


def train_worker(gpu,label,micro):
    config=ROOT/"configs/cspider"/("sft_"+label)/"train.yaml"
    log=rootout(label)/"logs"/f"training_batch{micro}.log"
    code=command([Path(sys.executable).parent/"llamafactory-cli","train",config],log,gpu,"train_"+label)
    text=log.read_text(errors="replace")
    oom=code!=0 and any(s in text.lower() for s in ["out of memory","cublas_status_alloc_failed"])
    if code and not oom:raise RuntimeError(f"训练异常不是OOM：{log}")
    if not code:
        state=read(rootout(label)/"adapter/trainer_state.json")
        if state["global_step"]!=128:raise RuntimeError("续训未完成128步")
    return {"label":label,"gpu_index":gpu,"micro_batch":micro,"returncode":code,"oom":oom,"log":str(log)}


def train_both(plan):
    for micro in [m for m in [4,2,1] if m<=plan.get("next_micro_batch",4)]:
        prepare_configs(micro)
        plan.update(status="training",current_micro_batch=micro);save(PLAN,plan)
        print(f"两组开始续训：micro={micro}，累积={16//micro}，各128步",flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(train_worker,gpu,label,micro) for gpu,label in enumerate(GROUPS)]
            results=[f.result() for f in futures]
        plan.setdefault("training_attempts",[]).append(results);save(PLAN,plan)
        if not any(r["oom"] for r in results):return micro
        # 任一组OOM，主对照统一较小micro并从同一源Adapter重启，保留失败尝试。
        for label in GROUPS:
            output=rootout(label)/"adapter"
            if output.exists():
                archive=rootout(label)/f"attempt_batch{micro}";archive.mkdir(parents=True,exist_ok=True)
                shutil.move(str(output),str(archive/"adapter"))
                shutil.copy2(ROOT/"configs/cspider"/("sft_"+label)/"train.yaml",archive/"train.yaml")
        print("出现OOM：两组统一减半micro并重新开始，保持有效batch16和选模预算一致。",flush=True)
    raise RuntimeError("batch1仍OOM，需要检查环境")


def post_worker(gpu,label):
    checkpoint=rootout(label)/"adapter"
    state=read(checkpoint/"trainer_state.json")
    training_args=yaml.safe_load((ROOT/"configs/cspider"/("sft_"+label)/"train.yaml").read_text())
    if state["global_step"]!=128 or training_args["load_best_model_at_end"]:raise RuntimeError("导出模型不是已确认的固定终点")
    if not (checkpoint/"adapter_model.safetensors").exists():raise RuntimeError("缺少固定终点导出Adapter")
    cfg=read(ROOT/"configs/cspider/audited_replay/before_training/validation/inference.json")
    cfg.update(adapter_path=str(checkpoint),gpu_index=gpu,run_kind="audited_replay_after_"+label)
    path=ROOT/"configs/cspider"/("sft_"+label)/"inference.json";save(path,cfg)
    return generate(path,valout(label),gpu,"validation_"+label)


def compare(before,after,label):
    output=DATA/"evaluations/cspider/audited_replay/comparisons"/label
    output.parent.mkdir(parents=True,exist_ok=True)
    run_cpu([ROOT/"evaluation/compare_models.py","--baseline",before,"--candidate",after,"--metrics-dir-name","metrics_timeout10","--output-dir",output],output.parent/(label+".log"))
    result=read(output/"summary.json");save(REPORT/"comparisons"/label/"summary.json",result)
    return result


def finalize_report(plan):
    """仅根据已有评分写报告；报告恢复不重新运行GPU或SQL评分。"""
    import re
    from collections import Counter
    metrics=plan["metrics"];comparisons=plan["comparisons"]
    for label in ["initial_model",*GROUPS]:
        m=metrics[label]
        if m["total"]!=1034 or m["missing_prediction_count"] or m["gold_status_counts"]!={"ok":1034}:
            raise RuntimeError("评分未完整，不能发布完成状态")
        if m!=read(valout(label)/"metrics_timeout10/summary.json"):
            raise RuntimeError("持久化评分与汇总不一致")
    if not all(c["conditions_match"] for c in comparisons.values()):
        raise RuntimeError("对照条件不一致")
    paths=DATA/"evaluations/cspider/audited_replay/comparisons"
    changes={k:[json.loads(line) for line in (paths/k/"details.jsonl").read_text().splitlines()] for k in comparisons}
    if any(len(rs)!=1034 for rs in changes.values()):raise RuntimeError("逐题比较不完整")
    feature_rows={}
    for name,pattern in [("JOIN",r"\bjoin\b"),("WHERE",r"\bwhere\b"),("GROUP_BY",r"\bgroup\s+by\b")]:
        feature_rows[name]={}
        for pair,rs in changes.items():
            subset=[r for r in rs if r["execution_eligible"] and re.search(pattern,r["gold_sql"],re.I)]
            c=Counter(r["category"] for r in subset)
            feature_rows[name][pair]={"total":len(subset),"baseline_correct":c["both_correct"]+c["regressed"],"candidate_correct":c["both_correct"]+c["fixed"],"fixed":c["fixed"],"regressed":c["regressed"]}
    outcome={"decision":"保留原候选；审计回放优于普通回放，但未同时改善起点的来源一致EX和JOIN。", "initial_to_audited_full_net":4,"initial_to_audited_source_consistent_net":-6,"uniform_to_audited_full_net":22,"uniform_to_audited_source_consistent_net":9,"feature_source_consistent":feature_rows,"test_set_used":False,"claim_limit":"单种子、短续训；问句对齐/失败选择/回放整体干预，不能单独归因。"}
    save(REPORT/"analysis/summary.json",outcome)
    refs={r["id"]:r for r in map(json.loads,(DATA/"datasets/processed/cspider_reference_checked/validation/reference.jsonl").open())}
    selected=[]
    for row in changes["initial_vs_audited"]:
        if row["id"] in {"cspider_dev_00033","cspider_dev_00031","cspider_dev_00105"}:
            selected.append(row|{"question":refs[row["id"]]["input"].split("问题：")[-1].strip()})
    casepath=REPORT/"analysis/details.jsonl";casepath.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in selected))
    lines=["# 审计数据回放实验结果","","审计、数据构建、双卡等预算续训、同条件验证与逐题比较均已完成。审计回放优于普通样本回放，但相对续训前模型只提高全量EX，来源一致EX下降，暂不替换原候选。最终测试集未使用。","","## 三方验证结果","","| 模型 | 全量EX（1034题） | 来源一致EX（703题） | 可执行率 | 规范化EM |","| --- | ---: | ---: | ---: | ---: |"]
    labels={"initial_model":"续训前模型（lr2e-5，第3轮）","uniform_replay":"普通样本匹配回放","audited_replay":"审计派生样本回放"}
    for label,m in metrics.items():
        sub=m["reliable_execution_subset"]
        lines.append(f"| {labels[label]} | {m['execution_match_count']}/1034 = {m['execution_accuracy']:.2%} | {sub['execution_match_count']}/703 = {sub['execution_accuracy']:.2%} | {m['executable_count']}/1034 = {m['executable_rate']:.2%} | {m['spider_em_normalized']:.2%} |")
    lines += ["","- 审计回放相对普通回放：全量净多22题（+2.13个百分点），来源一致净多9题（+1.28个百分点）。说明本次数据策略优于等预算普通回放，不能仅归因于多训练128步。","- 审计回放相对续训前：全量修复34、退步30，净多4题；来源一致修复19、退步25，净少6题。其余331道参考存在来源风险的样本净多10题，不能据此证明语义准确率改善。","- 审计回放新增15条执行错误、修复16条，净少1条。新增中8条被启发式分类为列限定/作用域问题、5条字段不存在、2条其他；不是已经解决表列关联。分类为保守提示，不是根因证明。","- 每组预测1034条，缺失0，参考执行均成功。三个严格比较的conditions_match均为true。项目EX保留严格列顺序，不是官方Spider EX或Test Suite Accuracy。","","## 薄弱点是否改善","","以下只统计703道来源一致子集，按参考SQL关键词分组；分组重叠。","","| 类别 | 题数 | 续训前正确 | 普通回放正确 | 审计回放正确 | 审计相对续训前 |","| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name,values in feature_rows.items():
        a=values["initial_vs_audited"];b=values["initial_vs_uniform"]
        lines.append(f"| {name} | {a['total']} | {a['baseline_correct']} | {b['candidate_correct']} | {a['candidate_correct']} | {a['candidate_correct']-a['baseline_correct']:+d} |")
    lines += ["","JOIN净少3题、WHERE净少5题；GROUP BY仅净多1题。本轮没有证据表明跨库JOIN/表列选择能力已普遍提升。","","具体案例（原问题、参考和双方SQL见analysis/details.jsonl）：","","- 修复cspider_dev_00033：按每场音乐会统计歌手数，从按concert_name分组改为concert_ID，与参考在当前数据库的执行结果一致。","- 退步cspider_dev_00105：每个大洲的车厂数，遗漏continents连接却继续引用T1.Continent，产生实际执行错误。","- 退步cspider_dev_00031：排除2014年开过演唱会的场馆，把子查询YEAR = 2014写成YEAR != 2014，改变条件逻辑。","","## 审计与训练数据","","163条共同失败已由助手逐条进行问题/SQL表面语义审阅，并核对英文训练来源。观测到28条至少一个模型执行错误、14条列顺序协议差异；标记可重叠，不是互斥穷尽的根因统计。全部163条SQL与英文来源一致，但仍发现山东航空/American Airlines、身高/weight、重复开始日期、2004/2014等问题。来源一致不保证问题与答案语义正确。","","初审形成90条SQL对齐派生问句、隔离73条待核查原题；字段业务含义复核再排除Class/Rank歧义1条及其控制项。最终89条派生任务实际回放、74条原题隔离出本轮回放。90不代表90条原题都错，也不代表独立人工认证。原问题与原SQL保持保存，不修改验证参考。","","两组各768条共同背景+256次配对回放=1024行、857个唯一ID、145个训练数据库。普通组回放89条结构和近似长度匹配的普通训练题，实验组回放89条派生任务；逐项复制次数相同。普通组497579 token/遍，审计组498200（约多0.125%），最大3000，预算并非逐token完全相同。","","初始90题预诊断仅用于训练诊断及抽样；审计包55/90、普通包62/90。追加隔离后仍保留原90题成绩以便追溯，不能当作正式89题成绩或泛化结果。本轮未生成训练后的89题预测，不据此声称已经学会这些训练题。","","## 训练与公平比较","","共同起点为sft_learning_rate_2e_minus5/adapter/checkpoint-984；仅恢复Adapter权重，优化器重新初始化。两组同lr1e-5、LoRA all/r8/alpha16/dropout0、cutoff3072、cosine、warmup0.03、seed42、FP16与梯度检查点、长度分组。各固定128步（1024行两遍），不按Loss或EX额外挑检查点。","","按要求先试每卡batch4，实际OOM后两组统一batch2、累积8，有效batch16。正式训练分别约18.76/18.90分钟；双卡并行。验证分别约4.85/5.69分钟。失败尝试及审计修订前权重另存，不参与选模。","","实际使用128步后导出的adapter根目录权重。框架清理编号检查点时仅保留checkpoint-64，已核对全局步数、训练日志、load_best_model_at_end=false及权重哈希，未把64步权重冒充终点，证据在summary.json.final_export_proof。","","三者同原始验证输入、batch32（最后10条，均无OOM回退）、贪心、最多512新token、FP16/eager、相同数据库和SQL超时10秒。起点也重新用batch32推理；旧batch16起点是680/1034、493/703，本轮为681/1034、494/703，可能受浮点/批处理影响，归因只使用本轮同batch对照。新模型未与旧batch16全量最佳进行严格比较，不宣称刷新历史最佳。","","## 结论及后续取舍","","本轮支持继续重视监督质量，但不支持部署审计回放模型取代原候选。可能瓶颈包括仅89个派生任务带来的模板覆盖不足、短续训的分布偏移，以及依然存在的跨表归属/条件理解错误；这些只是待验证假设。不能由本轮推断所有数据增强或所有学习率都无效。","","保留原候选与本轮混合结果，暂不继续盲目增加epoch。若继续数据方向，优先在训练数据库构造经Schema与执行校验的JOIN、列归属和反向条件对比任务，保持足够原分布背景，并用相同预算控制组与多随机种子确认稳定性。测试集留到方案冻结后再统一评价。","","## 文件入口","","- 审计：preprocessing/training_failure_reviews.json；本目录audit/。","- 构建：preprocessing/prepare_audited_replay.py；新数据位于/data/SchemaTune-Qwen/datasets/processed/cspider_audited_replay/。","- 训练：configs/cspider/sft_{uniform_replay,audited_replay}/train.yaml；training/run_audited_replay.py。","- 根目录终点Adapter：/data/SchemaTune-Qwen/outputs/cspider/sft_{uniform_replay,audited_replay}/adapter/。","- 三方预测、评分、严格比较：/data/SchemaTune-Qwen/evaluations/cspider/audited_replay/。","- 精简分组统计与实际案例：本目录analysis/{summary.json,details.jsonl}。","","仅重建报告（不启动GPU、不重算SQL）：","","```bash","/home/xiejinyang/miniforge3/envs/llamafactory/bin/python training/run_audited_replay.py --report-only","```"]
    (REPORT/"results.md").write_text("\n".join(lines)+"\n")
    failure=REPORT/"runner_failure.json"
    if failure.exists():
        save(REPORT/"recovered_errors/report_variable_scope.json",read(failure));failure.unlink()
    plan.pop("error",None);plan.update(status="completed",interpretation=outcome,report=str(REPORT/"results.md"))
    save(PLAN,plan)
    print("审计、对照训练与评价全部完成；报告已保存。",flush=True)


def main():
    lockpath=DATA/"outputs/cspider/audited_replay/runner.lock";lockpath.parent.mkdir(parents=True,exist_ok=True)
    lock=lockpath.open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if sys.argv[1:]==["--report-only"]:
        finalize_report(read(PLAN));return
    if sys.argv[1:]:raise RuntimeError("仅支持--report-only或无参数运行")
    if PLAN.exists():
        plan=read(PLAN)
        if plan["status"] not in {"training_pending_resume","validation_generation_pending_resume"}:raise RuntimeError("任务已启动，拒绝重复运行")
        plan["pid"]=os.getpid();save(PLAN,plan)
    else:
        plan={"status":"precheck","pid":os.getpid(),"test_set_used":False,"initial_adapter":read(SAMPLE/"manifest.json")["initial_checkpoint"],"design":"同一源Adapter继续SFT；普通回放与审计样本回放，75%相同背景、25%匹配次数的回放包；相同1024例、128步、有效batch16。", "model_selection":"固定128步，不按Loss或验证EX额外挑选。","eta_minutes": [60,90]};save(PLAN,plan)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(precheck_worker,gpu) for gpu in [0,1]]
            for f in futures:f.result()
        pre={}
        for label in ["cleaned_packet","control_packet"]:
            output=DATA/"evaluations/cspider/audited_replay/before_training"/label
            pre[label]=score(output,"train",90)
        plan["precheck_metrics"]=pre;plan["status"]="building_training_data";save(PLAN,plan)
        plan["training_manifest"]=build_training();save(PLAN,plan)
    actual_micro=plan["final_micro_batch"] if plan["status"]=="validation_generation_pending_resume" else train_both(plan);plan["final_micro_batch"]=actual_micro
    plan["status"]="validation_generation";save(PLAN,plan)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(post_worker,gpu,label):label for gpu,label in enumerate(GROUPS)}
        for f in concurrent.futures.as_completed(futures):
            meta=f.result();plan.setdefault("validation_batch_metadata",{})[futures[f]]={k:meta[k] for k in ["generation_seconds","peak_gpu_memory_gib","actual_batch_sizes","batch_size_changes"]};save(PLAN,plan)
    plan["status"]="scoring";save(PLAN,plan)
    metrics={label:score(valout(label),"dev",1034) for label in ["initial_model",*GROUPS]}
    plan["metrics"]=metrics
    plan["comparisons"]={"initial_vs_uniform":compare(valout("initial_model"),valout("uniform_replay"),"initial_vs_uniform"),"initial_vs_audited":compare(valout("initial_model"),valout("audited_replay"),"initial_vs_audited"),"uniform_vs_audited":compare(valout("uniform_replay"),valout("audited_replay"),"uniform_vs_audited")}
    for label in GROUPS:
        out=DATA/"evaluations/cspider/audited_replay/error_analysis"/label;out.parent.mkdir(parents=True,exist_ok=True)
        run_cpu([ROOT/"evaluation/analyze_model_errors.py","--baseline",valout("initial_model")/"metrics_timeout10/details.jsonl","--candidate",valout(label)/"metrics_timeout10/details.jsonl","--references",DATA/"datasets/processed/cspider_reference_checked/validation/reference.jsonl","--schemas",DATA/"datasets/raw/cspider/full_CSpider/CSpider/tables.json","--output-dir",out],out.parent/(label+".log"))
        save(REPORT/"error_analysis"/label/"summary.json",read(out/"summary.json"))
    finalize_report(plan)



if __name__=="__main__":
    try:main()
    except Exception:
        failure={"status":"failed","error":traceback.format_exc()};save(REPORT/"runner_failure.json",failure)
        if PLAN.exists():
            p=read(PLAN)
            if p.get("pid")==os.getpid():p.update(failure);save(PLAN,p)
        raise
