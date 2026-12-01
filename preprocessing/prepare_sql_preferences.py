"""冻结SFT起点，准备训练题候选池，并筛选可追溯的小规模SQL偏好对。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import sys
import sqlglot

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save
from evaluation.evaluate_sql import execute_sql,results_equal,extract_sql
DATA=Path("/data/SchemaTune-Qwen")
REPORT=ROOT/"experiments/cspider/dpo_preparation"
OUT=DATA/"datasets/processed/cspider_preferences/pilot"
FROZEN=DATA/"frozen/cspider/sft_reference/adapter"
SOURCE=DATA/"outputs/cspider/sft_learning_rate_2e_minus5/adapter/checkpoint-984"

def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def jsonl(p,rs):p.parent.mkdir(parents=True,exist_ok=True);p.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rs))

def prepare():
    if OUT.exists() or FROZEN.exists():raise RuntimeError("准备目录已存在，拒绝覆盖")
    FROZEN.mkdir(parents=True)
    for name in ["adapter_model.safetensors","adapter_config.json"]:shutil.copy2(SOURCE/name,FROZEN/name)
    hashes={name:sha(FROZEN/name) for name in ["adapter_model.safetensors","adapter_config.json"]}
    source_cfg=ROOT/"configs/cspider/sft_learning_rate_2e_minus5/train.yaml"
    previous=DATA/"evaluations/cspider/audited_replay/initial_model/validation"
    metric=read(previous/"metrics_timeout10/summary.json")
    assert read(previous/"run_config.json")["config"]["adapter_path"]==str(SOURCE)
    assert read(SOURCE/"trainer_state.json")["global_step"]==984
    manifest={"source_adapter":str(SOURCE),"frozen_adapter":str(FROZEN),"adapter_sha256":hashes,"source_training_config":str(source_cfg),"source_config_sha256":sha(source_cfg),"selection_rule":"沿用项目既定主指标：来源一致EX；选择已完成检查点比较中的lr2e-5第3轮，不因DPO结果再变更起点。不是全量EX最佳声明。","validation_run":str(previous),"validation_summary_sha256":sha(previous/"metrics_timeout10/summary.json"),"validation_full_ex":metric["execution_accuracy"],"validation_subset_ex":metric["reliable_execution_subset"]["execution_accuracy"],"historical_generation_reused":True,"historical_adapter_hash_was_not_recorded":True,"test_used":False}
    save(REPORT/"frozen_sft/summary.json",manifest)
    raw=rows(DATA/"datasets/processed/cspider_audited_replay/cleaned_packet/reference.jsonl")
    excluded={"cspider_train_06237":"Class/Rank业务歧义","cspider_train_03603":"时长文本的MIN未确认与数值最短一致","cspider_train_05898":"文本价格区间的AVG业务含义未确认"}
    pool=[r for r in raw if r["source_id"] not in excluded]
    train=rows(DATA/"datasets/processed/cspider_reference_checked/training/train_sft.jsonl")
    validation=rows(DATA/"datasets/processed/cspider_reference_checked/validation/reference.jsonl")
    trainids={r["id"] for r in train};traindbs={r["db_id"] for r in train};valdbs={r["db_id"] for r in validation}
    assert all(r["source_id"] in trainids and r["db_id"] in traindbs-valdbs for r in pool)
    dbs=sorted({r["db_id"] for r in pool});random.Random(20261202).shuffle(dbs)
    holdout=set(dbs[:max(1,len(dbs)//5)])
    splits={r["id"]:"validation" if r["db_id"] in holdout else "train" for r in pool}
    jsonl(OUT/"reference.jsonl",pool)
    save(OUT/"split_manifest.json",{"split_by":"训练来源数据库，生成候选及筛选前固定","assignments":splits,"holdout_db_ids":sorted(holdout),"test_used":False,"excluded_source_ids":excluded,"unique_prompts":len(pool),"unique_databases":len(dbs),"split_counts":dict(Counter(splits.values())),"reviewer":"assistant，沿用问句SQL对齐审阅并追加排除；非独立人工认证","scope":"已审计派生训练题上的小规模种子集，不代表原始全部训练分布"})
    for k,seed in enumerate([43,44,45],1):
        cfg=read(ROOT/"configs/cspider/audited_replay/before_training/validation/inference.json")
        cfg.update(adapter_path=str(FROZEN),data_file=str(OUT/"reference.jsonl"),do_sample=True,temperature=0.7,top_p=0.9,top_k=50,seed=seed,gpu_index=1 if k!=2 else 0,batch_size=32,run_kind="preference_candidate_sampling")
        save(ROOT/f"configs/cspider/dpo_preparation/candidates/sample_{k}/inference.json",cfg)
    return manifest

def prepare_training_configs():
    import yaml
    frozen=read(REPORT/"frozen_sft/summary.json")
    for label,stage,dataset in [("chosen_sft","sft","sql_chosen_train"),("dpo","dpo","sql_preference_train")]:
        cfg={"model_name_or_path":"/data/qwen-project/models/Qwen3-4B-Instruct-2507","adapter_name_or_path":str(FROZEN),"trust_remote_code":False,"flash_attn":"disabled","stage":stage,"do_train":True,"finetuning_type":"lora","create_new_adapter":False,"lora_target":"all","lora_rank":8,"lora_alpha":16,"lora_dropout":0.0,"dataset_dir":str(OUT),"dataset":dataset,"template":"qwen3_nothink","cutoff_len":3072,"packing":False,"preprocessing_num_workers":1,"dataloader_num_workers":0,"per_device_train_batch_size":4,"gradient_accumulation_steps":4,"max_steps":8,"learning_rate":5e-6,"lr_scheduler_type":"cosine","warmup_ratio":0.1,"max_grad_norm":1.0,"fp16":True,"bf16":False,"gradient_checkpointing":True,"optim":"adamw_torch","seed":42,"output_dir":str(DATA/f"outputs/cspider/preference_pilot/{label}/adapter"),"logging_steps":1,"save_strategy":"no","save_only_model":True,"load_best_model_at_end":False,"report_to":"none","overwrite_output_dir":False,"plot_loss":True}
        if stage=="sft":cfg["train_on_prompt"]=False
        else:cfg.update(ref_model=cfg["model_name_or_path"],ref_model_adapters=str(FROZEN),pref_beta=0.1,pref_loss="sigmoid",pref_ftx=0.0)
        folder=ROOT/f"configs/cspider/dpo_preparation/{label}";folder.mkdir(parents=True,exist_ok=True)
        (folder/"train.yaml").write_text("# DPO前准备：8步流程小实验配置，尚未启动训练；正式预算另行固定。\n"+yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
        save(folder/"source_conditions.json",{"frozen_adapter_sha256":frozen["adapter_sha256"],"matched_chosen_repetition":True,"effective_batch":16,"max_steps":8,"status":"prepared_not_trained","batch_policy":"优先4，实际OOM后2/1并增大梯度累积保持16","compute_budget_equal":False})
        inference=read(ROOT/"configs/cspider/audited_replay/before_training/validation/inference.json")
        inference.update(adapter_path=cfg["output_dir"],run_kind="preference_pilot_"+label)
        save(folder/"inference.json",inference)
    cfg=read(ROOT/"configs/cspider/audited_replay/before_training/validation/inference.json");cfg.update(adapter_path=str(FROZEN),run_kind="frozen_sft_reference")
    save(ROOT/"configs/cspider/dpo_preparation/frozen_sft/inference.json",cfg)


def build():
    pool=rows(OUT/"reference.jsonl");split=read(OUT/"split_manifest.json")["assignments"]
    reviews_path=ROOT/"preprocessing/sql_preference_reviews.json"
    review_file=read(reviews_path) if reviews_path.exists() else {}
    reviews={r["candidate_key"]:r for r in review_file.get("records",[])}
    quarantine=review_file.get("quarantined_prompts",{})
    if review_file:assert review_file["candidate_pool_sha256"]==sha(OUT/"reference.jsonl")
    all_candidates=[]
    for k in [1,2,3]:
        path=DATA/f"evaluations/cspider/dpo_preparation/candidates/sample_{k}"
        assert read(path/"run_config.json")["completed"]
        for p in rows(path/"predictions.jsonl"):all_candidates.append(p|{"candidate_run":str(path),"candidate_source":"frozen_sft_sampled"})
    old=DATA/"evaluations/cspider/audited_replay/before_training/cleaned_packet"
    for p in rows(old/"predictions.jsonl"):all_candidates.append(p|{"candidate_run":str(old),"candidate_source":"source_sft_greedy_historical"})
    lookup={r["id"]:r for r in pool};audits=[];accepted=[];seen=set();perprompt=Counter()
    for c in all_candidates:
        if c["id"] not in lookup:continue
        r=lookup[c["id"]];sql,_=extract_sql(c["prediction"])
        try:
            normalized=sqlglot.parse_one(sql,read="sqlite").sql(dialect="sqlite",normalize=True)
        except Exception:
            normalized=sql
        # 规范化标识符用于去重，保留字符串常量大小写，不改写训练响应。
        key=(r["id"],normalized)
        if key in seen:continue
        seen.add(key)
        db=DATA/"datasets/raw/cspider/full_CSpider/CSpider/database"/r["db_id"]/(r["db_id"]+".sqlite")
        gold=execute_sql(db,r["output"],timeout=10);pred=execute_sql(db,sql,timeout=10)
        note={"id":r["id"],"source_id":r["source_id"],"db_id":r["db_id"],"question":r["input"].split("问题：")[-1].strip(),"chosen":r["output"],"candidate":sql,"candidate_run":c["candidate_run"],"candidate_source":c["candidate_source"],"gold_status":gold["status"],"prediction_status":pred["status"],"prediction_error":pred.get("error"),"split":split[r["id"]]}
        if r["id"] in quarantine:
            decision="exclude_question_reference_semantic_risk";note["review_note"]=quarantine[r["id"]]
        elif c["finish_reason"]!="eos":decision="exclude_truncated"
        elif gold["status"]!="ok" or not gold["rows"]:decision="exclude_reference_failed_or_empty"
        elif pred["status"]=="ok":decision="exclude_execution_equal_not_semantic_proof" if results_equal(gold,pred) else "pending_semantic_review"
        elif pred["status"]=="error" and any(x in pred.get("error","").lower() for x in ["no such column", "no such table", "ambiguous column name", "syntax error", "misuse of aggregate", "wrong number of arguments"]):decision="accept_definite_execution_error"
        else:decision="pending_error_review"
        note["candidate_key"]=hashlib.sha256((r["id"]+"\n"+sql).encode()).hexdigest()
        review=reviews.get(note["candidate_key"])
        if decision=="pending_semantic_review" and review is not None:
            note["review_note"]=review["reason"]
            decision=review["decision"]
        note["decision"]=decision
        if decision.startswith("accept"):
            if perprompt[r["id"]]>=2:note["decision"]="exclude_per_prompt_cap"
            else:
                perprompt[r["id"]]+=1
                accepted.append({"id":r["id"]+f"_pair_{perprompt[r['id']]}","prompt_id":r["id"],"source_id":r["source_id"],"db_id":r["db_id"],"system":r["instruction"],"instruction":r["input"],"input":"","chosen":r["output"],"rejected":sql,"split":split[r["id"]],"preference_reason":note.get("review_note","chosen为已审阅派生问题的参考SQL且非空可执行；rejected有确定执行错误；不以EX0或EM0直接标负。"),"decision":decision,"candidate_run":c["candidate_run"]})
        audits.append(note)
    jsonl(OUT/"candidate_audit.jsonl",audits);jsonl(OUT/"pairs.jsonl",accepted)
    registry={}
    for group in ["train","validation"]:
        rs=[r for r in accepted if r["split"]==group]
        (OUT/f"{group}_preference.json").write_text(json.dumps([{k:r[k] for k in ["system","instruction","input","chosen","rejected"]} for r in rs],ensure_ascii=False,indent=2)+"\n")
        (OUT/f"{group}_chosen_sft.json").write_text(json.dumps([{"system":r["system"],"instruction":r["instruction"],"input":"","output":r["chosen"]} for r in rs],ensure_ascii=False,indent=2)+"\n")
        cols={"system":"system","prompt":"instruction","query":"input"}
        registry[f"sql_preference_{group}"]={"file_name":f"{group}_preference.json","formatting":"alpaca","ranking":True,"columns":cols|{"chosen":"chosen","rejected":"rejected"}}
        registry[f"sql_chosen_{group}"]={"file_name":f"{group}_chosen_sft.json","formatting":"alpaca","columns":cols|{"response":"output"}}
    save(OUT/"dataset_info.json",registry)
    summary={"unique_source_prompts":len(pool),"unique_candidate_responses":len(audits),"decisions":dict(Counter(r["decision"] for r in audits)),"accepted_pairs":len(accepted),"unique_pair_prompts":len({r["prompt_id"] for r in accepted}),"pair_split_counts":dict(Counter(r["split"] for r in accepted)),"pair_question_counts":{g:len({r["prompt_id"] for r in accepted if r["split"]==g}) for g in ["train","validation"]},"files_sha256":{p.name:sha(p) for p in OUT.glob('*.json*')},"test_used":False,"quality_limit":"正例为助手审阅的SQL对齐派生题，并非独立人工认证；负例包括确定执行错误及逐条记录理由的语义错误，待复核项不入训练。种子规模不足以代表完整分布。","additional_quarantined_prompts":quarantine,"accepted_pair_types":dict(Counter(r["decision"] for r in accepted)),"status":"pilot_built_not_formal_training"}
    save(REPORT/"preference_data/summary.json",summary)
    prepare_training_configs()
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","build"]);a=p.parse_args()
    print(json.dumps(prepare() if a.stage=="prepare" else build(),ensure_ascii=False))
