"""用训练样本审计构造等量回放对照；不修改原始数据、不读取验证或测试答案构造训练。"""
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
DATA=Path("/data/SchemaTune-Qwen")
REPORT=ROOT/"experiments/cspider/audited_replay"
SAMPLE=DATA/"datasets/processed/cspider_audited_replay"
sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save


def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def flags(sql):return tuple(bool(re.search(r"\b"+w+r"\b",sql,re.I)) for w in ["WHERE","JOIN","GROUP BY"])
def jsonl(path,rs):path.parent.mkdir(parents=True,exist_ok=True);path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rs))
def alpaca(rs):return [{"system":r["instruction"],"instruction":r["input"],"input":"","output":r["output"]} for r in rs]


def prepare():
    if SAMPLE.exists():raise RuntimeError("回放实验数据目录已存在，拒绝覆盖")
    source=DATA/"datasets/processed/cspider_reference_checked/training/train_sft.jsonl"
    original=rows(source);byid={r["id"]:r for r in original}
    review_path=ROOT/"preprocessing/training_failure_reviews.json";audit=read(review_path)
    assert sha(Path(audit["source_file"]))==audit["source_sha256"]
    reviewed={r["id"] for r in audit["records"]};rng=random.Random(20261201)
    cleaned=[]
    for review in audit["records"]:
        if review["review_outcome"]!="question_rephrased_to_match_sql":continue
        old=byid[review["id"]]
        assert old["output"]==review["gold_sql"] and old["reference_quality"]["execution_eligible"]
        prefix,sep,question=old["input"].partition("\n\n问题：\n");assert sep and question==review["original_question"]
        new=old|{"id":old["id"]+"_clarified","source_id":old["id"],"input":prefix+sep+review["revised_question"]}
        cleaned.append(new)
    assert len(cleaned)==90
    pool=[r for r in original if r["id"] not in reviewed]
    # 两组共享相同背景，覆盖全部训练数据库，并保留真实最长输入。
    common=[];seen=set()
    for db in sorted({r["db_id"] for r in pool}):
        candidates=[r for r in pool if r["db_id"]==db];row=rng.choice(candidates);common.append(row);seen.add(row["id"])
    longest=max(pool,key=lambda r:len(r["input"]))
    if longest["id"] not in seen:common.append(longest);seen.add(longest["id"])
    candidates=[r for r in pool if r["id"] not in seen];rng.shuffle(candidates)
    common.extend(candidates[:768-len(common)]);seen={r["id"] for r in common}
    controls=[];remaining=[r for r in pool if r["id"] not in seen]
    # 为每个核查例匹配结构相同、输入长度接近的普通训练例，减少长度/结构差异。
    for target in cleaned:
        candidates=[r for r in remaining if flags(r["output"])==flags(target["output"])]
        if not candidates:raise RuntimeError("无法匹配结构控制例")
        rng.shuffle(candidates);chosen=min(candidates,key=lambda r:abs(len(r["input"])-len(target["input"])))
        controls.append(chosen);remaining=[r for r in remaining if r["id"]!=chosen["id"]]
    jsonl(SAMPLE/"common/reference.jsonl",common)
    jsonl(SAMPLE/"cleaned_packet/reference.jsonl",cleaned)
    jsonl(SAMPLE/"control_packet/reference.jsonl",controls)
    start_config=read(ROOT/"configs/cspider/sft_learning_rate_2e_minus5/inference.json")
    start_checkpoint=DATA/"outputs/cspider/sft_learning_rate_2e_minus5/adapter/checkpoint-984"
    cfgs={}
    for label,rs,gpu in [("cleaned_packet",cleaned,0),("control_packet",controls,1)]:
        cfg=start_config|{"adapter_path":str(start_checkpoint),"data_file":str(SAMPLE/label/"reference.jsonl"),"batch_size":32,"gpu_index":gpu,"run_kind":"audited_replay_precheck_"+label}
        path=ROOT/"configs/cspider/audited_replay/before_training"/label/"inference.json";save(path,cfg);cfgs[label]=str(path)
    cfg=start_config|{"adapter_path":str(start_checkpoint),"batch_size":32,"gpu_index":0,"run_kind":"audited_replay_initial_validation"}
    path=ROOT/"configs/cspider/audited_replay/before_training/validation/inference.json";save(path,cfg);cfgs["validation"]=str(path)
    manifest={"status":"precheck_prepared","source":str(source),"source_sha256":sha(source),"review_sha256":sha(review_path),"audited_rows":163,"clarified_rows":90,"quarantined_rows":73,"common_rows":768,"common_databases":len({r["db_id"] for r in common}),"packet_rows":90,"packet_strata_control_match":all(flags(a["output"])==flags(b["output"]) for a,b in zip(cleaned,controls)),"seed":20261201,"initial_checkpoint":str(start_checkpoint),"configs":cfgs,"test_set_used":False,"all_163_excluded_from_common_and_control":True,"notes":"90条为助手语义审阅后的派生问句，原SQL不变；未宣称独立人工认证。73条未充分核查项隔离，不自动重标。目标策略同时包含问句澄清与困难例回放，不能单独归因于其中一项。"}
    save(SAMPLE/"manifest.json",manifest);save(REPORT/"data/summary.json",manifest)
    return manifest


def build_training():
    from transformers import AutoTokenizer
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    manifest=read(SAMPLE/"manifest.json");common=rows(SAMPLE/"common/reference.jsonl");clean=rows(SAMPLE/"cleaned_packet/reference.jsonl");control=rows(SAMPLE/"control_packet/reference.jsonl")
    pre=DATA/"evaluations/cspider/audited_replay/before_training/cleaned_packet/metrics_timeout10/details.jsonl"
    scores={r["id"]:r for r in rows(pre)}
    # 每个派生例至少出现一次，剩余名额优先回放澄清后仍失败的训练题；仅用训练诊断评分。
    excluded={"cspider_train_06237"}
    counts=[0 if r["source_id"] in excluded else 1 for r in clean];rng=random.Random(20261202)
    for _ in range(256-sum(counts)):
        ix=rng.choices(range(len(clean)),weights=[0 if r["source_id"] in excluded else (3 if not scores[r["id"]]["execution_match"] else 1) for r in clean])[0];counts[ix]+=1
    tokenizer=AutoTokenizer.from_pretrained("/data/qwen-project/models/Qwen3-4B-Instruct-2507",local_files_only=True)
    template=get_template_and_fix_tokenizer(tokenizer,DataArguments(template="qwen3_nothink"))
    total={};mappings=[]
    for i,(a,b,c) in enumerate(zip(clean,control,counts)):mappings.append({"cleaned_id":a["id"],"source_id":a["source_id"],"control_id":b["id"],"replays":c,"cleaned_precheck_ex":scores[a["id"]]["execution_match"]})
    for label,packet in [("uniform_replay",control),("audited_replay",clean)]:
        expanded=[r for r,n in zip(packet,counts) for _ in range(n)]
        training=common+expanded;assert len(training)==1024
        target=SAMPLE/label;jsonl(target/"reference.jsonl",training);save(target/"train_alpaca.json",alpaca(training))
        registry={"cspider_replay":{"file_name":"train_alpaca.json","formatting":"alpaca","columns":{"system":"system","prompt":"instruction","query":"input","response":"output"}},"cspider_validation_checked":{"file_name":"/data/SchemaTune-Qwen/datasets/processed/cspider_reference_checked/validation/eval_alpaca.json","formatting":"alpaca","columns":{"system":"system","prompt":"instruction","query":"input","response":"output"}}};save(target/"dataset_info.json",registry)
        lengths=[]
        for r in training:
            prompt,answer=template.encode_oneturn(tokenizer,[{"role":"user","content":r["input"]},{"role":"assistant","content":r["output"]}],system=r["instruction"])
            lengths.append(len(prompt)+len(answer)+int(template.efficient_eos))
        assert max(lengths)<=3072
        total[label]={"rows":1024,"unique_ids":len({r["id"] for r in training}),"databases":len({r["db_id"] for r in training}),"max_tokens":max(lengths),"mean_tokens":sum(lengths)/len(lengths),"total_tokens_per_pass":sum(lengths),"train_file_sha256":sha(target/"train_alpaca.json"),"replay_distribution":counts}
    result={"groups":total,"paired_packet":mappings,"source":manifest,"training_only_hard_mining":True,"same_examples_and_replay_counts":True,"additional_quarantine_source_ids":sorted(excluded),"audit_revision":2,"same_token_budget":False,"note":"两组同1024条，唯一ID数量见groups、相同复制次数，共享768条背景；数据库覆盖见groups，匹配SQL关键词结构及近似长度，但总token不完全相同。"}
    save(REPORT/"data/training_manifest.json",result)
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--build-training",action="store_true");args=parser.parse_args()
    result=build_training() if args.build_training else prepare()
    print(json.dumps((result["groups"] if "groups" in result else {k:result[k] for k in ["audited_rows","clarified_rows","quarantined_rows"]}),ensure_ascii=False),flush=True)
