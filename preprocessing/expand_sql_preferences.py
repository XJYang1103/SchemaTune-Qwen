"""扩大训练来源SQL偏好候选，保守筛选银标偏好；不读取测试答案。"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import sqlglot
from sqlglot import exp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save
from evaluation.evaluate_sql import execute_sql,results_equal,extract_sql
DATA=Path("/data/SchemaTune-Qwen");OUT=DATA/"datasets/processed/cspider_preferences/expanded";REPORT=ROOT/"experiments/cspider/preference_expansion"
FROZEN=DATA/"frozen/cspider/sft_reference/adapter"

def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def jsonl(p,rs):p.parent.mkdir(parents=True,exist_ok=True);p.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rs))
def canonical(sql,schema):
    tree=sqlglot.parse_one(sql,read="sqlite")
    # 仅对无子查询的SELECT归一化表别名与可唯一定位的列；不交换JOIN、条件或结果列。
    if isinstance(tree,exp.Select) and len(list(tree.find_all(exp.Select)))==1:
        tables=list(tree.find_all(exp.Table));mapping={};table_columns={}
        for i,t in enumerate(tables):
            if t.name.lower() not in schema:return tree.sql(dialect="sqlite",normalize=True)
            alias=t.alias_or_name.lower();mapping[alias]=f"pref_table_{i}";table_columns[alias]=schema[t.name.lower()]
        for c in tree.find_all(exp.Column):
            if c.table:
                if c.table.lower() not in mapping:return sqlglot.parse_one(sql,read="sqlite").sql(dialect="sqlite",normalize=True)
                c.set("table",exp.to_identifier(mapping[c.table.lower()]))
            elif not c.is_star:
                matches=[a for a,cols in table_columns.items() if c.name.lower() in cols]
                if len(matches)!=1:return sqlglot.parse_one(sql,read="sqlite").sql(dialect="sqlite",normalize=True)
                c.set("table",exp.to_identifier(mapping[matches[0]]))
        for t in tables:t.set("alias",exp.TableAlias(this=exp.to_identifier(mapping[t.alias_or_name.lower()])))
    return tree.sql(dialect="sqlite",normalize=True)

def risk_flags(r):
    q=r["input"].split("问题：")[-1].strip();sql=r["output"];upper=sql.upper();flags=[]
    if re.search(r"\bEXCEPT\b|\bNOT\s+IN\b",upper):flags.append("set_difference_or_null_semantics_requires_review")
    qnums=set(re.findall(r"(?<![A-Za-z_])\d+(?:\.\d+)?",q));snums=set(re.findall(r"(?<![A-Za-z_])\d+(?:\.\d+)?",sql))
    if qnums-snums:flags.append("question_numbers_absent_in_sql")
    for word,expected,other in [("身高","height","weight"),("体重","weight","height"),("年龄","age","height")]:
        if word in q and expected not in sql.lower() and other in sql.lower():flags.append("question_column_hint_conflict")
    if re.search(r"最[高多大长]",q) and "ORDER BY" in upper and "LIMIT 1" in upper and "DESC" not in upper and "MAX(" not in upper:flags.append("maximum_question_ascending_sql")
    if "AllergyType" in r["input"] and "过敏类型" in q:flags.append("allergen_vs_category_ambiguity")
    try:
        tree=sqlglot.parse_one(sql,read="sqlite")
        # GROUP BY时裸列未在分组键中，存在SQLite任意取值风险，先交复核。
        for select in tree.find_all(exp.Select):
            if not select.args.get("group"):continue
            groups={c.sql(normalize=True) for c in select.args["group"].expressions}
            for item in select.expressions:
                v=item.this if isinstance(item,exp.Alias) else item
                if isinstance(v,exp.Column) and v.sql(normalize=True) not in groups:flags.append("bare_grouped_column_requires_review")
    except Exception:flags.append("reference_parse_error")
    return sorted(set(flags))

def export_training_files(directory,pairs):
    registry={}
    for group in ["train","validation"]:
        rs=[r for r in pairs if r["split"]==group]
        save(directory/f"{group}_preference.json",[{k:r[k] for k in ["system","instruction","input","chosen","rejected"]} for r in rs])
        save(directory/f"{group}_chosen_sft.json",[{"system":r["system"],"instruction":r["instruction"],"input":"","output":r["chosen"]} for r in rs])
        cols={"system":"system","prompt":"instruction","query":"input"}
        registry[f"sql_preference_{group}"]={"file_name":f"{group}_preference.json","formatting":"alpaca","ranking":True,"columns":cols|{"chosen":"chosen","rejected":"rejected"}}
        registry[f"sql_chosen_{group}"]={"file_name":f"{group}_chosen_sft.json","formatting":"alpaca","columns":cols|{"response":"output"}}
    save(directory/"dataset_info.json",registry)

def prepare():
    if OUT.exists():raise RuntimeError("扩充目录已存在，拒绝覆盖")
    source=DATA/"datasets/processed/cspider_reference_checked/training/train_sft.jsonl"
    raw=rows(source);audited=read(ROOT/"preprocessing/training_failure_reviews.json");known={r["id"] for r in audited["records"]}
    blocked=[];eligible=[]
    for r in raw:
        flags=risk_flags(r)
        if r["id"] in known:flags.append("previously_audited_seed_or_risk")
        if flags:blocked.append({"id":r["id"],"db_id":r["db_id"],"flags":flags})
        else:eligible.append(r)
    rng=random.Random(20261203);groups=defaultdict(list)
    for r in eligible:groups[(r["db_id"],bool(re.search(r"\bJOIN\b",r["output"],re.I)),bool(re.search(r"\bWHERE\b",r["output"],re.I)),bool(re.search(r"\bGROUP\s+BY\b",r["output"],re.I)))].append(r)
    selected=[];seen=set()
    for key in sorted(groups):
        r=rng.choice(groups[key]);selected.append(r);seen.add(r["id"])
    rest=[r for r in eligible if r["id"] not in seen];rng.shuffle(rest);selected.extend(rest[:max(0,2000-len(selected))]);selected=selected[:2000]
    # 先处理短输入，提高batch32吞吐；最长题保留并允许自动OOM回退。
    selected.sort(key=lambda r:(len(r["input"]),r["id"]))
    dbs=sorted({r["db_id"] for r in selected});rng.shuffle(dbs);holdout=set(dbs[:max(1,len(dbs)//5)])
    assignment={r["id"]:"validation" if r["db_id"] in holdout else "train" for r in selected}
    # 仅核对原项目验证库隔离；不加载测试样本或答案。
    validation=rows(DATA/"datasets/processed/cspider_reference_checked/validation/reference.jsonl")
    assert not {r["db_id"] for r in selected}&{r["db_id"] for r in validation}
    jsonl(OUT/"reference.jsonl",selected);jsonl(OUT/"excluded_references.jsonl",blocked)
    frozen=read(ROOT/"experiments/cspider/dpo_preparation/frozen_sft/summary.json")
    for name,h in frozen["adapter_sha256"].items():assert sha(FROZEN/name)==h
    manifest={"source":str(source),"source_sha256":sha(source),"pool_sha256":sha(OUT/"reference.jsonl"),"source_rows":len(raw),"eligible_before_sampling":len(eligible),"selected_questions":len(selected),"selected_databases":len(dbs),"strata":len(groups),"split_counts":dict(Counter(assignment.values())),"assignments":assignment,"holdout_db_ids":sorted(holdout),"seed":20261203,"test_used":False,"reference_policy":"自动风险筛选并非语义正确证明；最终为模型/参考保守结构一致与执行核对的银标候选，还需抽样审核。","adapter_sha256":frozen["adapter_sha256"]}
    save(OUT/"manifest.json",manifest);save(REPORT/"data/summary.json",{k:v for k,v in manifest.items() if k!="assignments"})
    for k,(seed,gpu) in enumerate([(101,0),(102,1)],1):
        cfg=read(ROOT/"configs/cspider/dpo_preparation/frozen_sft/inference.json")
        cfg.update(adapter_path=str(FROZEN),data_file=str(OUT/"reference.jsonl"),gpu_index=gpu,batch_size=32,do_sample=True,temperature=0.7,top_p=0.9,top_k=50,seed=seed,run_kind="preference_expansion_sampling")
        save(ROOT/f"configs/cspider/preference_expansion/sample_{k}/inference.json",cfg)
    return {k:v for k,v in manifest.items() if k!="assignments"}

def build():
    pool=rows(OUT/"reference.jsonl");manifest=read(OUT/"manifest.json");assert sha(OUT/"reference.jsonl")==manifest["pool_sha256"]
    schemas={}
    for s in read(DATA/"datasets/raw/cspider/full_CSpider/CSpider/tables.json"):
        tables={name.lower():set() for name in s["table_names_original"]}
        for t,c in s["column_names_original"]:
            if t>=0:tables[s["table_names_original"][t].lower()].add(c.lower())
        schemas[s["db_id"]]=tables
    candidates=defaultdict(list)
    for k in [1,2]:
        out=DATA/f"evaluations/cspider/preference_expansion/sample_{k}";m=read(out/"run_config.json");assert m["completed"] and m["input_sha256"]==manifest["pool_sha256"]
        for c in rows(out/"predictions.jsonl"):candidates[c["id"]].append(c|{"candidate_run":str(out)})
    old=DATA/"evaluations/cspider/candidate_diagnostics/best_subset_ex/training_sample"
    lookup={r["id"]:r for r in pool}
    historical_gold={r["id"]:r for r in rows(old/"evaluation_gold.jsonl")}
    for c in rows(old/"predictions.jsonl"):
        r=lookup.get(c["id"]);previous=historical_gold.get(c["id"])
        if r and previous and all(r[k]==previous[k] for k in ["instruction","input","output"]):candidates[c["id"]].append(c|{"candidate_run":str(old),"historical":True})
    reviewpath=ROOT/"preprocessing/expanded_preference_reviews.json";reviews=read(reviewpath) if reviewpath.exists() else {};manual={r["candidate_key"]:r for r in reviews.get("records",[])};quarantine=reviews.get("quarantined_prompts",{})
    audit=[];pairs=[];counts=Counter();pending=[];no_chosen=[]
    for index,r in enumerate(pool):
        db=DATA/"datasets/raw/cspider/full_CSpider/CSpider/database"/r["db_id"]/(r["db_id"]+".sqlite");gold=execute_sql(db,r["output"],timeout=10)
        if gold["status"]!="ok" or not gold.get("rows"):
            counts["reference_failed_or_empty"]+=1;continue
        try:goldkey=canonical(r["output"],schemas[r["db_id"]])
        except Exception:counts["gold_canonicalization_failed"]+=1;continue
        good=[];bad=[];seen=set()
        for c in candidates[r["id"]]:
            sql,_=extract_sql(c["prediction"])
            if sql in seen:continue
            seen.add(sql);key=hashlib.sha256((r["id"]+"\n"+sql).encode()).hexdigest()
            pred=execute_sql(db,sql,timeout=10)
            try:predkey=canonical(sql,schemas[r["db_id"]])
            except Exception:predkey=None
            note={"id":r["id"],"db_id":r["db_id"],"question":r["input"].split("问题：")[-1].strip(),"reference_sql":r["output"],"candidate":sql,"candidate_key":key,"candidate_run":c["candidate_run"],"prediction_status":pred["status"],"prediction_error":pred.get("error"),"split":manifest["assignments"][r["id"]]}
            decision="pending_semantic_review"
            if r["id"] in quarantine:decision="exclude_question_risk"
            elif reviews.get("require_reference_review") and r["id"] not in reviews.get("critic_approved_prompts",[]):decision="exclude_reference_review_not_approved"
            elif c["finish_reason"]!="eos":decision="exclude_truncated"
            elif predkey==goldkey and results_equal(gold,pred):decision="chosen_model_reference_structural_and_execution_agreement";good.append((sql,c))
            elif pred["status"]=="error" and any(x in pred.get("error","").lower() for x in ["no such column","no such table","ambiguous column name","syntax error","misuse of aggregate","wrong number of arguments"]):decision="accept_execution_error_negative"
            elif pred["status"]!="ok":decision="pending_execution_failure_review"
            elif results_equal(gold,pred):decision="exclude_execution_equal_unproven_structure"
            if decision=="pending_semantic_review" and key in manual:
                decision=manual[key]["decision"];note["review_reason"]=manual[key]["reason"]
            note["decision"]=decision;audit.append(note);counts[decision]+=1
            if decision.startswith("accept"):bad.append((sql,c,note))
            elif decision.startswith("pending"):pending.append(note)
        chosen_origin_kind="model_reference_agreement"
        if not good and r["id"] in reviews.get("reference_approved_prompts",[]) and reviews.get("require_reference_review") and r["id"] in reviews.get("critic_approved_prompts",[]):
            good=[(r["output"],{"candidate_run":"assistant_reviewed_reference_with_local_critic"})];chosen_origin_kind="reviewed_reference"
        if good:
            bad.sort(key=lambda item:0 if "semantic" in item[2]["decision"] else 1)
            for n,(sql,c,note) in enumerate(bad[:2],1):
                chosen,chosen_origin=good[0]
                pairs.append({"id":r["id"]+f"_pair_{n}","prompt_id":r["id"],"db_id":r["db_id"],"system":r["instruction"],"instruction":r["input"],"input":"","chosen":chosen,"rejected":sql,"split":manifest["assignments"][r["id"]],"quality_tier":"silver_"+chosen_origin_kind,"negative_kind":note["decision"],"reason":note.get("review_reason",note.get("prediction_error")),"chosen_run":chosen_origin["candidate_run"],"rejected_run":c["candidate_run"]})
        elif bad:no_chosen.append({"id":r["id"],"db_id":r["db_id"],"question":r["input"].split("问题：")[-1].strip(),"reference_sql":r["output"],"reason":"存在负例但没有通过结构与执行双核对的模型生成正例，暂不使用"})
        if (index+1)%100==0:print(f"候选核对{index+1}/{len(pool)}，偏好对{len(pairs)}",flush=True)
    jsonl(OUT/"candidate_audit.jsonl",audit);jsonl(OUT/"semantic_review_queue.jsonl",pending);jsonl(OUT/"no_supported_chosen.jsonl",no_chosen);jsonl(OUT/"pairs.jsonl",pairs)
    # 预导出银标文件，正式训练就绪由抽样审核结果决定，调度不自动启动训练。
    export_training_files(OUT,pairs)
    summary={"status":"expanded_silver_candidates_pending_sample_audit","source_questions":len(pool),"source_databases":len({r["db_id"] for r in pool}),"candidate_decisions":dict(counts),"pairs":len(pairs),"unique_pair_questions":len({r["prompt_id"] for r in pairs}),"pair_databases":len({r["db_id"] for r in pairs}),"pair_split_counts":dict(Counter(r["split"] for r in pairs)),"negative_types":dict(Counter(r["negative_kind"] for r in pairs)),"chosen_origins":dict(Counter(r["quality_tier"] for r in pairs)),"semantic_review_queue":len(pending),"questions_with_negative_without_chosen":len(no_chosen),"test_used":False,"training_started":False,"quality_limit":"自动参考风险过滤、模型与参考保守结构/执行一致不能证明问题语义绝对正确。银标仍需抽样审阅；不把所有EX0当负例。","file_sha256":{p.name:sha(p) for p in OUT.glob('*.json*')}}
    save(REPORT/"preference_data/summary.json",summary)
    if pairs:
        sample=sorted(pairs,key=lambda r:hashlib.sha256((r["id"]+"audit").encode()).hexdigest())[:50]
        jsonl(OUT/"sample_review.jsonl",sample)
    return summary

def finalize():
    review=read(REPORT/"audit/final_pairs.json");assert review["pairs_sha256"]==sha(OUT/"pairs.jsonl")
    expanded=rows(OUT/"pairs.jsonl");assert {r["id"] for r in expanded}=={r["id"] for r in review["records"]}
    directory=DATA/"datasets/processed/cspider_preferences/reviewed_v1"
    if directory.exists():raise RuntimeError("最终数据版本已存在，拒绝覆盖")
    pilot=DATA/"datasets/processed/cspider_preferences/pilot/pairs.jsonl";seed=rows(pilot)
    holdout=set(read(OUT/"manifest.json")["holdout_db_ids"])
    combined=[];seen=set()
    for cohort,rs in [("audited_rephrased_seed",seed),("expanded_original_questions",expanded)]:
        for old in rs:
            r=dict(old);key=(r["db_id"],r["instruction"],r["chosen"],r["rejected"])
            if key in seen:continue
            seen.add(key);r.update(source_cohort=cohort,previous_split=r["split"],split="validation" if r["db_id"] in holdout else "train")
            if "negative_kind" not in r:r["negative_kind"]=r["decision"]
            r.setdefault("quality_tier","assistant_reviewed_rephrased_seed")
            combined.append(r)
    assert {r["db_id"] for r in combined if r["split"]=="train"}.isdisjoint({r["db_id"] for r in combined if r["split"]=="validation"})
    assert len({r["id"] for r in combined})==len(combined)
    jsonl(directory/"pairs.jsonl",combined);export_training_files(directory,combined)
    manifest={"version":"reviewed_v1","pairs":len(combined),"unique_prompt_ids":len({r["prompt_id"] for r in combined}),"unique_prompt_texts":len({(r["db_id"],r["instruction"]) for r in combined}),"databases":len({r["db_id"] for r in combined}),"split_counts":dict(Counter(r["split"] for r in combined)),"split_question_counts":{g:len({r["prompt_id"] for r in combined if r["split"]==g}) for g in ["train","validation"]},"cohorts":dict(Counter(r["source_cohort"] for r in combined)),"chosen_origins":dict(Counter(r["quality_tier"] for r in combined)),"negative_types":dict(Counter(r["negative_kind"] for r in combined)),"holdout_db_ids":sorted(holdout),"source_hashes":{"pilot_pairs":sha(pilot),"expanded_pairs":sha(OUT/"pairs.jsonl"),"expanded_review":sha(REPORT/"audit/final_pairs.json")},"test_used":False,"training_started":False,"formal_scale_target_met":False,"split_note":"统一使用扩充阶段预先固定的训练来源数据库划分。旧pilot的训练/留出重新按此规则归属；旧7题分数不是本版本验证结果。原项目1034题验证与测试不变。","quality_limit":"来自助手审阅和程序/本地模型辅助过滤的银标，不是独立人工金标；104对不能冒充千对正式数据。","files_sha256":{p.name:sha(p) for p in directory.glob('*.json*')}}
    save(directory/"manifest.json",manifest);save(REPORT/"reviewed_dataset/summary.json",manifest)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","build","finalize"]);a=p.parse_args();print(json.dumps(prepare() if a.stage=="prepare" else (build() if a.stage=="build" else finalize()),ensure_ascii=False))
