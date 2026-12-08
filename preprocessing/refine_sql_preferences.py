"""依据逐项语义审阅、执行与去重构建有限规模高可信偏好，不读取测试答案。"""
from collections import Counter,defaultdict
from itertools import permutations
import hashlib
import json
from pathlib import Path
import random
import sys
import sqlglot
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from preprocessing.expand_sql_preferences import export_training_files
from evaluation.evaluate_sql import execute_sql,results_equal
from training.run_parameter_experiments import save
DATA=Path("/data/SchemaTune-Qwen")
BASE=DATA/"datasets/processed/cspider_preferences"
OUT=BASE/"quality_reviewed_v1"
REPORT=ROOT/"experiments/cspider/preference_quality"
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def jsonl(p,rs):p.parent.mkdir(parents=True,exist_ok=True);p.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rs))
def permutation_equal(a,b):
    if a["status"]!="ok" or b["status"]!="ok" or len(a["rows"])!=len(b["rows"]):return False
    if not a["rows"] or not b["rows"]:return False
    width=len(a["rows"][0])
    if width!=len(b["rows"][0]) or width>5:return False
    target=Counter(tuple(x) for x in a["rows"])
    return any(Counter(tuple(x[i] for i in order) for x in b["rows"])==target for order in permutations(range(width)))
def main():
    if OUT.exists():raise RuntimeError("新数据版本已存在，拒绝覆盖")
    source=BASE/"mixed_semantic_v1/pairs.jsonl";rs=rows(source)
    review_paths=[ROOT/"preprocessing/preference_quality_reviews.json",ROOT/"preprocessing/constructed_preference_quality_reviews.json"]
    reviews={}
    for path in review_paths:
        for r in read(path)["records"]:
            assert r["id"] not in reviews
            reviews[r["id"]]=r
    blocked_prompts={r["prompt_id"] for r in reviews.values() if r["decision"]=="exclude"}
    audit=[];eligible=[];format_changes=[]
    for r in rs:
        rev=reviews.get(r["id"])
        reason=None
        if not rev:reason="not_in_fully_reviewed_candidate_families"
        elif rev["decision"]!="retain":reason="semantic_review_excluded: "+rev["reason"]
        elif r["prompt_id"] in blocked_prompts:reason="same_prompt_has_chosen_semantic_risk"
        if reason:audit.append({"id":r["id"],"decision":"exclude","reason":reason});continue
        db=DATA/"datasets/raw/cspider/full_CSpider/CSpider/database"/r["db_id"]/(r["db_id"]+".sqlite")
        original_pair=r
        if r["negative_origin"]!="model_observed_reviewed" and r["negative_kind"]=="wrong_existing_projection":
            from sqlglot import exp
            trees=[sqlglot.parse_one(r[k],read="sqlite") for k in ["chosen","rejected"]]
            if all(len(list(t.find_all(exp.Table)))==1 and len(list(t.find_all(exp.Select)))==1 for t in trees):
                changed={}
                for key,tree in zip(["chosen","rejected"],trees):
                    for col in tree.find_all(exp.Column):col.set("table",None)
                    changed[key]=tree.sql(dialect="sqlite")
                r=r|changed
                for key in ["chosen","rejected"]:
                    before=execute_sql(db,original_pair[key],timeout=10);after=execute_sql(db,r[key],timeout=10)
                    assert before["status"]==after["status"]=="ok" and results_equal(before,after),(r["id"],key)
                format_changes.append({"id":r["id"],"before":{k:original_pair[k] for k in ["chosen","rejected"]},"after":changed,"rule":"双方简单单表查询统一移除表限定符，执行结果不变"})
                r=r|{"pre_format_chosen":original_pair["chosen"],"pre_format_rejected":original_pair["rejected"],"formatting":"both_sides_single_table_unqualified_execution_preserved"}
        a=execute_sql(db,r["chosen"],timeout=10);b=execute_sql(db,r["rejected"],timeout=10)
        if a["status"]!="ok" or not a.get("rows"):reason="chosen_execution_failed_or_empty"
        elif b["status"]=="ok" and results_equal(a,b):reason="no_execution_separation"
        elif b["status"]=="ok" and permutation_equal(a,b):reason="result_only_row_or_column_permutation"
        elif b["status"]!="ok" and (b["status"]!="error" or not any(x in b.get("error","").lower() for x in ["no such column","no such table","ambiguous column name","syntax error","misuse of aggregate","wrong number of arguments"])):reason="negative_not_definite_sql_error"
        if reason:audit.append({"id":r["id"],"decision":"exclude","reason":reason});continue
        item=r|{"quality_review_reason":rev["reason"],"quality_tier":"assistant_full_candidate_review_plus_execution","quality_version":"quality_reviewed_v1"}
        eligible.append(item)
    # 保留同一数据库划分；同题、同SQL意图的偏好不反复放大。
    natural=[r for r in eligible if r["negative_origin"]=="model_observed_reviewed"]
    synthetic=[r for r in eligible if r["negative_origin"]!="model_observed_reviewed"]
    natural.sort(key=lambda r:("execution" in r.get("negative_kind",""),r["db_id"],r["id"]))
    seen_prompt=set();seen_sql=set();selected=[]
    def unique(r):
        intent=(r["db_id"],sqlglot.parse_one(r["chosen"],read="sqlite").sql(normalize=True),sqlglot.parse_one(r["rejected"],read="sqlite").sql(normalize=True)) if r["negative_origin"]!="model_observed_reviewed" else (r["db_id"],r["chosen"].strip(),r["rejected"].strip())
        if r["prompt_id"] in seen_prompt or intent in seen_sql:
            audit.append({"id":r["id"],"decision":"exclude","reason":"duplicate_prompt_or_sql_pair"});return False
        seen_prompt.add(r["prompt_id"]);seen_sql.add(intent);return True
    for r in natural:
        if unique(r):selected.append(r)
    natural_counts=Counter(r["split"] for r in selected)
    # 构造项最多占一半；优先补JOIN与表列归属，每个库最多3个构造问题。
    rng=random.Random(20261203);rng.shuffle(synthetic)
    groups=defaultdict(list)
    for r in synthetic:groups[(r["split"],r["negative_kind"])].append(r)
    accepted_synthetic=Counter();db_counts=Counter();priority=["wrong_existing_join_key","wrong_existing_projection"]
    for split in ["train","validation"]:
        while accepted_synthetic[split]<natural_counts[split] and any(groups[(split,k)] for k in priority):
            for kind in priority:
                if accepted_synthetic[split]>=natural_counts[split]:break
                pool=groups[(split,kind)]
                while pool:
                    r=pool.pop(0)
                    if db_counts[r["db_id"]]>=3:
                        audit.append({"id":r["id"],"decision":"exclude","reason":"constructed_database_cap"});continue
                    if not unique(r):continue
                    selected.append(r);accepted_synthetic[split]+=1;db_counts[r["db_id"]]+=1;break
    selected_ids={r["id"] for r in selected}
    recorded={r["id"] for r in audit}
    for r in eligible:
        if r["id"] not in selected_ids and r["id"] not in recorded:audit.append({"id":r["id"],"decision":"exclude","reason":"origin_balance_or_priority_cap"})
    for r in selected:audit.append({"id":r["id"],"decision":"retain","reason":r["quality_review_reason"]})
    assert len(audit)==len(rs) and len({r["id"] for r in audit})==len(rs)
    train_dbs={r["db_id"] for r in selected if r["split"]=="train"};val_dbs={r["db_id"] for r in selected if r["split"]=="validation"};assert not train_dbs&val_dbs
    assert all(accepted_synthetic[s]<=natural_counts[s] for s in ["train","validation"])
    jsonl(OUT/"pairs.jsonl",selected);jsonl(OUT/"audit.jsonl",audit);jsonl(OUT/"format_changes.jsonl",format_changes);export_training_files(OUT,selected)
    summary={"status":"quality_data_ready","source":str(source),"source_sha256":sha(source),"pairs":len(selected),"unique_prompts":len({r["prompt_id"] for r in selected}),"databases":len(train_dbs|val_dbs),"splits":dict(Counter(r["split"] for r in selected)),"origins":dict(Counter(r["negative_origin"] for r in selected)),"rules":dict(Counter(r["negative_kind"] for r in selected)),"exclusions":dict(Counter(r["reason"] for r in audit if r["decision"]=="exclude")),"normalized_projection_candidate_pairs":len(format_changes),"review_files":{str(p):sha(p) for p in review_paths},"test_used":False,"independent_human_certification":False,"quality_limit":"对入选候选逐项助手审阅与执行核对，仍为银标；不同问句可能同SQL意图。与旧版本的规模、类别和训练步数同时改变，不将整体收益单独归因于标签质量。","pair_origin_counts_by_split":{s:dict(Counter(r["negative_origin"] for r in selected if r["split"]==s)) for s in ["train","validation"]}}
    summary["files_sha256"]={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}
    save(OUT/"manifest.json",summary);save(REPORT/"data/summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False))
if __name__=="__main__":main()
