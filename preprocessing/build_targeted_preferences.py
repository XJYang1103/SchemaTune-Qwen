"""面向有模型正例但缺有效负例的训练题，构造可执行的单处语义扰动。"""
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
from preprocessing.expand_sql_preferences import rows,read,jsonl,canonical,export_training_files
from evaluation.evaluate_sql import execute_sql,results_equal
from preprocessing.review_expanded_references import CALIBRATION,parse as parse_review
DATA=Path("/data/SchemaTune-Qwen");BASE=DATA/"datasets/processed/cspider_preferences";OUT=BASE/"controlled_semantic_v1";REPORT=ROOT/"experiments/cspider/targeted_preferences"

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def schema_maps():
    result={}
    for s in read(DATA/"datasets/raw/cspider/full_CSpider/CSpider/tables.json"):
        tables={t.lower():{} for t in s["table_names_original"]};pk=defaultdict(list)
        for i,((idx,col),typ) in enumerate(zip(s["column_names_original"],s["column_types"])):
            if idx<0:continue
            table=s["table_names_original"][idx].lower();tables[table][col.lower()]={"name":col,"type":typ}
            if i in s["primary_keys"]:pk[table].append(col.lower())
        fk=[]
        for left,right in s["foreign_keys"]:
            ti,ci=s["column_names_original"][left];tj,cj=s["column_names_original"][right]
            if ti>=0 and tj>=0:fk.append(((s["table_names_original"][ti].lower(),ci.lower()),(s["table_names_original"][tj].lower(),cj.lower())))
        result[s["db_id"]]={"tables":tables,"pk":dict(pk),"fk":fk}
    return result

def resolve(col,aliases,schema):
    if col.table:
        t=aliases.get(col.table.lower());return t if t and col.name.lower() in schema[t] else None
    ts=[t for t in aliases.values() if col.name.lower() in schema[t]]
    return ts[0] if len(ts)==1 else None

def propose(row,sql,meta,db):
    tree=sqlglot.parse_one(sql,read="sqlite");q=row["input"].split("问题：")[-1].strip();proposals=[]
    if not isinstance(tree,exp.Select) or len(list(tree.find_all(exp.Select)))!=1:return []
    if tree.find(exp.Window):return []
    tables=list(tree.find_all(exp.Table));schema=meta["tables"]
    if not tables or any(t.name.lower() not in schema for t in tables):return []
    aliases={t.alias_or_name.lower():t.name.lower() for t in tables}
    if len(aliases)!=len(tables):return []
    def add(kind,changed,reason):
        candidate=changed.sql(dialect="sqlite")
        if candidate!=sql and candidate not in {p[1] for p in proposals}:proposals.append((kind,candidate,reason))
    # 原始ON必须是Schema声明的外键；只改子表端点，不新增不存在的表列。
    if len({t.name.lower() for t in tables})==len(tables):
        for j,join in enumerate(tree.args.get("joins",[])):
            on=join.args.get("on")
            if not isinstance(on,exp.EQ) or not isinstance(on.this,exp.Column) or not isinstance(on.expression,exp.Column):continue
            ends=[(resolve(c,aliases,schema),c.name.lower()) for c in [on.this,on.expression]]
            for child,parent in meta["fk"]:
                if ends==[child,parent]:side="this"
                elif ends==[parent,child]:side="expression"
                else:continue
                choices=meta["pk"].get(child[0],[])
                choices=[c for c in choices if c!=child[1] and schema[child[0]][c]["type"]==schema[child[0]][child[1]]["type"]]
                for col in choices[:1]:
                    changed=tree.copy();target=changed.args["joins"][j].args["on"].args[side]
                    target.set("this",exp.to_identifier(schema[child[0]][col]["name"],quoted=True))
                    add("wrong_existing_join_key",changed,f"原ON为声明外键{child}->{parent}，仅将子表端点{child[1]}改为已存在主键{col}。")
    # 比较词和具体数字必须在中文问题中有直接锚点。
    comparisons=[(exp.GT,exp.LT,["大于","高于","多于","超过"]),(exp.LT,exp.GT,["小于","低于","少于","未满","不满"]),(exp.GTE,exp.LT,["至少","不低于","不小于","大于等于"]),(exp.LTE,exp.GT,["至多","不超过","不高于","不大于","小于等于"])]
    for typ,other,words in comparisons:
        for clause in [tree.args.get("where"),tree.args.get("having")]:
            if clause is None:continue
            for node in clause.find_all(typ):
                if not isinstance(node.expression,exp.Literal) or node.expression.is_string:continue
                val=node.expression.this
                if not any(re.search(r"(?<!不)"+re.escape(w)+r"[^0-9]{0,5}"+re.escape(val)+r"(?![0-9])",q) for w in words):continue
                changed=tree.copy()
                for target in changed.find_all(typ):
                    if target.sql()==node.sql():target.replace(other(this=target.this.copy(),expression=target.expression.copy()));break
                add("reversed_comparison",changed,f"问题比较词和数值{val}明确，保留字段及数值，仅将{typ.__name__}改为{other.__name__}。")
    funcs=list(tree.find_all(exp.AggFunc))
    if len(funcs)==1:
        node=funcs[0];new=None
        if isinstance(node,exp.Avg) and "平均" in q:new=exp.Max
        elif isinstance(node,exp.Max) and re.search("最大|最高|最长|最多",q):new=exp.Min
        elif isinstance(node,exp.Min) and re.search("最小|最低|最短|最少",q):new=exp.Max
        elif isinstance(node,exp.Sum) and re.search("总|之和|合计",q) and "平均" not in q:new=exp.Avg
        if new and isinstance(node.this,exp.Column):
            changed=tree.copy();target=list(changed.find_all(exp.AggFunc))[0];target.replace(new(this=target.this.copy()))
            add("wrong_aggregate",changed,f"问句有明确聚合措辞，仅将{type(node).__name__}替换为{new.__name__}，操作列不变。")
    order=tree.args.get("order")
    if order and order.expressions:
        ordered=order.expressions[0];desc=bool(ordered.args.get("desc"))
        explicit=(desc and bool(re.search("降序|递减",q))) or (not desc and bool(re.search("升序|递增",q)))
        extremum=tree.args.get("limit") is not None and bool(re.search("最|前[0-9一二三四五六七八九十]",q))
        if explicit or extremum:
            key=ordered.this.copy()
            for projection in tree.expressions:
                if isinstance(projection,exp.Alias) and isinstance(key,exp.Column) and key.name.lower()==projection.alias.lower():key=projection.this.copy()
            probe=tree.copy();probe.set("expressions",[key]);probe.set("order",None);probe.set("limit",None);probe.set("offset",None)
            keys=execute_sql(db,probe.sql(dialect="sqlite"),timeout=3,max_rows=10000)
            if keys["status"]=="ok" and len({r[0] for r in keys["rows"]})>1:
                changed=tree.copy();changed.args["order"].expressions[0].set("desc",not desc);changed.args["order"].expressions[0].set("nulls_first",desc)
                add("reversed_order",changed,"问题明确排序/最值，且当前数据排序键至少有两个不同取值，仅反转首排序键方向。")
    # 有明确姓名/年龄/价格锚点时，改为同表、同类型的其他真实字段。
    selected_columns={c.name.lower() for item in tree.expressions for c in item.find_all(exp.Column)}
    for i,projection in enumerate(tree.expressions):
        col=projection.this if isinstance(projection,exp.Alias) else projection
        if not isinstance(col,exp.Column):continue
        name=col.name.lower();table=resolve(col,aliases,schema)
        if table is None:continue
        anchored=(bool(re.search("姓名|名字|名称|标题|题目",q)) and any(w in name for w in ["name","title"])) or (bool(re.search("年龄|岁",q)) and "age" in name) or (bool(re.search("价格|票价|售价",q)) and "price" in name)
        if not anchored:continue
        choices=[c for c in sorted(schema[table]) if c not in selected_columns and schema[table][c]["type"]==schema[table][name]["type"] and not re.search("id|code|name|title",c)]
        for other in choices[:2]:
            changed=tree.copy();target=changed.expressions[i];target=target.this if isinstance(target,exp.Alias) else target
            target.set("this",exp.to_identifier(schema[table][other]["name"],quoted=True))
            if not target.table:
                a=next(a for a,t in aliases.items() if t==table);target.set("table",exp.to_identifier(a,quoted=True))
            add("wrong_existing_projection",changed,f"问句明确要求{name}对应的姓名/年龄/价格，仅换成同表同类型真实字段{other}。")
    if len(tables)==1 and not tree.args.get("group") and len(tree.expressions)==1 and re.search("多少|数量|总数|总共",q) and not re.search("不同|唯一|去重|类型|种|类别|每|各",q):
        node=tree.expressions[0];node=node.this if isinstance(node,exp.Alias) else node
        if isinstance(node,exp.Count) and isinstance(node.this,exp.Star):
            table=tables[0].name.lower()
            for other in [c for c in sorted(schema[table]) if c not in meta["pk"].get(table,[])][:3]:
                changed=tree.copy();target=changed.expressions[0];target=target.this if isinstance(target,exp.Alias) else target
                target.set("this",exp.Distinct(expressions=[exp.column(schema[table][other]["name"],table=tables[0].alias_or_name,quoted=True)]))
                add("wrong_count_scope",changed,f"问题计数记录/对象，负例改为按真实字段{other}去重计数，须实测结果不同。")
    return proposals

def prepare():
    if OUT.exists():raise RuntimeError("目标目录已存在，拒绝覆盖")
    source=BASE/"expanded";pool=rows(source/"reference.jsonl");reviews=read(ROOT/"preprocessing/expanded_preference_reviews.json")
    blocked=set(reviews["quarantined_prompts"])
    critic=read(ROOT/"experiments/cspider/preference_expansion/reference_review/summary.json")
    blocked.update(r["id"] for r in critic["decisions"] if not r["id"].startswith("calibration_") and r["verdict"]!="accept")
    existing=rows(BASE/"reviewed_v1/pairs.jsonl");used={r.get("source_id",r["prompt_id"]) for r in existing}|{r["prompt_id"] for r in existing}
    schemas=schema_maps();candidates=defaultdict(list)
    for k in [1,2]:
        run=DATA/f"evaluations/cspider/preference_expansion/sample_{k}"
        assert read(run/"run_config.json")["completed"]
        for c in rows(run/"predictions.jsonl"):
            if c["finish_reason"]=="eos":candidates[c["id"]].append((c["prediction"].strip(),str(run)))
    supported=[];counter=Counter()
    for r in pool:
        if r["id"] in blocked or r["id"] in used:continue
        meta=schemas[r["db_id"]];schema={t:set(cols) for t,cols in meta["tables"].items()}
        try:key=canonical(r["output"],schema)
        except Exception:continue
        chosen=None
        for sql,origin in candidates[r["id"]]:
            try:
                if canonical(sql,schema)==key:chosen=(sql,origin);break
            except Exception:pass
        if chosen:supported.append((r,chosen))
    rng=random.Random(20261204);rng.shuffle(supported)
    # 先覆盖不同训练库，再补充；不动已有数据库划分。
    ordered=[];seen_db=set()
    for item in supported:
        if item[0]["db_id"] not in seen_db:ordered.append(item);seen_db.add(item[0]["db_id"])
    ordered.extend(item for item in supported if item not in ordered)
    accepted=[];refs=[];attempts=[]
    for index,(r,(sql,origin)) in enumerate(ordered):
        if len(refs)>=600:break
        db=DATA/"datasets/raw/cspider/full_CSpider/CSpider/database"/r["db_id"]/(r["db_id"]+".sqlite")
        gold=execute_sql(db,r["output"],timeout=5);chosen=execute_sql(db,sql,timeout=5)
        if gold["status"]!="ok" or not gold.get("rows") or not results_equal(gold,chosen):counter["unsupported_execution"]+=1;continue
        try:mutants=propose(r,sql,schemas[r["db_id"]],db)
        except Exception:counter["proposal_error"]+=1;continue
        retained=[];families=set()
        for kind,negative,reason in mutants:
            if len(retained)>=2:break
            if kind in families:continue
            result=execute_sql(db,negative,timeout=3,max_rows=100000)
            decision="retain" if result["status"]=="ok" and not results_equal(chosen,result) else ("same_result" if result["status"]=="ok" else "execution_failed")
            attempts.append({"prompt_id":r["id"],"db_id":r["db_id"],"rule":kind,"decision":decision,"rejected":negative,"status":result["status"]});counter[decision]+=1
            if decision!="retain":continue
            families.add(kind)
            retained.append({"id":r["id"]+f"_controlled_{len(retained)+1}","prompt_id":r["id"],"db_id":r["db_id"],"system":r["instruction"],"instruction":r["input"],"input":"","chosen":sql,"rejected":negative,"negative_origin":"program_constructed_semantic_error","negative_kind":kind,"reason":reason,"chosen_run":origin,"quality_tier":"pending_reference_review","split":"validation" if r["db_id"] in read(BASE/"reviewed_v1/manifest.json")["holdout_db_ids"] else "train","execution_proof":{"chosen_status":"ok","rejected_status":"ok","chosen_rows":len(chosen["rows"]),"rejected_rows":len(result["rows"]),"result_equal":False}})
        if retained:accepted.extend(retained);refs.append(r|{"source_reference_sql":r["output"],"output":sql})
        if (index+1)%100==0:print(f"已检查{index+1}/{len(ordered)}道支持正例，保留{len(refs)}题/{len(accepted)}对草稿",flush=True)
    jsonl(OUT/"reference.jsonl",refs);jsonl(OUT/"draft_pairs.jsonl",accepted);jsonl(OUT/"construction_audit.jsonl",attempts)
    summary={"status":"drafts_prepared_pending_reference_review","supported_questions_before_mutation":len(supported),"draft_questions":len(refs),"draft_pairs":len(accepted),"databases":len({r["db_id"] for r in refs}),"rule_counts":dict(Counter(r["negative_kind"] for r in accepted)),"construction_counts":dict(counter),"source_pool":str(source/"reference.jsonl"),"source_pool_sha256":sha(source/"reference.jsonl"),"natural_dataset_sha256":sha(BASE/"reviewed_v1/pairs.jsonl"),"test_used":False,"training_started":False,"label_origin":"程序构造语义负例，不是模型自然失败；所有保留负例均能在当前SQLite上执行且结果不同，参考语义仍需审核。"}
    save(REPORT/"data/summary.json",summary)
    for part in [1,2]:
        ids=[r["id"] for i,r in enumerate(refs) if i%2==part-1];prepare_review(part,ids,refs)
    return summary

def prepare_review(part,ids,refs):
    # 共用已有审核提示和解析规则；每卡保留同样6道功能校准题。
    original_prompt=rows(BASE/"expanded/reference_review_prompts.jsonl")[0]["instruction"]
    calibration={r["id"]:r for r in rows(BASE/"expanded/reference.jsonl")};lookup={r["id"]:r for r in refs};request=[]
    for key in CALIBRATION:
        r=calibration[key];request.append({"id":"calibration_"+key,"db_id":r["db_id"],"instruction":original_prompt,"input":r["input"]+"\n\n待审核的参考SQL：\n"+r["output"],"output":""})
    for key in ids:
        r=lookup[key];request.append({"id":key,"db_id":r["db_id"],"instruction":original_prompt,"input":r["input"]+"\n\n待审核的参考SQL：\n"+r["output"],"output":""})
    path=OUT/f"reference_review/part_{part}/reference.jsonl";jsonl(path,request)
    cfg=read(ROOT/"configs/cspider/preference_expansion/reference_review/inference.json")
    cfg.update(data_file=str(path),gpu_index=part-1,batch_size=32,run_kind="controlled_preference_reference_review")
    save(ROOT/f"configs/cspider/targeted_preferences/part_{part}/inference.json",cfg)

def source_unit_risk(row,sql,meta):
    q=row["instruction"].split("问题：")[-1].strip();tree=sqlglot.parse_one(sql,read="sqlite")
    if re.search("每个城市的状态和平均人口",q):return "每个城市与按状态分组的粒度不清，暂不作为正例"
    if not any(isinstance(c.this,exp.Star) for c in tree.find_all(exp.Count)):return None
    tables=list(tree.find_all(exp.Table));aliases={t.alias_or_name.lower():t.name.lower() for t in tables};active=set(aliases.values())
    terms={"机构":{"institution","institutions","inst"},"客户":{"customer","customers"},"学生":{"student","students"},"会员":{"member","members"},"员工":{"staff","employee","employees"},"教师":{"teacher","teachers","instructor","faculty"},"产品":{"product","products"},"大学":{"university","universities","college","colleges","campus","campuses"},"学校":{"school","schools"},"课程":{"course","courses"},"资产":{"asset","assets"}}
    for term,names in terms.items():
        # 客户卡是卡片实体，不将“多少客户卡”截断为“多少客户”。
        if term=="客户" and re.search("多少[张个]?客户卡",q):continue
        marker=(re.search(r"多少[名个家所位]?"+term,q) or re.search(term+r"(?:的)?(?:总)?(?:数量|人数|数目|总数)",q) or re.search(r"(?:超过|多于|至少|少于|至多|不超过)[0-9]+[名个家所位]?"+term,q))
        targets=names&set(meta["tables"])
        if not marker or not targets:continue
        if not targets&active:return f"问{term}数量，但COUNT(*)未使用对应实体表，关联记录与实体数需要复核"
        for target in targets&active:
            for child,parent in meta["fk"]:
                if parent[0]!=target or child[0] not in active or meta["pk"].get(child[0])==[child[1]]:continue
                for eq in tree.find_all(exp.EQ):
                    if not isinstance(eq.this,exp.Column) or not isinstance(eq.expression,exp.Column):continue
                    ends={(resolve(c,aliases,meta["tables"]),c.name.lower()) for c in [eq.this,eq.expression]}
                    if ends=={child,parent}:return f"问{term}数量，COUNT(*)连接到可能一对多的{child[0]}，计数单位与分组去重需复核"
    return None

def finalize():
    summaries=[];approved=set()
    for part in [1,2]:
        result=parse_review(result=DATA/f"evaluations/cspider/targeted_preferences/part_{part}",prompts=OUT/f"reference_review/part_{part}/reference.jsonl",report=REPORT/f"reference_review/part_{part}/summary.json",update_original=False)
        summaries.append(result)
        if not result["calibration_passed"]:raise RuntimeError("辅助审核校准未通过，不放行数据")
        approved.update(result["approved_ids"])
    pairs=[];normalization=[];metas=schema_maps();unit_cache={}
    for r in rows(OUT/"draft_pairs.jsonl"):
        if r["prompt_id"] not in approved:continue
        if r["prompt_id"] not in unit_cache:unit_cache[r["prompt_id"]]=source_unit_risk(r,r["chosen"],metas[r["db_id"]])
        if unit_cache[r["prompt_id"]]:
            normalization.append({"id":r["id"],"prompt_id":r["prompt_id"],"retained":False,"reason":unit_cache[r["prompt_id"]]});continue
        preferred=sqlglot.parse_one(r["chosen"],read="sqlite")
        if r["negative_kind"]=="wrong_count_scope":
            table=next(preferred.find_all(exp.Table)).name.lower()
            if len(metas[r["db_id"]]["pk"].get(table,[]))!=1:
                normalization.append({"id":r["id"],"retained":False,"reason":"计数单位缺少单列主键支持，复合关联记录可能与问题实体不同"});continue
        negative=sqlglot.parse_one(r["rejected"],read="sqlite")
        if r["negative_kind"]=="reversed_order":
            negative=preferred.copy();target=negative.args["order"].expressions[0];old_desc=bool(target.args.get("desc"));target.set("desc",not old_desc);target.set("nulls_first",old_desc)
        # 两侧统一排版，但继承源SQL的引用习惯，避免仅负例加引号或全量加引号影响EM解析。
        alias_quotes={t.alias_or_name.lower():bool((t.args["alias"].this if t.args.get("alias") else t.this).args.get("quoted")) for t in preferred.find_all(exp.Table)}
        if r["negative_kind"]=="wrong_existing_projection":
            for left,right in zip(preferred.expressions,negative.expressions):
                a_col=left.this if isinstance(left,exp.Alias) else left;b_col=right.this if isinstance(right,exp.Alias) else right
                if isinstance(a_col,exp.Column) and isinstance(b_col,exp.Column) and a_col.name!=b_col.name:
                    b_col.this.set("quoted",bool(a_col.this.args.get("quoted")))
                    if b_col.table:b_col.args["table"].set("quoted",alias_quotes.get(b_col.table.lower(),False))
        elif r["negative_kind"]=="wrong_existing_join_key":
            for l_join,r_join in zip(preferred.args.get("joins",[]),negative.args.get("joins",[])):
                left=l_join.args.get("on");right=r_join.args.get("on")
                if isinstance(left,exp.EQ) and isinstance(right,exp.EQ):
                    for a_col,b_col in [(left.this,right.this),(left.expression,right.expression)]:
                        if isinstance(a_col,exp.Column) and isinstance(b_col,exp.Column) and a_col.name!=b_col.name:b_col.this.set("quoted",bool(a_col.this.args.get("quoted")))
        elif r["negative_kind"]=="wrong_count_scope":
            for col in negative.expressions[0].find_all(exp.Column):
                col.this.set("quoted",False)
                if col.table:col.args["table"].set("quoted",alias_quotes.get(col.table.lower(),False))
        positive_sql=preferred.sql(dialect="sqlite");negative_sql=negative.sql(dialect="sqlite")
        db=DATA/"datasets/raw/cspider/full_CSpider/CSpider/database"/r["db_id"]/(r["db_id"]+".sqlite")
        original=execute_sql(db,r["chosen"],timeout=5);a=execute_sql(db,positive_sql,timeout=5);b=execute_sql(db,negative_sql,timeout=5)
        ok=results_equal(original,a) and a["status"]=="ok" and b["status"]=="ok" and not results_equal(a,b)
        question=r["instruction"].split("问题：")[-1].strip()
        order_only=False
        if r["negative_kind"]=="reversed_order" and not re.search("降序|递减|升序|递增",question) and a["status"]=="ok" and b["status"]=="ok":
            # 只问TOP集合而未指定输出顺序时，不能把同一结果集合的不同排列标成负例。
            order_only=results_equal(a|{"ordered":False},b)
            ok=ok and not order_only
        normalization.append({"id":r["id"],"retained":ok,"positive_result_preserved":results_equal(original,a),"only_unspecified_row_order_differs":order_only,"negative_status":b["status"]})
        if not ok:continue
        pairs.append(r|{"quality_tier":"silver_controlled_semantic","source_chosen_sql":r["chosen"],"chosen":positive_sql,"rejected":negative_sql,"formatting":"both_sides_sqlite_source_quote_style","execution_proof":{"chosen_status":"ok","rejected_status":"ok","chosen_rows":len(a["rows"]),"rejected_rows":len(b["rows"]),"result_equal":False}})
    jsonl(OUT/"format_normalization_audit.jsonl",normalization)
    jsonl(OUT/"pairs.jsonl",pairs);export_training_files(OUT,pairs)
    summary={"status":"controlled_candidates_pending_surface_audit","pairs":len(pairs),"unique_questions":len({r["prompt_id"] for r in pairs}),"databases":len({r["db_id"] for r in pairs}),"splits":dict(Counter(r["split"] for r in pairs)),"rules":dict(Counter(r["negative_kind"] for r in pairs)),"negative_origin":"program_constructed_semantic_error","test_used":False,"training_started":False,"quality_limit":"可执行且结果不同仅证明当前数据库区分，问题/正例依赖自动与助手审阅的银标，不能当成独立人工金标。"}
    save(REPORT/"controlled_dataset/summary.json",summary)
    return summary

def publish():
    original=BASE/"reviewed_v1";mixed=BASE/"mixed_semantic_v1"
    if mixed.exists():raise RuntimeError("混合版本已存在，拒绝覆盖")
    assert sha(original/"pairs.jsonl")==read(REPORT/"data/summary.json")["natural_dataset_sha256"]
    audit=read(REPORT/"audit/stratified_review.json");assert audit["final_pairs_sha256"]==sha(OUT/"pairs.jsonl")
    natural=rows(original/"pairs.jsonl");controlled=rows(OUT/"pairs.jsonl");source={r["id"]:r for r in rows(BASE/"expanded/reference.jsonl")};metas=schema_maps()
    responses=defaultdict(list)
    for k in [1,2]:
        run=DATA/f"evaluations/cspider/preference_expansion/sample_{k}"
        meta=read(run/"run_config.json");assert meta["completed"] and meta["input_sha256"]==sha(BASE/"expanded/reference.jsonl")
        for c in rows(run/"predictions.jsonl"):
            if c["finish_reason"]=="eos":responses[c["id"]].append((c["prediction"].strip(),str(run)))
    preferred_context={(r["db_id"],r["instruction"]) for r in natural};source_by_context={};dedup=[];retained=[];observed=[]
    for r in controlled:
        context=(r["db_id"],r["instruction"])
        if context in preferred_context:dedup.append({"id":r["id"],"reason":"旧自然集已有相同问题，避免重复或冲突"});continue
        if context in source_by_context and source_by_context[context]!=r["prompt_id"]:dedup.append({"id":r["id"],"reason":"相同问题的重复来源ID，仅保留一个来源"});continue
        source_by_context[context]=r["prompt_id"]
        row=source[r["prompt_id"]];assert row["input"]==r["instruction"] and row["instruction"]==r["system"]
        schema={t:set(cs) for t,cs in metas[r["db_id"]]["tables"].items()};key=canonical(r["rejected"],schema);new=dict(r)
        db=DATA/"datasets/raw/cspider/full_CSpider/CSpider/database"/r["db_id"]/(r["db_id"]+".sqlite")
        for text,run in responses[r["prompt_id"]]:
            try:matches=canonical(text,schema)==key
            except Exception:matches=False
            if not matches:continue
            a=execute_sql(db,r["rejected"],timeout=3);b=execute_sql(db,text,timeout=3)
            if not results_equal(a,b):continue
            new.update(negative_origin="model_observed_rule_verified",rejected=text,rejected_run=run,quality_tier="silver_observed_rule_verified",constructed_counterpart_sql=r["rejected"])
            observed.append(new);break
        new["source_cohort"]="matched_observed_error" if new["negative_origin"]=="model_observed_rule_verified" else "controlled_semantic"
        retained.append(new)
    # 相同问题中不允许同一SQL同时作为正例和负例；这里只做保守规范化检查。
    preferred=defaultdict(set)
    for r in [*natural,*retained]:preferred[(r["db_id"],r["instruction"])].add(sqlglot.parse_one(r["chosen"],read="sqlite").sql(normalize=True))
    combined=[r|{"source_cohort":"reviewed_natural_v1","negative_origin":"model_observed_reviewed"} for r in natural]
    for r in retained:
        if sqlglot.parse_one(r["rejected"],read="sqlite").sql(normalize=True) in preferred[(r["db_id"],r["instruction"])]:dedup.append({"id":r["id"],"reason":"检测到同一上下文正负SQL文本冲突，排除新增对"});continue
        combined.append(r)
    assert len({r["id"] for r in combined})==len(combined)
    assert {r["db_id"] for r in combined if r["split"]=="train"}.isdisjoint({r["db_id"] for r in combined if r["split"]=="validation"})
    jsonl(OUT/"matched_observed_pairs.jsonl",observed);jsonl(OUT/"merge_exclusions.jsonl",dedup)
    jsonl(mixed/"pairs.jsonl",combined);jsonl(mixed/"observed_pairs.jsonl",[r for r in combined if r["negative_origin"]!="program_constructed_semantic_error"]);jsonl(mixed/"constructed_pairs.jsonl",[r for r in combined if r["negative_origin"]=="program_constructed_semantic_error"]);export_training_files(mixed,combined)
    def summary(rs):
        return {"pairs":len(rs),"unique_questions":len({(r["db_id"],r["instruction"]) for r in rs}),"databases":len({r["db_id"] for r in rs}),"splits":dict(Counter(r["split"] for r in rs)),"cohorts":dict(Counter(r.get("source_cohort","controlled_semantic") for r in rs)),"negative_origins":dict(Counter(r["negative_origin"] for r in rs))}
    manifest=summary(combined)|{"version":"mixed_semantic_v1","natural_only_dataset":str(original),"constructed_only_dataset":str(OUT),"natural_source_sha256":sha(original/"pairs.jsonl"),"constructed_source_sha256":sha(OUT/"pairs.jsonl"),"stratified_review_sha256":sha(REPORT/"audit/stratified_review.json"),"matched_natural_pairs":len(observed),"merge_exclusions":len(dedup),"test_used":False,"training_started":False,"formal_thousand_pair_target_met":len(combined)>=1000,"quality_limit":"原始自然集、受控语义扰动、真实模型输出的规则核对来源分别保留；银标非独立人工认证，样本规模不等于效果提升。","files_sha256":{p.name:sha(p) for p in mixed.glob('*.json*')}}
    save(mixed/"manifest.json",manifest);save(REPORT/"mixed_dataset/summary.json",manifest)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","finalize","publish"]);a=p.parse_args();print(json.dumps(prepare() if a.stage=="prepare" else (finalize() if a.stage=="finalize" else publish()),ensure_ascii=False))
