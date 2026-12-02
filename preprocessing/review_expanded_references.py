"""构造及解析扩充偏好正例的本地模型辅助审核，保留银标边界。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save
from preprocessing.expand_sql_preferences import rows,read,jsonl,OUT,REPORT,DATA
PROMPTS=OUT/"reference_review_prompts.jsonl"
CALIBRATION={"cspider_train_06058":"accept","cspider_train_02321":"accept","cspider_train_06209":"accept","cspider_train_04938":"blocked","cspider_train_05438":"blocked","cspider_train_03496":"blocked"}

def prepare():
    pool={r["id"]:r for r in rows(OUT/"reference.jsonl")}
    audit=rows(OUT/"candidate_audit.jsonl");supported={r["id"] for r in audit if r["decision"].startswith("chosen_")}
    pair_ids={r["id"] for r in audit if r["decision"].startswith("accept_") or (r["decision"]=="pending_semantic_review" and r["id"] in supported)}
    quarantine=read(ROOT/"preprocessing/expanded_preference_reviews.json").get("quarantined_prompts",{})
    pair_ids-=set(quarantine)
    request=[]
    system=("你是严格的中文Text-to-SQL训练数据审核员。判断中文问题与给定参考SQL的语义是否一致，不要因为SQL能执行或是参考答案就认为正确。重点检查：问句要的对象/字段、COUNT与SUM、严格和包含边界、最高最低方向、连接/分组粒度、日期实体、代码与名称、NULL与文本数值转换。只在明确一致时accept；明显冲突reject；有歧义或需要额外数据库业务知识时uncertain。只输出一个JSON对象，格式{\"verdict\":\"accept|reject|uncertain\",\"reason\":\"简短具体中文理由\"}，不要代码围栏和额外内容。")
    for key in [*CALIBRATION,*sorted(pair_ids)]:
        r=pool[key];id="calibration_"+key if len(request)<len(CALIBRATION) else key
        request.append({"id":id,"db_id":r["db_id"],"instruction":system,"input":r["input"]+"\n\n待审核的参考SQL：\n"+r["output"],"output":"","source_id":key,"is_calibration":id.startswith("calibration_")})
    jsonl(PROMPTS,request)
    cfg=read(ROOT/"configs/cspider/dpo_preparation/frozen_sft/inference.json")
    cfg.update(adapter_path=None,data_file=str(PROMPTS),gpu_index=0,batch_size=32,do_sample=False,max_new_tokens=192,seed=42,run_kind="preference_reference_review_original_qwen")
    save(ROOT/"configs/cspider/preference_expansion/reference_review/inference.json",cfg)
    return {"production_questions":len(pair_ids),"calibration_questions":len(CALIBRATION),"total":len(request),"role":"原始Qwen辅助审核，非独立人工认证，与SFT有共同预训练来源。"}

def parse(result=None,prompts=None,report=None,update_original=True):
    result=Path(result) if result is not None else DATA/"evaluations/cspider/preference_expansion/reference_review"
    prompts=Path(prompts) if prompts is not None else PROMPTS
    report=Path(report) if report is not None else REPORT/"reference_review/summary.json"
    meta=read(result/"run_config.json");assert meta["completed"] and meta["input_sha256"]==hashlib.sha256(prompts.read_bytes()).hexdigest()
    decisions=[];expected={"calibration_"+k:v for k,v in CALIBRATION.items()};cal=[];approved=[]
    for r in rows(result/"predictions.jsonl"):
        try:
            v=json.loads(r["prediction"]);decision=v["verdict"];reason=v["reason"]
            assert decision in {"accept","reject","uncertain"} and isinstance(reason,str) and r["finish_reason"]=="eos"
        except Exception:decision="uncertain";reason="无法解析或回答截断，按不通过处理。"
        item={"id":r["id"],"verdict":decision,"reason":reason};decisions.append(item)
        if r["id"] in expected:
            item["expected"]=expected[r["id"]];item["meets_gate"]=(decision=="accept") if item["expected"]=="accept" else (decision!="accept")
            cal.append(item)
        elif decision=="accept":approved.append(r["id"])
    gate=len(cal)==len(expected) and all(r["meets_gate"] for r in cal)
    save(report,{"status":"calibration_passed" if gate else "calibration_failed_no_auto_approval","calibration":cal,"production_accepted":len(approved),"production_total":len(decisions)-len(cal),"quality_limit":"原始Qwen辅助审核并非独立人工认证；六题校准只是最低功能检查，不能估计整体准确率。","decisions":decisions})
    if gate and update_original:
        p=ROOT/"preprocessing/expanded_preference_reviews.json";v=read(p);v.update(require_reference_review=True,critic_approved_prompts=approved,critic_report=str(REPORT/"reference_review/summary.json"));save(p,v)
    return {"calibration_passed":gate,"production_accepted":len(approved),"approved_ids":approved if gate else []}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","parse"]);a=p.parse_args();print(json.dumps(prepare() if a.stage=="prepare" else parse(),ensure_ascii=False))
