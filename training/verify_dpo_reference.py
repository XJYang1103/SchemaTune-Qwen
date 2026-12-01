"""使用实际LLaMA Factory加载链核验DPO策略和冻结参考；不更新或保存训练权重。"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault("CUDA_VISIBLE_DEVICES","0")
os.environ["TOKENIZERS_PARALLELISM"]="false"
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from llamafactory.hparams import ModelArguments,FinetuningArguments
from llamafactory.model import load_model,load_tokenizer
from llamafactory.train.trainer_utils import create_ref_model
from training.run_parameter_experiments import save
DATA=Path("/data/SchemaTune-Qwen");REPORT=ROOT/"experiments/cspider/dpo_preparation"
frozen=DATA/"frozen/cspider/sft_reference/adapter";base=Path("/data/qwen-project/models/Qwen3-4B-Instruct-2507")

def main():
    started=time.perf_counter()
    m=ModelArguments(model_name_or_path=str(base),adapter_name_or_path=str(frozen),trust_remote_code=False,flash_attn="disabled",infer_dtype="float16")
    m.compute_dtype=torch.float16;m.device_map={"":0}
    f=FinetuningArguments(stage="dpo",finetuning_type="lora",lora_target="all",lora_rank=8,lora_alpha=16,lora_dropout=0.0,ref_model=str(base),ref_model_adapters=str(frozen),pref_beta=0.1,pref_loss="sigmoid",create_new_adapter=False)
    tok=load_tokenizer(m)["tokenizer"]
    policy=load_model(tok,m,f,is_trainable=True);ref=create_ref_model(m,f)
    assert ref is not None and ref is not policy
    assert any(p.requires_grad for p in policy.parameters()) and not any(p.requires_grad for p in ref.parameters())
    assert {p.data_ptr() for p in policy.parameters()}.isdisjoint({p.data_ptr() for p in ref.parameters()})
    policy.eval();ref.eval()
    source_rows=[json.loads(x) for x in (DATA/"datasets/processed/cspider_preferences/pilot/reference.jsonl").read_text().splitlines()][:3]
    checks=[]
    for r in source_rows:
        msgs=[{"role":"system","content":r["instruction"]},{"role":"user","content":r["input"]}]
        prefix=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        before=tok(prefix,add_special_tokens=False)["input_ids"]
        ids=before+tok(r["output"],add_special_tokens=False)["input_ids"]
        inp=torch.tensor([ids],device="cuda");target=inp[:,1:];start=len(before)-1
        def logps(model):
            with torch.no_grad():
                logits=model(input_ids=inp).logits[:,:-1].float()
                return logits.log_softmax(-1).gather(-1,target.unsqueeze(-1)).squeeze(-1)[:,start:]
        a=logps(policy);b=logps(ref)
        with policy.disable_adapter():c=logps(policy)
        difference=float((a-b).abs().mean());base_difference=float((b-c).abs().mean())
        checks.append({"id":r["id"],"response_tokens":a.numel(),"policy_vs_reference_mean_abs_token_logp":difference,"reference_vs_base_mean_abs_token_logp":base_difference})
        assert difference<0.1 and difference<base_difference,"参考策略与SFT初始策略不够接近，需核查加载"
    import inspect,transformers,peft,llamafactory
    from llamafactory.train.dpo.trainer import CustomDPOTrainer
    assert 'disable_adapter' in inspect.getsource(CustomDPOTrainer.compute_reference_log_probs)
    report={"status":"passed","policy_adapter":str(frozen),"reference_base":str(base),"reference_adapter":str(frozen),"reference_is_explicit":True,"reference_trainable_parameters":sum(p.numel() for p in ref.parameters() if p.requires_grad),"policy_trainable_parameters":sum(p.numel() for p in policy.parameters() if p.requires_grad),"no_shared_storage":True,"checks":checks,"precision_note":"实际框架将只读参考Adapter合并为FP16权重，策略保留可训练LoRA；存在数值差异，不能要求初始概率逐位一致。","base_fallback_avoided":True,"optimizer_steps":0,"elapsed_seconds":round(time.perf_counter()-started,2),"peak_gpu_memory_gib":round(torch.cuda.max_memory_allocated()/1024**3,3),"versions":{"llamafactory":llamafactory.__version__,"transformers":transformers.__version__,"peft":peft.__version__,"torch":torch.__version__},"framework_source_sha256":{"create_ref_model":hashlib.sha256(inspect.getsource(create_ref_model).encode()).hexdigest(),"compute_reference_log_probs":hashlib.sha256(inspect.getsource(CustomDPOTrainer.compute_reference_log_probs).encode()).hexdigest()}}
    save(REPORT/"reference_identity/summary.json",report);print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":main()
