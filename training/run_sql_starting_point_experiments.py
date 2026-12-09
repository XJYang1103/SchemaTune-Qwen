"""补齐共同题池上的GRPO/SFT控制和三个RL起点；完成后统一评价。"""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save
from training.run_grpo_signal_experiments import execute,inference_config
DATA=Path('/data/SchemaTune-Qwen')
RAW=DATA/'models/unused'
RAW=Path('/data/qwen-project/models/Qwen3-4B-Instruct-2507')
SFT=DATA/'frozen/cspider/grpo_sft_merged/model'
SOURCE=DATA/'datasets/processed/cspider_grpo/structure_balanced_v1'
COLD=DATA/'datasets/processed/cspider_grpo/cold_start_128'
OUT=DATA/'outputs/cspider/starting_point_comparison'
EVAL=DATA/'evaluations/cspider/starting_point_comparison'
REPORT=ROOT/'experiments/cspider/starting_point_comparison'
CONFIG=ROOT/'configs/cspider/grpo/starting_point_comparison'

def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare():
    source=SOURCE/'train/prompts.jsonl';manifest=read(SOURCE/'manifest.json')
    assert sha(source)==manifest['files_sha256']['train/prompts.jsonl']
    rs=rows(source);rng=random.Random(42);buckets={}
    for r in rs:buckets.setdefault(r['structure_category'],[]).append(r)
    for bucket in buckets.values():rng.shuffle(bucket)
    selected=[]
    while len(selected)<128:
        for k in sorted(buckets):
            if buckets[k] and len(selected)<128:selected.append(buckets[k].pop())
    p=COLD/'train/prompts.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
    save(COLD/'manifest.json',{'questions':128,'selection':'按结构轮流取题，固定seed42；来自共同训练池，不新增或改写标签',
        'source_sha256':sha(source),'files_sha256':{'train/prompts.jsonl':sha(p)},'test_used':False})
    cold_base=OUT/'cold_start_sft/merged_model'
    for name,base,task,file,steps in [
        ('sft_grpo',SFT,'grpo',source,128),('direct_grpo',RAW,'grpo',source,128),
        ('cold_start_grpo',cold_base,'grpo',source,128),
        ('continued_sft',SFT,'sft',source,128),('cold_start_sft',RAW,'sft',p,64)]:
        c=yaml.safe_load((ROOT/'configs/cspider/grpo/structure_balanced_rl/anchored_grpo/train.yaml').read_text())
        c.update(algorithm='grpo',task=task,reload_via_full_evaluation=True,report_dir=str(REPORT/name),supervised_weight=0.0)
        c['model'].update(merged_base_path=str(base),reference_name='对应路线的冻结起点：'+str(base))
        c['data'].update(train_file=str(file),manifest_file=str(COLD/'manifest.json') if name=='cold_start_sft' else str(SOURCE/'manifest.json'),manifest_key='train/prompts.jsonl')
        c['training_args'].update(output_dir=str(OUT/name/'adapter'),max_steps=steps,learning_rate=1e-5,seed=42,data_seed=42)
        path=CONFIG/name/'train.yaml';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False))
    save(REPORT/'protocol.json',{'status':'frozen_before_training','common_rl_questions':len(rs),'common_rl_manifest_sha256':sha(SOURCE/'manifest.json'),
        'cold_start_questions':128,'cold_start_sft_updates':64,'continued_sft_updates':128,
        'sft_effective_questions_per_update':4,'rl_updates_per_arm':128,'rl_responses_per_arm':2048,
        'reward':'binary execution match','beta':0.02,'reference_policy':'各自RL初始化起点，冻结；冷启动合并后重新评价再RL',
        'cold_start_limits':'Instruct上游已后训练；直接RL仅表示未追加本项目SQL-SFT。冷启动额外监督成本单列；RL使用同488题，冷启动128为其子集。',
        'evaluation':'1034开发验证及预定703子集；相同greedy/FP16/eager/batch32/单EOS151645。既有SFT、监督锚和GAPO结果复用，DPO补同条件推理。',
        'test_used':False,'expected_hours':[3,5],
        'sources':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'training/run_grpo_pilot.py',ROOT/'inference/predict_sql.py']}})

def supervised(name):
    import torch
    from accelerate import Accelerator
    from accelerate.utils import GradScalerKwargs
    original=Accelerator.__init__
    def init(self,*a,**kw):
        kw['kwargs_handlers']=[*kw.get('kwargs_handlers',[]),GradScalerKwargs(init_scale=8192.)];original(self,*a,**kw)
    Accelerator.__init__=init
    from transformers import AutoModelForCausalLM,AutoTokenizer,Trainer,TrainingArguments,DataCollatorForSeq2Seq,TrainerCallback,set_seed
    from peft import LoraConfig,get_peft_model
    from datasets import Dataset
    c=yaml.safe_load((CONFIG/name/'train.yaml').read_text());set_seed(42);started=time.time()
    target=OUT/name;assert not (target/'adapter/adapter_model.safetensors').exists()
    tokenizer=AutoTokenizer.from_pretrained(c['model']['merged_base_path'],local_files_only=True);tokenizer.padding_side='right'
    source=Path(c['data']['train_file']);assert sha(source)==read(Path(c['data']['manifest_file']))['files_sha256']['train/prompts.jsonl']
    encoded=[]
    for r in rows(source):
        prompt=tokenizer.apply_chat_template(r['prompt'],tokenize=True,add_generation_prompt=True)
        answer=tokenizer.encode(r['reference_sql'],add_special_tokens=False)+[151645]
        assert len(prompt)+len(answer)<=3072
        encoded.append({'input_ids':prompt+answer,'attention_mask':[1]*(len(prompt)+len(answer)), 'labels':[-100]*len(prompt)+answer})
    model=AutoModelForCausalLM.from_pretrained(c['model']['merged_base_path'],dtype=torch.float16,device_map={'':0},attn_implementation='eager',local_files_only=True)
    model=get_peft_model(model,LoraConfig(**c['model']['new_lora']));model.enable_input_require_grads();model.config.use_cache=False
    records=[];updates=[];holder={}
    class Monitor(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kw):
            if logs:
                if any(k in logs and not math.isfinite(float(logs[k])) for k in ['loss','grad_norm']):raise RuntimeError('非有限SFT数值')
                records.append({'step':state.global_step,**logs});save(target/'progress.json',records[-1])
        def on_step_end(self,args,state,control,**kw):
            skipped=bool(holder['trainer'].accelerator.optimizer_step_was_skipped);updates.append({'step':state.global_step,'optimizer_step_skipped':skipped})
            if skipped:raise RuntimeError('FP16跳步，停止处理')
    # SFT使用已验证batch2；累积2，每次更新4道题，与RL问题题次预算对齐。
    args=TrainingArguments(output_dir=str(target/'adapter'),max_steps=c['training_args']['max_steps'],learning_rate=1e-5,
        per_device_train_batch_size=2,gradient_accumulation_steps=2,fp16=True,bf16=False,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False},lr_scheduler_type='cosine',warmup_ratio=.1,max_grad_norm=1.,
        logging_steps=1,save_strategy='no',report_to=[],seed=42,data_seed=42)
    trainer=Trainer(model=model,args=args,train_dataset=Dataset.from_list(encoded),processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer,padding=True,label_pad_token_id=-100),callbacks=[Monitor()]);holder['trainer']=trainer
    trainer.train();trainer.save_model(str(target/'adapter'));trainer.save_state()
    save(target/'training_profile.json',{'status':'completed','max_steps':args.max_steps,'logs':records,'updates':updates,
        'elapsed_seconds':time.time()-started,'micro_batch':2,'gradient_accumulation':2,'unique_questions':len(encoded),
        'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3))
    for ax,key in zip(axes,['loss','grad_norm']):
        rs=[r for r in records if key in r];ax.plot([r['step'] for r in rs],[r[key] for r in rs]);ax.set(xlabel='Step',ylabel=key)
    p=REPORT/name;p.mkdir(parents=True,exist_ok=True);fig.tight_layout();fig.savefig(p/'training_curves.png');plt.close(fig)

def merge_cold():
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    target=OUT/'cold_start_sft/merged_model';assert not target.exists()
    model=AutoModelForCausalLM.from_pretrained(str(RAW),dtype=torch.float16,device_map={'':0},attn_implementation='eager',local_files_only=True)
    model=PeftModel.from_pretrained(model,str(OUT/'cold_start_sft/adapter'),autocast_adapter_dtype=False).merge_and_unload()
    tokenizer=AutoTokenizer.from_pretrained(str(RAW),local_files_only=True)
    model.generation_config.eos_token_id=151645;model.generation_config.pad_token_id=151643
    model.save_pretrained(target);tokenizer.save_pretrained(target)
    save(OUT/'cold_start_sft/merge_identity.json',{'base':str(RAW),'adapter_sha256':sha(OUT/'cold_start_sft/adapter/adapter_model.safetensors'),'merged_files_sha256':{p.name:sha(p) for p in target.iterdir() if p.is_file()}})

def evaluate(name,gpu,base,adapter=None):
    c=inference_config(DATA/'datasets/processed/cspider_reference_checked/validation/reference.jsonl',gpu,adapter)
    c.update(model_path=str(base),eos_token_id_override=151645,run_kind='sql_starting_point_comparison')
    cfg=CONFIG/name/'inference.json';save(cfg,c);dest=EVAL/name/'validation'
    execute([ROOT/'inference/predict_sql.py','--config',cfg,'--output-dir',dest],EVAL/name/'inference.log',gpu)
    execute([ROOT/'evaluation/evaluate_sql.py','--split','dev','--predictions',dest/'predictions.jsonl','--output-dir',dest/'metrics','--timeout','10'],EVAL/name/'evaluation.log')
    duplicate=dest/'evaluation_gold.jsonl'
    if duplicate.exists():duplicate.unlink()
    return read(dest/'metrics/summary.json')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not (REPORT/'progress.json').exists(),'已有记录，禁止重复启动'
        prepare();start=time.time();save(REPORT/'progress.json',{'status':'running','pid':os.getpid(),'started_unix':start})
        def rl(name,gpu,base):
            execute([ROOT/'training/run_grpo_pilot.py','--config',CONFIG/name/'train.yaml'],OUT/name/'training.log',gpu)
            return evaluate(name,gpu,base,OUT/name/'adapter')
        def lane0():
            result={'sft_grpo':rl('sft_grpo',0,SFT)}
            execute([Path(__file__),'--supervised','continued_sft'],OUT/'continued_sft/training.log',0)
            result['continued_sft']=evaluate('continued_sft',0,SFT,OUT/'continued_sft/adapter')
            result['dpo']=evaluate('dpo',0,RAW,DATA/'frozen/cspider/final_dpo/adapter')
            return result
        def lane1():
            result={'instruct_baseline':evaluate('instruct_baseline',1,RAW),'direct_grpo':rl('direct_grpo',1,RAW)}
            execute([Path(__file__),'--supervised','cold_start_sft'],OUT/'cold_start_sft/training.log',1)
            execute([Path(__file__),'--merge-cold'],OUT/'cold_start_sft/merge.log',1)
            cold_base=OUT/'cold_start_sft/merged_model'
            result['cold_start_sft']=evaluate('cold_start_sft',1,cold_base)
            result['cold_start_grpo']=rl('cold_start_grpo',1,cold_base)
            return result
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                a=pool.submit(lane0);b=pool.submit(lane1);models=a.result()|b.result()
            existing=read(ROOT/'experiments/cspider/structure_balanced_rl/results.json')
            result={'status':'completed','elapsed_seconds':time.time()-start,'models':models,
                'reused_sft_baseline':existing['baseline'],'reused_models':existing['models'],
                'limits':'开发验证多次使用、单种子；不同起点单报增量，冷启动/完整SFT额外成本不相等。非新的盲测，未根据测试调参。'}
            save(REPORT/'results.json',result);save(REPORT/'progress.json',{'status':'completed','elapsed_seconds':result['elapsed_seconds']})
        except Exception:
            save(REPORT/'progress.json',{'status':'failed','error':traceback.format_exc()});raise

if __name__=='__main__':
    if '--supervised' in sys.argv:supervised(sys.argv[-1])
    elif '--merge-cold' in sys.argv:merge_cold()
    else:main()
