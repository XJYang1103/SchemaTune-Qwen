"""从正式双卡DPO出发的GAPO：合并、训练、匹配基线及完整复评。"""
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import traceback
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training import run_formal_two_gpu_experiments as shared
from training.run_parameter_experiments import save
OUT=Path('/data/SchemaTune-Qwen/outputs/cspider/dpo_gapo')
REPORT=ROOT/'experiments/cspider/dpo_gapo'
CONFIG=ROOT/'configs/cspider/dpo_gapo'
EVAL=Path('/data/SchemaTune-Qwen/evaluations/cspider/dpo_gapo')
DPO=Path('/data/SchemaTune-Qwen/outputs/cspider/formal_two_gpu/dpo/adapter')
MERGED=OUT/'dpo_merged/model'
SELF=Path(__file__).resolve()

def prepare():
    c=yaml.safe_load((ROOT/'configs/cspider/formal_two_gpu/gapo_hdi/train.yaml').read_text())
    c['model'].update(starting_sft_adapter=str(DPO),merged_base_path=str(MERGED),
        initialization='merge_formal_dpo_then_attach_new_lora',reference_name='关闭新LoRA后的冻结DPO起点')
    c['training_args']['output_dir']=str(OUT/'gapo_hdi/adapter')
    c['report_dir']=str(REPORT/'gapo_hdi')
    c['distributed_note']='两进程DDP；micro1×acc4×2=8回答；G4，1330步10640回答，2660题一轮。'
    cfg=CONFIG/'gapo_hdi/train.yaml';cfg.parent.mkdir(parents=True,exist_ok=True)
    if cfg.exists():
        old=yaml.safe_load(cfg.read_text())
        assert old['model']['merged_base_path']==str(MERGED)
    else:cfg.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False))
    manifest=shared.read(Path(c['data']['manifest_file']))
    assert manifest['unique_questions']==2660
    assert shared.sha(Path(c['data']['train_file']))==manifest['files_sha256']['train/prompts.jsonl']
    old=shared.read(Path('/data/SchemaTune-Qwen/outputs/cspider/formal_two_gpu/dpo/training_profile.json'))
    assert old['status']=='completed' and old['world_size']==2
    return cfg

def merge():
    if (REPORT/'merge.json').exists():
        m=shared.read(REPORT/'merge.json');assert m['source_adapter_sha256']==shared.sha(DPO/'adapter_model.safetensors')
        assert (MERGED/'config.json').exists();return
    assert not MERGED.exists(),'未完成合并目录，不能覆盖'
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    start=time.time()
    model=AutoModelForCausalLM.from_pretrained(str(shared.RAW),dtype=torch.float16,device_map={'':0},attn_implementation='eager',local_files_only=True)
    model=PeftModel.from_pretrained(model,str(DPO)).eval()
    tokenizer=AutoTokenizer.from_pretrained(str(shared.RAW),local_files_only=True)
    data=Path('/data/SchemaTune-Qwen/datasets/processed/cspider_grpo/full_quality_v1/train/prompts.jsonl')
    rows=[json.loads(line) for line in data.read_text().splitlines()[:3]]
    inputs=[tokenizer.apply_chat_template(r['prompt'],tokenize=True,add_generation_prompt=True,return_tensors='pt').to('cuda') for r in rows]
    with torch.no_grad():before=[model(input_ids=x,logits_to_keep=1,use_cache=False).logits.float().log_softmax(-1).cpu() for x in inputs]
    model=model.merge_and_unload().eval()
    with torch.no_grad():after=[model(input_ids=x,logits_to_keep=1,use_cache=False).logits.float().log_softmax(-1).cpu() for x in inputs]
    differences=[float((a-b).abs().mean()) for a,b in zip(before,after)]
    assert max(differences)<0.1,differences
    MERGED.mkdir(parents=True)
    model.generation_config.eos_token_id=151645
    model.save_pretrained(MERGED);tokenizer.save_pretrained(MERGED)
    save(REPORT/'merge.json',{'status':'completed','source_adapter':str(DPO),
        'source_adapter_sha256':shared.sha(DPO/'adapter_model.safetensors'),
        'base':str(shared.RAW),'merged_model':str(MERGED),'elapsed_seconds':time.time()-start,
        'probe_mean_absolute_logp_difference':differences,
        'files_sha256':{p.name:shared.sha(p) for p in MERGED.iterdir() if p.is_file()},
        'note':'FP16合并有舍入；重新评价合并DPO作为匹配对照。新GAPO Adapter关闭后即此DPO。'})

def document(result):
    marker='## 19．DPO后接双卡GAPO（真实实验）'
    s='\n'+marker+'\n\n状态：'+result['status']+'。用户已授权真实DPO→GAPO实验；此前假设章节不作为本次成绩。\n\n'
    s+='目的：检验在线执行反馈能否在已有DPO之上继续提高生成EX。起点为本轮正式双卡DPO，不是旧v0。将原始Qwen＋DPO Adapter合并，再挂全新r8/alpha16/drop0/all LoRA；禁用新LoRA返回同一个冻结DPO参考。\n\n'
    s+='数据：2660不同题/114库，一轮、G4、10640回答、1330步；双V100 DDP，每卡micro1、累积4、全局有效8回答。lr1e-5、cosine、warmup0.1、KL0.02、epsilon0.2、HDI tau0.5、seed42、二元执行奖励、FP16、梯度检查点。复用已验证配置，不重新压力测试。\n\n'
    s+='完整验证1034题、来源一致703；测试复评2147题、来源一致2092。两卡各batch32贪心生成，EOS151645、max_new_tokens512；合并ID后CPU评分。先冻结模型与配置，再评价测试，不按测试续训。与合并DPO匹配基线比较，披露合并舍入；原始DPO已知成绩只作参考。\n\n'
    s+='| 模型 | 验证EX | 验证子集EX | 测试复评EX | 测试子集EX |\n|---|---:|---:|---:|---:|\n'
    for name in ['dpo_reference','gapo_hdi']:
        values=[]
        for split in ['dev','test']:
            m=result.get(split,{}).get(name)
            if not m:values+=['待完成','待完成'];continue
            sub=m['reliable_execution_subset']
            values += [f"{m['execution_match_count']}/{m['total']}（{100*m['execution_accuracy']:.2f}%）",f"{sub['execution_match_count']}/{sub['total']}（{100*sub['execution_match_count']/sub['total']:.2f}%）"]
        s+='| '+' | '.join([name,*values])+' |\n'
    prof=OUT/'gapo_hdi/training_profile.json'
    if prof.exists():
        d=shared.read(prof)
        s+='\n训练入口耗时'+str(d['elapsed_seconds'])+'秒，各rank峰值GiB：'+str([v['peak_allocated_gib'] for v in d['distributed_records']])+'；覆盖与更新记录见training_profile.json。\n'
    s+='\n配置：configs/cspider/dpo_gapo/gapo_hdi/train.yaml；调度：training/run_dpo_gapo_experiment.py；训练证据：/data/SchemaTune-Qwen/outputs/cspider/dpo_gapo/；预测和评分：/data/SchemaTune-Qwen/evaluations/cspider/dpo_gapo/。本轮训练曲线保存在experiments/cspider/dpo_gapo/gapo_hdi/training_curves.png。\n'
    for p in [ROOT/'项目汇总.md',ROOT/'docs/实验记录.md']:
        text=p.read_text()
        if marker in text:text=text[:text.index(marker)]
        p.write_text(text.rstrip()+'\n\n'+s)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        shared.OUT=OUT;shared.REPORT=REPORT;shared.CONFIG=CONFIG;shared.EVAL=EVAL
        shared.STATE.update(status='running',pid=os.getpid(),started_unix=time.time())
        result=shared.read(REPORT/'results.json') if (REPORT/'results.json').exists() else {'status':'running','dev':{},'test':{}}
        try:
            cfg=prepare()
            save(REPORT/'protocol.json',{'config_sha256':shared.sha(cfg),'source_adapter_sha256':shared.sha(DPO/'adapter_model.safetensors'),
                'train_file_sha256':shared.sha(Path(yaml.safe_load(cfg.read_text())['data']['train_file'])),
                'single_seed':42,'starting_policy_and_reference':'formal_two_gpu_DPO','test_based_retuning':False})
            document(result);shared.update('merging_dpo')
            shared.execute([SELF,'--merge'],OUT/'merge.log','0')
            shared.train('gapo_hdi')
            save(REPORT/'frozen_before_evaluation.json',{'adapter_sha256':shared.sha(OUT/'gapo_hdi/adapter/adapter_model.safetensors'),
                'config_sha256':shared.sha(cfg),'test_based_retuning':False})
            models={'dpo_reference':{'base':str(MERGED),'adapter':None},'gapo_hdi':{'base':str(MERGED),'adapter':str(OUT/'gapo_hdi/adapter')}}
            for split in ['dev','test']:
                for name,model in models.items():
                    shared.update('validation' if split=='dev' else 'test_reassessment',current_model=name)
                    result[split][name]=shared.infer(name,split,model)
                    save(REPORT/'results.json',result);document(result)
            # 固定逐题分母统计修复/退步，不只报告净分数。
            for split in ['dev','test']:
                a={v['id']:v for v in shared.rows(EVAL/'dpo_reference'/split/'metrics/details.jsonl')}
                b={v['id']:v for v in shared.rows(EVAL/'gapo_hdi'/split/'metrics/details.jsonl')}
                assert a.keys()==b.keys()
                result.setdefault('comparison',{})[split]={
                    'fixed':sum(a[k]['execution_match']==0 and b[k]['execution_match']==1 for k in a),
                    'regressed':sum(a[k]['execution_match']==1 and b[k]['execution_match']==0 for k in a)}
            result.update(status='completed',elapsed_seconds=time.time()-shared.STATE['started_unix'])
            save(REPORT/'results.json',result);document(result);shared.update('completed',status='completed')
        except Exception:
            result.update(status='failed',error=traceback.format_exc());save(REPORT/'results.json',result)
            document(result);shared.update('failed',status='failed',error=result['error']);raise
    (OUT/'runner.lock').unlink(missing_ok=True)

if __name__=='__main__':
    if '--merge' in sys.argv:merge()
    else:main()
