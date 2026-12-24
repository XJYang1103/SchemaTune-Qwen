"""合并SFT、核验身份，并在双卡各运行一个8步GRPO奖励方案。"""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.run_parameter_experiments import save
REPORT = ROOT / 'experiments/cspider/grpo_pilot'
OUT = Path('/data/SchemaTune-Qwen/outputs/cspider/grpo_pilot')

def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def cfg(mode): return yaml.safe_load((ROOT / f'configs/cspider/grpo/pilot/{mode}/train.yaml').read_text())

def merge():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    c = cfg('binary'); m = c['model']; target = Path(m['merged_base_path'])
    if (REPORT/'merge/summary.json').exists():
        s=read(REPORT/'merge/summary.json'); assert s['status']=='passed' and (target/'config.json').exists(); return
    assert not target.exists(), '未完成合并目录需要先检查，不覆盖'
    protocol=read(ROOT/'configs/cspider/grpo/reward_design/protocol.json')
    for n,h in protocol['starting_sft_adapter_sha256'].items(): assert sha(Path(m['starting_sft_adapter'])/n)==h
    tokenizer=AutoTokenizer.from_pretrained(m['original_model_path'],local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(m['original_model_path'],dtype=torch.float16,device_map={'':0},attn_implementation='eager',local_files_only=True)
    model=PeftModel.from_pretrained(model,m['starting_sft_adapter'],autocast_adapter_dtype=False).eval()
    sample=read(Path(c['data']['train_file']).parent.parent/'manifest.json')
    rows=[json.loads(l) for l in Path(c['data']['train_file']).read_text().splitlines()][:3]
    inputs=[tokenizer.apply_chat_template(r['prompt'],tokenize=True,add_generation_prompt=True,return_tensors='pt').to('cuda') for r in rows]
    with torch.no_grad(): before=[model(input_ids=x,use_cache=False,logits_to_keep=1).logits.float().log_softmax(-1).cpu() for x in inputs]
    model=model.merge_and_unload().eval(); model.generation_config.eos_token_id=tokenizer.eos_token_id; model.generation_config.pad_token_id=tokenizer.pad_token_id
    with torch.no_grad(): after=[model(input_ids=x,use_cache=False,logits_to_keep=1).logits.float().log_softmax(-1).cpu() for x in inputs]
    differences=[float((a-b).abs().mean()) for a,b in zip(before,after)]
    assert max(differences)<0.1, differences
    target.mkdir(parents=True);model.save_pretrained(target);tokenizer.save_pretrained(target)
    save(REPORT/'merge/summary.json',{'status':'passed','merged_base':str(target),'source_adapter':m['starting_sft_adapter'],'source_adapter_sha256':protocol['starting_sft_adapter_sha256'],'probe_mean_abs_last_token_logp_difference':differences,'note':'合并FP16存在舍入差异，正式效果评价需重建merged-SFT基线。','files_sha256':{p.name:sha(p) for p in target.iterdir() if p.is_file()}})
    print('SFT合并和身份探针完成。',flush=True)

def train(mode, config_path=None):
    import torch
    world_size=int(os.environ.get('WORLD_SIZE','1'))
    local_rank=int(os.environ.get('LOCAL_RANK','0'))
    rank=int(os.environ.get('RANK','0'))
    if world_size>1:
        # torchrun每个进程固定一张卡，禁止两个进程都装到cuda:0。
        torch.cuda.set_device(local_rank)
    from accelerate import Accelerator
    from accelerate.utils import GradScalerKwargs
    c=yaml.safe_load(Path(config_path).read_text()) if config_path else cfg(mode)
    initial_scale=c.get('runtime',{}).get('fp16_initial_scale',8192.0)
    original=Accelerator.__init__
    def init(self,*a,**kw):
        kw['kwargs_handlers']=[*kw.get('kwargs_handlers',[]),GradScalerKwargs(init_scale=initial_scale)];original(self,*a,**kw)
    Accelerator.__init__=init
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from peft import LoraConfig, get_peft_model, PeftModel
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from rewards.sql_execution_reward import make_sql_execution_reward
    if world_size>1:
        assert c.get('algorithm','grpo') in {'grpo','anchored_grpo','gapo_hdi'},'未支持的DDP算法'
        assert c.get('reload_via_full_evaluation'),'DDP完成后由协调器独立加载Adapter评价'
        assert c['training_args']['generation_batch_size'] % (world_size*c['reward']['group_size'])==0,'每卡采样批必须保留完整同题组'
    from training.distributed_training_support import gathered, adapter_hash, save_adapter, EngineeringMonitor, engine_record, loss_scale
    using_deepspeed = bool(c['training_args'].get('deepspeed'))
    if using_deepspeed:
        c['training_args']['gradient_checkpointing_kwargs']={'use_reentrant':True}
    training_args = GRPOConfig(**c['training_args'])
    started=time.perf_counter(); target=Path(c['training_args']['output_dir']).parent; target.mkdir(parents=True,exist_ok=True)
    max_steps=c['training_args']['max_steps']
    assert not (target/'adapter/adapter_model.safetensors').exists(),'正式权重已存在，拒绝重复训练'
    source=Path(c['data']['train_file']);manifest=read(Path(c['data']['manifest_file']))
    assert sha(source)==manifest['files_sha256'][c['data'].get('manifest_key','pilot/prompts.jsonl')]
    rows=[json.loads(l) for l in source.read_text().splitlines()];set_seed(c['training_args']['seed'])
    difficulty_sampler=None
    if 'difficulty_probe' in c['data']:
        from training.sql_difficulty_sampler import DifficultySampler
        assert world_size==2 and not using_deepspeed
        assert training_args.generation_batch_size==8 and training_args.num_generations==4
        assert training_args.num_iterations==1 and training_args.dataloader_num_workers==0
        probe_path=Path(c['data']['difficulty_probe'])
        assert sha(probe_path)==c['data']['difficulty_probe_sha256']
        initial_correct=read(probe_path)['correct_by_id']
        difficulty_sampler=DifficultySampler([r['id'] for r in rows],initial_correct,max_steps,training_args.seed)
    tokenizer=AutoTokenizer.from_pretrained(c['model']['merged_base_path'],local_files_only=True);tokenizer.padding_side='left'
    assert tokenizer.eos_token_id==c['reward']['eos_token_id']==151645
    lengths=[len(tokenizer.apply_chat_template(r['prompt'],tokenize=True,add_generation_prompt=True)) for r in rows];assert max(lengths)<=c['data']['prompt_length_limit']
    model=AutoModelForCausalLM.from_pretrained(c['model']['merged_base_path'],dtype=torch.float16,device_map=None if using_deepspeed else {'':local_rank},attn_implementation='eager',local_files_only=True)
    model.generation_config.eos_token_id=151645;model.generation_config.pad_token_id=tokenizer.pad_token_id
    model=get_peft_model(model,LoraConfig(**c['model']['new_lora']))
    # DDP沿用非reentrant，ZeRO-3使用reentrant以便重计算时重新触发参数聚合。
    # 生成上下文恢复检查点时也沿用同一选择。
    original_checkpoint_enable=model.gradient_checkpointing_enable
    def checkpoint_enable(gradient_checkpointing_kwargs=None):
        return original_checkpoint_enable(gradient_checkpointing_kwargs={'use_reentrant':using_deepspeed})
    model.gradient_checkpointing_enable=checkpoint_enable
    model.enable_input_require_grads()
    assert all(p.dtype==torch.float32 for p in model.parameters() if p.requires_grad)
    assert all(torch.count_nonzero(p).item()==0 for n,p in model.named_parameters() if 'lora_B' in n)
    probe=tokenizer.apply_chat_template(rows[0]['prompt'],tokenize=True,add_generation_prompt=True,return_tensors='pt').to('cuda')
    model.eval()
    with torch.no_grad(), gathered(model.parameters()): policy=model(input_ids=probe,logits_to_keep=1,use_cache=False).logits.float()
    with torch.no_grad(), gathered(model.parameters()), model.disable_adapter(): ref=model(input_ids=probe,logits_to_keep=1,use_cache=False).logits.float()
    delta=float((policy-ref).abs().max());assert delta<0.002,delta
    save(target/('identity.json' if world_size==1 else f'identity_rank_{rank}.json'),{'rank':rank,'initial_new_lora_vs_disabled_max_logit_difference':delta,'new_lora_B_zero':True,'reference':c['model'].get('reference_name','关闭新LoRA后的冻结初始化基座'),'merged_base':c['model']['merged_base_path']})
    del policy,ref,probe

    
    reward=make_sql_execution_reward(mode,151645,c['training_args'].get('num_generations',4))
    def traced_reward(*args,**kwargs):
        with engineering.phase('sql_reward'):
            values=reward(*args,**kwargs)
        traced_reward.last_batch_details=reward.last_batch_details
        if difficulty_sampler is not None:
            import torch.distributed as dist
            assert len(values)==4
            groups=[None]*world_size
            dist.all_gather_object(groups,(reward.last_batch_details[0]['id'],sum(values)))
            difficulty_sampler.observe(groups)
        with (target/('reward_trace.jsonl' if world_size==1 else f'reward_trace_rank_{rank}.jsonl')).open('a') as f:
            for record,completion in zip(reward.last_batch_details,kwargs['completions']):
                f.write(json.dumps(record|{'completion':completion},ensure_ascii=False)+'\n')
        return values
    traced_reward.__name__=reward.__name__
    traced_reward.last_batch_details=[]
    logs=[];updates=[];holder={}
    class Monitor(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kw):
            if logs:
                row={'step':state.global_step,**logs}
                if any(k in row and not math.isfinite(float(row[k])) for k in ['loss','grad_norm']):raise RuntimeError('Loss或梯度非有限')
                records.append(row)
                if rank==0:save(target/'progress.json',{'step':state.global_step,'max_steps':c.get('engineering_stop_steps',max_steps),'schedule_max_steps':max_steps,'world_size':world_size,'last_log':row})
        def on_step_end(self,args,state,control,**kw):
            a=holder['trainer'].accelerator;item={'step':state.global_step,'optimizer_step_skipped':bool(a.optimizer_step_was_skipped),'loss_scale':loss_scale(a, holder['trainer'].model_wrapped)};updates.append(item)
            if item['optimizer_step_skipped']:raise RuntimeError('FP16跳过更新，停止检查')
    records=[]
    algorithm=c.get('algorithm','grpo')


# 训练器
    trainer_class=GRPOTrainer
    if algorithm!='grpo':
        from training.sql_policy_trainers import make_trainer_class
        trainer_class=make_trainer_class(algorithm,traced_reward,
            supervised_weight=c.get('supervised_weight',0.1),advantage_trace_path=target/'advantage_trace.jsonl')
    if difficulty_sampler is not None:
        class DifficultyTrainer(trainer_class):
            def _generate_and_score_completions(self, inputs):
                # 在实际生成时选题，两卡使用上一次同步反馈，避免数据加载器预取干扰。
                assert self.model.training and len(inputs)==4
                index=difficulty_sampler.next_indices()[rank]
                return super()._generate_and_score_completions([dict(rows[index]) for _ in inputs])
        trainer_class=DifficultyTrainer
    engineering=EngineeringMonitor(c,target)
    trainer=trainer_class(model=model,args=training_args,train_dataset=Dataset.from_list(rows),processing_class=tokenizer,reward_funcs=traced_reward,callbacks=[Monitor(), engineering]);holder['trainer']=trainer
    engineering.attach(trainer)
    assert trainer.ref_model is None and trainer.beta==0.02 and trainer.accelerator.num_processes==world_size
    trainer.train()
    with engineering.phase('saving'):
        save_adapter(model,c['training_args']['output_dir'])
    if rank==0:
        tokenizer.save_pretrained(c['training_args']['output_dir'])
        trainer.save_state()
    measurements=engineering.finish()
    expected_steps=c.get('engineering_stop_steps',max_steps)
    assert trainer.state.global_step==expected_steps and len(updates)==expected_steps
    if difficulty_sampler is not None:
        assert difficulty_sampler.observed==expected_steps,'实际采样次数与更新预算不一致'
    distributed_records=[]
    supervision_stats=getattr(trainer,'supervision_stats',{})
    if callable(supervision_stats):supervision_stats=supervision_stats()
    if world_size>1:
        # 收集真实DDP包装、各卡峰值和最终参数身份，不把两卡可见当作DDP证据。
        import torch.distributed as dist
        actual_engine=engine_record(trainer)
        local={'rank':rank,'local_rank':local_rank,'backend':dist.get_backend(),
            **measurements,**actual_engine,'trainable_parameters_sha256':adapter_hash(model),
            'optimizer_updates':updates,'supervision_stats':supervision_stats}
        distributed_records=[None]*world_size
        dist.all_gather_object(distributed_records,local)
        assert len({r['trainable_parameters_sha256'] for r in distributed_records})==1,'DDP最终参数未同步'
        if rank!=0:
            trainer.accelerator.wait_for_everyone()
            return
        if supervision_stats:
            totals=[r['supervision_stats'] for r in distributed_records]
            tokens=sum(r.get('supervised_tokens',0) for r in totals)
            mean=sum(r.get('mean_nll',0)*r.get('supervised_tokens',0) for r in totals)/max(tokens,1)
            weight=c.get('supervised_weight',0.0)
            supervision_stats={'forward_calls':sum(r.get('forward_calls',0) for r in totals),
                'forwarded_sequences':sum(r.get('forwarded_sequences',0) for r in totals),
                'supervised_tokens':tokens,'mean_nll':mean,'weighted_mean_nll':weight*mean,
                'supervised_weight':weight,'aggregation':'两个rank的实际监督前向与token合计'}
    coverage={}
    if c.get('status')=='formal_two_gpu_full_quality' and not c.get('engineering_stop_steps'):
        traces=[]
        for process in range(world_size):
            path=target/(f'reward_trace_rank_{process}.jsonl' if world_size>1 else 'reward_trace.jsonl')
            traces.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
        ids={r['id'] for r in rows}
        actual={r['id'] for r in traces}
        expected=max_steps*c['training_args']['per_device_train_batch_size']*c['training_args']['gradient_accumulation_steps']*world_size
        assert len(traces)==expected and actual==ids,'实际采样未覆盖完整正式题池或回答预算不一致'
        coverage={'unique_questions_seen':len(actual),'sampled_responses':len(traces),
                  'expected_responses':expected,'all_training_questions_seen':True}
    # 正式结构实验直接用完整验证完成实际Adapter重载，不重复加载做一题检查。
    if c.get('reload_via_full_evaluation'):
        save(target/'training_profile.json',{'status':'completed','global_step':expected_steps,
            'engineering':measurements, 'config':c,
            'algorithm':algorithm,'supervised_weight':c.get('supervised_weight',0.0),
            'supervision_stats':supervision_stats,'elapsed_seconds':round(time.perf_counter()-started,2),
            'peak_allocated_gib':measurements['peak_allocated_gib'],'logs':records,
            'optimizer_updates':updates,'reward_mode':mode,'identity_checked':True,
            'world_size':world_size,'distributed_records':distributed_records,'training_coverage':coverage,
            'reload_check':'由协调入口的完整验证加载与评分完成'})
        plot_metrics=['loss','grad_norm','reward','kl','frac_reward_zero_std',
            'supervised_nll' if algorithm=='anchored_grpo' else 'completions/clipped_ratio']
    else:
        plot_metrics=['loss','grad_norm','reward','kl','frac_reward_zero_std','completions/clipped_ratio']
    del trainer,holder,model
    import gc
    gc.collect();torch.cuda.empty_cache()
    if not c.get('reload_via_full_evaluation'):
        base=AutoModelForCausalLM.from_pretrained(c['model']['merged_base_path'],dtype=torch.float16,device_map={'':0},attn_implementation='eager',local_files_only=True)
        loaded=PeftModel.from_pretrained(base,c['training_args']['output_dir'],autocast_adapter_dtype=False).eval()
        prompt=tokenizer.apply_chat_template(rows[0]['prompt'],tokenize=True,add_generation_prompt=True,return_tensors='pt').to('cuda')
        with torch.no_grad(): output=loaded.generate(input_ids=prompt,max_new_tokens=128,do_sample=False,eos_token_id=151645,pad_token_id=tokenizer.pad_token_id)
        text=tokenizer.decode(output[0,prompt.shape[1]:],skip_special_tokens=True)
        save(target/'reload_check.json',{'status':'passed','sample_id':rows[0]['id'],'prediction':text,'scope':'仅保存重载与生成检查，非完整EX评价'})
        save(target/'training_profile.json',{'status':'completed','global_step':max_steps,'elapsed_seconds':round(time.perf_counter()-started,2),'peak_allocated_gib':measurements['peak_allocated_gib'],'logs':records,'optimizer_updates':updates,'reward_mode':mode,'gpu_generation_group_size':4,'training_micro_batch':1,'gradient_accumulation':16,'identity_checked':True,'reload_checked':True})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots=(Path(c['report_dir']) if config_path else REPORT/mode/'curves');plots.mkdir(parents=True,exist_ok=True)
    if config_path:
        # 正式实验合并为一张常用图，不给每个指标单独生成报告文件。
        fig,axes=plt.subplots(2,3,figsize=(12,7))
        for ax,metric in zip(axes.flat,plot_metrics):
            points=[(r['step'],r[metric]) for r in records if metric in r]
            if points:ax.plot(*zip(*points))
            ax.set(xlabel='Optimizer step',ylabel=metric);ax.grid(alpha=.3)
        fig.tight_layout();fig.savefig(plots/'training_curves.png');plt.close(fig)
        print(str(expected_steps)+'步训练和保存完成：'+mode,flush=True)
        if world_size>1:
            import torch.distributed as dist
            dist.barrier()
        return
    for metric,name in [('loss','loss'),('grad_norm','gradient_norm'),('reward','reward'),('kl','kl'),('frac_reward_zero_std','zero_variance_groups')]:
        points=[(r['step'],r[metric]) for r in records if metric in r]
        if not points:continue
        fig,ax=plt.subplots();ax.plot(*zip(*points),marker='o');ax.set(xlabel='Optimizer step',ylabel=metric,title=mode+' / '+metric);ax.grid(alpha=.3);fig.tight_layout();fig.savefig(plots/(name+'.png'));plt.close(fig)
    print('8步训练和重载完成：'+mode,flush=True)

def run_child(args,gpu,log):
    env=os.environ|{'CUDA_VISIBLE_DEVICES':str(gpu),'TOKENIZERS_PARALLELISM':'false','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w') as f:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),*args],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        save(REPORT/('progress_'+args[-1]+'.json'),{'pid':p.pid,'gpu':gpu,'log':str(log)})
        code=p.wait()
    if code:raise RuntimeError('子任务失败，详见'+str(log))

def main():
    import fcntl,concurrent.futures
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (REPORT/'summary.json').exists():
        old=read(REPORT/'summary.json');assert '--resume' in sys.argv and old['status']=='failed','已有任务，先核对而非重复启动'
        save(REPORT/'previous_failure.json',old)
        for mode in ['binary','tiered']:
            for name in ['training.log','reward_trace.jsonl']:
                path=OUT/mode/name
                if path.exists():path.rename(path.with_name('failed_checkpoint_'+name))
    state={'status':'merging','pid':os.getpid(),'max_steps':8,'modes':['binary','tiered'],'estimated_minutes':[20,40],'scope':'流程试跑，不证明泛化提升'};save(REPORT/'summary.json',state)
    run_child(['--merge'],0,OUT/'logs/merge.log')
    state['status']='training';save(REPORT/'summary.json',state)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run_child,['--train',mode],gpu,OUT/mode/'training.log') for gpu,mode in enumerate(['binary','tiered'])]
        for f in futures:f.result()
    state['profiles']={mode:read(OUT/mode/'training_profile.json') for mode in ['binary','tiered']};state['status']='completed';save(REPORT/'summary.json',state)
if __name__=='__main__':
    try:
        if '--merge' in sys.argv:merge()
        elif '--config' in sys.argv:
            path=Path(sys.argv[sys.argv.index('--config')+1]);train(yaml.safe_load(path.read_text())['reward']['mode'],path)
        elif '--train' in sys.argv:train(sys.argv[-1])
        else:main()
    except Exception:
        if len(sys.argv)==1 and (REPORT/'summary.json').exists():
            s=read(REPORT/'summary.json');s.update(status='failed',error=traceback.format_exc());save(REPORT/'summary.json',s)
        raise
