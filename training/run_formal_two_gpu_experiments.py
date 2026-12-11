"""正式双V100顺序队列：保留指定单卡模型，重训主要路线并双卡分片统一复评。"""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save
DATA=Path('/data/SchemaTune-Qwen')
OUT=DATA/'outputs/cspider/formal_two_gpu'
EVAL=DATA/'evaluations/cspider/formal_two_gpu'
REPORT=ROOT/'experiments/cspider/formal_two_gpu'
CONFIG=ROOT/'configs/cspider/formal_two_gpu'
RAW=Path('/data/qwen-project/models/Qwen3-4B-Instruct-2507')
SFT=DATA/'frozen/cspider/grpo_sft_merged/model'
POOL=DATA/'datasets/processed/cspider_grpo/full_quality_v1'
NAMES=['instruct_grpo','dpo','gapo_hdi','anchored_grpo']
STATE={}


def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def update(stage,**fields):
    STATE.update(stage=stage,**fields,updated_unix=time.time());save(REPORT/'progress.json',STATE)
    print(stage,fields,flush=True)

def execute(command,log,gpus=None):
    env=os.environ|{'TOKENIZERS_PARALLELISM':'false','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','OMP_NUM_THREADS':'1'}
    if gpus is not None:env['CUDA_VISIBLE_DEVICES']=str(gpus)
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w') as f:
        p=subprocess.Popen([sys.executable,'-u',*map(str,command)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        print('启动',p.pid,log,flush=True);code=p.wait()
    if code:raise RuntimeError(f'子任务失败exit={code}，日志：{log}')


def models():
    cold=DATA/'outputs/cspider/starting_point_comparison/cold_start_sft/merged_model'
    previous=DATA/'outputs/cspider'
    def entry(base,adapter,training,profile=None):return {'base':str(base),'adapter':str(adapter) if adapter else None,'training':training,'profile':str(profile) if profile else None}
    return {
        'instruct':entry(RAW,None,'未训练，原始基线'),
        'sft':entry(SFT,None,'保留原单卡SFT，5233条×3轮'),
        'continued_sft':entry(SFT,previous/'starting_point_comparison/continued_sft/adapter','保留原单卡，488条、128步',previous/'starting_point_comparison/continued_sft/training_profile.json'),
        'binary_grpo':entry(SFT,previous/'starting_point_comparison/sft_grpo/adapter','保留原单卡，488题、128步',previous/'starting_point_comparison/sft_grpo/training_profile.json'),
        'tiered_grpo':entry(SFT,previous/'structure_partial_reward/executable_control/adapter','保留原单卡，488题、128步',previous/'structure_partial_reward/executable_control/training_profile.json'),
        'structured_grpo':entry(SFT,previous/'structure_partial_reward/grpo/adapter','保留原单卡，488题、128步',previous/'structure_partial_reward/grpo/training_profile.json'),
        'cold_start_sft':entry(cold,None,'保留历史128题冷启动控制，不作本轮正式全量训练'),
        'cold_start_grpo':entry(cold,previous/'starting_point_comparison/cold_start_grpo/adapter','保留历史单卡冷启动RL控制',previous/'starting_point_comparison/cold_start_grpo/training_profile.json'),
        'dpo':entry(RAW,OUT/'dpo/adapter','本轮双卡DDP，完整118训练偏好，2轮',OUT/'dpo/training_profile.json'),
        'instruct_grpo':entry(RAW,OUT/'instruct_grpo/adapter','本轮双卡DDP，全量准入RL池',OUT/'instruct_grpo/training_profile.json'),
        'gapo_hdi':entry(SFT,OUT/'gapo_hdi/adapter','本轮双卡DDP，SFT起点，全量RL池',OUT/'gapo_hdi/training_profile.json'),
        'anchored_grpo':entry(SFT,OUT/'anchored_grpo/adapter','本轮双卡DDP，SFT起点，全量RL池',OUT/'anchored_grpo/training_profile.json'),
    }


def infer(name,split,model):
    dest=EVAL/name/split
    if (dest/'metrics/summary.json').exists():return read(dest/'metrics/summary.json')
    dest.mkdir(parents=True,exist_ok=True)
    source=DATA/'datasets/processed/cspider_reference_checked'/('validation' if split=='dev' else 'test')/'reference.jsonl'
    expected=rows(source)
    started=time.time()
    if not (dest/'predictions.jsonl').exists():
        def part(rank):
            c={'model_path':model['base'],'adapter_path':model['adapter'],'data_file':str(source),'gpu_index':rank,
                'dtype':'float16','attn_implementation':'eager','max_new_tokens':512,'do_sample':False,
                'seed':42,'use_model_defaults':False,'batch_size':32,'eos_token_id_override':151645,
                'run_kind':'formal_two_gpu_sharded_generation'}
            cfg=CONFIG/name/split/f'rank_{rank}/inference.json';save(cfg,c)
            out=dest/f'rank_{rank}'
            if (out/'run_config.json').exists() and read(out/'run_config.json').get('completed'):return read(out/'run_config.json')
            if out.exists() and any(out.iterdir()):
                attempts=len(list(dest.glob(f'failed_rank_{rank}_*')))+1;out.rename(dest/f'failed_rank_{rank}_{attempts}')
            execute([ROOT/'inference/predict_sql.py','--config',cfg,'--num-shards','2','--shard-index',rank,'--output-dir',out],dest/f'rank_{rank}.log',rank)
            return read(out/'run_config.json')
        with ThreadPoolExecutor(max_workers=2) as pool:reports=list(pool.map(part,[0,1]))
        predictions=[]
        for rank in range(2):predictions.extend(rows(dest/f'rank_{rank}/predictions.jsonl'))
        index={r['id']:r for r in predictions}
        assert len(index)==len(predictions)==len(expected) and set(index)=={r['id'] for r in expected},'分片合并缺失或重复ID'
        assert all(index[r['id']]['db_id']==r['db_id'] for r in expected)
        (dest/'predictions.jsonl').write_text(''.join(json.dumps(index[r['id']],ensure_ascii=False)+'\n' for r in expected))
        save(dest/'run_config.json',{'completed':True,'num_shards':2,'sample_count':len(expected),
            'generation_wall_seconds_with_loading':time.time()-started,'generation_seconds_max_shard':max(r['generation_seconds'] for r in reports),
            'rank_reports':reports,'input_sha256':sha(source),'model':model,'inference_cards':2,
            'note':'两卡独立分片推理，非DDP反向；随后完整分母CPU评分。'})
    metrics=dest/'metrics'
    if metrics.exists() and any(metrics.iterdir()):metrics.rename(dest/f'failed_metrics_{int(time.time())}')
    scoring=time.time()
    execute([ROOT/'evaluation/evaluate_sql.py','--split',split,'--predictions',dest/'predictions.jsonl','--output-dir',metrics,'--timeout','10'],dest/'evaluation.log')
    result=read(metrics/'summary.json');assert result['total']==len(expected) and result['missing_prediction_count']==0
    metadata=read(dest/'run_config.json');metadata['cpu_scoring_seconds']=time.time()-scoring;save(dest/'run_config.json',metadata)
    # 合并文件与最终逐题评分已覆盖内容，删除重复gold与分片预测，保留分片资源记录。
    for rank in range(2):
        for f in ['evaluation_gold.jsonl','predictions.jsonl']:
            duplicate=dest/f'rank_{rank}'/f
            if duplicate.exists():duplicate.unlink()
    return result


def prepare_configs():
    m=read(POOL/'manifest.json');train=POOL/'train/prompts.jsonl'
    assert sha(train)==m['files_sha256']['train/prompts.jsonl']
    count=len(rows(train));assert count%2==0
    for name in ['instruct_grpo','gapo_hdi','anchored_grpo']:
        c=yaml.safe_load((ROOT/'configs/cspider/grpo/two_gpu_ddp/grpo/train.yaml').read_text())
        c.update(status='formal_two_gpu_full_quality',algorithm='grpo' if name=='instruct_grpo' else name,
            supervised_weight=.1 if name=='anchored_grpo' else 0.,report_dir=str(REPORT/name))
        c['model']['merged_base_path']=str(RAW if name=='instruct_grpo' else SFT)
        c['data'].update(train_file=str(train),manifest_file=str(POOL/'manifest.json'),manifest_key='train/prompts.jsonl')
        c['training_args'].update(output_dir=str(OUT/name/'adapter'),max_steps=count//2,per_device_train_batch_size=2,
            gradient_accumulation_steps=2,generation_batch_size=8,gradient_checkpointing=False,seed=42,data_seed=42)
        p=CONFIG/name/'train.yaml';p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():
            previous=yaml.safe_load(p.read_text())
            assert previous['data']['train_file']==str(train) and previous['training_args']['max_steps']==count//2
        else:p.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False))
    return m


def train(name):
    profile=OUT/name/'training_profile.json'
    if profile.exists() and read(profile).get('status')=='completed':return
    cfg=CONFIG/name/'train.yaml'
    for attempt in range(1,5):
        update('training',current_model=name,attempt=attempt)
        command=['-m','torch.distributed.run','--standalone','--nproc_per_node=2',ROOT/('training/run_ddp_dpo.py' if name=='dpo' else 'training/run_grpo_pilot.py'),'--config',cfg]
        log=OUT/name/f'training_attempt_{attempt}.log'
        try:
            execute(command,log,'0,1')
            assert profile.exists() and read(profile).get('status')=='completed'
            return
        except Exception:
            text=log.read_text(errors='replace');c=yaml.safe_load(cfg.read_text())
            if not any(s in text.lower() for s in ['out of memory','nonfinite','非有限','跳过更新','跳步']):raise
            # 仅在实际异常后回退；独立attempt保存失败证据，不混入成功训练统计。
            failed=OUT/name/'failed_attempts'/str(attempt);failed.mkdir(parents=True,exist_ok=True)
            for item in list((OUT/name).iterdir()):
                if item.name in {'failed_attempts',log.name} or item.name.startswith('training_attempt_'):continue
                shutil.move(str(item),str(failed/item.name))
            args=c.get('training_args',c)
            if args['per_device_train_batch_size']>1:
                args['per_device_train_batch_size']//=2;args['gradient_accumulation_steps']*=2
            elif not args.get('gradient_checkpointing',False):args['gradient_checkpointing']=True
            else:
                if name=='dpo':c['fp16_initial_scale']=512.
                else:c.setdefault('runtime',{})['fp16_initial_scale']=512.
            cfg.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False))
            save(REPORT/name/f'recovery_{attempt}.json',{'cause':text[-2500:],'actual_next_config':c,'failed_weight_not_used':True})
    raise RuntimeError('已达到有记录的恢复次数，不能伪称训练完成：'+name)


def update_document(result):
    p=ROOT/'项目汇总.md';text=p.read_text();marker='## 18．正式双V100主要路线复跑'
    if marker in text:text=text[:text.index(marker)]
    s='\n'+marker+'\n\n当前状态：'+result['status']+'。原始单卡结果保留，本轮新训练仅DPO、Instruct→GRPO、SFT→GAPO、SFT→监督锚定；DPO→RL仍是假设，未运行。\n\n'
    s+='两卡训练用torchrun DDP；推理用两进程按行下标模2拆分，合并核对完整ID后CPU执行评分。两张32GB不是单模型64GB。新RL使用全量准入题池；保留模型使用历史原数据，不伪称它们也用全量新池训练。\n\n'
    if 'data' in result:s+='本轮数据：`'+str(POOL)+'`，具体独立题数、补齐、库数、排除原因和SHA见manifest.json。\n\n'
    s+='### 双卡怎样运行\n\n训练启动方式为 `CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 training/run_grpo_pilot.py --config configs/cspider/formal_two_gpu/gapo_hdi/train.yaml`（该命令用于理解，正在运行时不要重复执行）。DPO使用相同torchrun参数，入口换为training/run_ddp_dpo.py及对应配置。每个进程独占一张卡并保存一份基座与LoRA；分别处理数据，通过NCCL同步可训练参数的梯度，再执行相同的优化器更新。基座冻结不更新。完成后核对两个rank的LoRA参数哈希一致。\n\n'
    s+='RL的G=4表示每道题采样4条SQL，不是4道题。当前生成批全局8条回答、每卡4条，使同题四答保持完整；有效回答batch=micro×梯度累积×2。实际OOM后使用micro1、累积4时，每次更新对应8条回答、2道题，2660题一轮为1330次更新、10640条采样回答。DPO的batch单位是偏好对，每对含chosen/rejected；它不能直接与RL回答batch比较。累积减少单次反向显存需求，不会把四答优势改成单答优势。\n\n'
    s+='验证与测试不反向传播，也没有梯度累积：两个独立进程各处理互斥的一半问题，合并为1034条验证预测或2147条测试预测，再统一用CPU计算EX、EM及可执行率。训练耗时、含加载的推理墙钟耗时和CPU评分耗时分别记录。\n\n'
    s+='| 模型 | 训练来源/卡数 | 验证EX | 测试复评EX |\n|---|---|---:|---:|\n'
    for name,model in models().items():
        v=result.get('validation',{}).get(name);t=result.get('test',{}).get(name)
        fmt=lambda x: f"{x['execution_match_count']}/{x['total']}（{100*x['execution_accuracy']:.2f}%）" if x else '待完成'
        s+=f"| {name} | {model['training']} | {fmt(v)} | {fmt(t)} |\n"
    s+='\n### 每组设计、参数与实际资源\n\n'
    reasons={'dpo':'验证完整质量偏好在双卡新运行下的实际生成效果；参考与策略均从冻结SFT开始。','instruct_grpo':'不做项目SFT的起点对照。','gapo_hdi':'从相同SFT起点检验鲁棒优势计算；不是DPO后RL。','anchored_grpo':'从同一SFT起点检验额外正确答案监督；不是DPO后RL。'}
    for name in NAMES:
        cfg=CONFIG/name/'train.yaml'
        if not cfg.exists():continue
        c=yaml.safe_load(cfg.read_text());args=c.get('training_args',c);prof=OUT/name/'training_profile.json';d=read(prof) if prof.exists() else {}
        train_runtime=d.get('train_metrics',{}).get('train_runtime')
        if train_runtime is None:
            train_runtime=next((r['train_runtime'] for r in d.get('logs',[]) if 'train_runtime' in r),None)
        peaks=[{'rank':r['rank'],'allocated_GiB':r['peak_allocated_gib']} for r in d.get('distributed_records',[])]
        count_text='118对训练、42对不训练，2轮' if name=='dpo' else str(result.get('data',{}).get('unique_questions','待准入'))+'道不同训练题，完整1轮'
        s+=f"- **{name}**：{reasons[name]} 数据{count_text}；配置`{cfg}`；micro={args.get('per_device_train_batch_size')}，累积={args.get('gradient_accumulation_steps')}，world_size=2，lr={args.get('learning_rate')}，r=8/alpha16/dropout0，G={'不适用' if name=='dpo' else 4}。训练状态{d.get('status','待完成')}，实际步数{d.get('global_step','待完成')}，训练循环{train_runtime}秒，入口耗时{d.get('elapsed_seconds','待完成')}秒，各卡峰值{peaks or '待完成'}。真实更新与rank一致性在`{prof}`。\n"
        for split in ['dev','test']:
            meta=EVAL/name/split/'run_config.json'
            if meta.exists():
                r=read(meta);peak=[v['peak_gpu_memory_gib'] for v in r['rank_reports']]
                s+=f"  - {split}为推理/执行评分，不是训练：{r['sample_count']}题；两卡各batch32起步，真实OOM由脚本减半；含加载生成墙钟{r['generation_wall_seconds_with_loading']:.2f}秒，CPU评分{r.get('cpu_scoring_seconds','待完成')}秒；各卡推理峰值{peak}GiB。实际batch见rank_reports。\n"
    s+='\n本轮入口：`python training/run_formal_two_gpu_experiments.py`。已启动/完成的输出禁止重复覆盖，队列支持按完成标记恢复；不根据测试挑模型或改参数。旧测试已使用，本轮叫统一复评而非新盲测。保留的普通二元/三档/结构RL用488题和128步，新GAPO/监督锚定用2660题和1330步，故不能把新旧分差单独归因算法或卡数；仅同轮GAPO与锚定共用RL预算，额外监督成本仍不同。历史源码/冻结主模型未覆盖，真实数据未证明的收益不编造。\n'
    p.write_text(text.rstrip()+'\n\n'+s)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        STATE.update(status='running',pid=os.getpid(),started_unix=time.time(),estimated_hours=[8,16],single_seed=42)
        update('baseline_validation')
        result=read(REPORT/'results.json') if (REPORT/'results.json').exists() else {'status':'running','validation':{},'test':{}}
        try:
            result['validation']['instruct']=infer('instruct','dev',models()['instruct']);save(REPORT/'results.json',result)
            update('preparing_full_data')
            execute([ROOT/'preprocessing/prepare_full_grpo_data.py'],OUT/'data_preparation.log')
            result['data']=prepare_configs()
            # DPO入口定义由独立实现提供；参数与来源在启动前固定。
            preferences=DATA/'datasets/processed/cspider_preferences/quality_reviewed_v1'
            dpo={'model_path':str(RAW),'starting_adapter':str(DATA/'frozen/cspider/sft_reference/adapter'),
                'train_file':str(preferences/'train_preference.json'),'manifest_file':str(preferences/'manifest.json'),
                'expected_training_pairs':118,'report_dir':str(REPORT/'dpo'),'beta':.1,'fp16_initial_scale':8192.,
                'training_args':{'per_device_train_batch_size':1,'gradient_accumulation_steps':1,
                    'learning_rate':5e-6,'num_train_epochs':2,'max_length':3072,'beta':.1,
                    'output_dir':str(OUT/'dpo/adapter'),'lr_scheduler_type':'cosine','warmup_ratio':.1,'max_grad_norm':1.,
                    'fp16':True,'bf16':False,'gradient_checkpointing':False,'seed':42}}
            cfg=CONFIG/'dpo/train.yaml';cfg.parent.mkdir(parents=True,exist_ok=True)
            if not cfg.exists():cfg.write_text(yaml.safe_dump(dpo,allow_unicode=True,sort_keys=False))
            save(REPORT/'protocol.json',{'models':models(),'new_training':NAMES,'data':result['data'],
                'policy':'单种子；保留指定单卡权重；DPO后RL不训练不评分；测试前冻结所有配置。',
                'config_sha256':{n:sha(CONFIG/n/'train.yaml') for n in NAMES},'evaluation_eos':151645,
                'validation_rows':1034,'test_rows':2147,'test_is_reassessment_not_new_blind_test':True})
            update_document(result)
            for name in NAMES:
                train(name);save(REPORT/'results.json',result);update_document(result)
            # 全部训练结束后先完成全部开发验证，再冻结权重身份、统一测试复评。
            for name,model in models().items():
                if name in result['validation']:continue
                update('validation_generation_and_scoring',current_model=name)
                result['validation'][name]=infer(name,'dev',model);save(REPORT/'results.json',result);update_document(result)
            save(REPORT/'frozen_before_test.json',{'weights':{n:sha(Path(m['adapter'])/'adapter_model.safetensors') if m['adapter'] else None for n,m in models().items()},'test_based_retuning':False})
            for name,model in models().items():
                update('test_reassessment_generation_and_scoring',current_model=name)
                result['test'][name]=infer(name,'test',model);save(REPORT/'results.json',result);update_document(result)
            result.update(status='completed',elapsed_seconds=time.time()-STATE['started_unix'])
            save(REPORT/'results.json',result);update_document(result);update('completed',status='completed',elapsed_seconds=result['elapsed_seconds'])
            # 只清理已成功重跑替代的失败权重，不清除错误日志与回退记录。
            for name in NAMES:
                failed=OUT/name/'failed_attempts'
                if failed.exists():shutil.rmtree(failed)
        except Exception:
            update('failed',status='failed',error=traceback.format_exc());raise
    (OUT/'runner.lock').unlink(missing_ok=True)


if __name__=='__main__':
    if '--finalize-when-complete' in sys.argv:
        # 只等待和整理现有结果，不占用GPU，也不重新启动训练。
        while True:
            state=read(REPORT/'progress.json')
            raw_profile=OUT/'instruct_grpo/training_profile.json'
            if raw_profile.exists() and read(raw_profile).get('status')=='completed':
                # 沿用本轮正式训练已成功的micro/累积，不对后续同架构重复试失败大batch。
                actual=yaml.safe_load((CONFIG/'instruct_grpo/train.yaml').read_text())['training_args']
                for name in ['gapo_hdi','anchored_grpo']:
                    target=CONFIG/name/'train.yaml'
                    if target.exists() and not list((OUT/name).glob('training_attempt_*.log')):
                        c=yaml.safe_load(target.read_text());changed=False
                        for key in ['per_device_train_batch_size','gradient_accumulation_steps','gradient_checkpointing']:
                            if c['training_args'][key]!=actual[key]:c['training_args'][key]=actual[key];changed=True
                        if changed:
                            target.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False))
                            save(REPORT/name/'reuse_validated_runtime.json',{'source':'instruct_grpo正式成功配置','runtime':actual})
            if state.get('status')=='completed':
                result=read(REPORT/'results.json');update_document(result)
                print('完整实验结束，详细参数和实测资源已更新到项目汇总.md。',flush=True)
                break
            if state.get('status')=='failed':
                raise RuntimeError('主队列异常，保留真实失败状态，不能写成全部完成')
            time.sleep(30)
    else:main()
