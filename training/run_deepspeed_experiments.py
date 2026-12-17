"""顺序执行双卡ZeRO-3 DPO、短程工程对照、GAPO和完整验证。"""
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import time
import traceback

import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training import run_formal_two_gpu_experiments as shared
from training.run_parameter_experiments import save
OUT=Path('/data/SchemaTune-Qwen/outputs/cspider/deepspeed_zero3')
REPORT=ROOT/'experiments/cspider/deepspeed_zero3'
CONFIG=ROOT/'configs/cspider/deepspeed_zero3'
EVAL=Path('/data/SchemaTune-Qwen/evaluations/cspider/deepspeed_zero3')


def prepare():
    base=yaml.safe_load((ROOT/'configs/cspider/dpo_gapo/gapo_hdi/train.yaml').read_text())
    for name,micro,acc,ds in [('benchmark_ddp',1,4,False),('benchmark_zero3',1,4,True),
                              ('benchmark_zero3_larger_batch',2,2,True),('gapo',2,2,True)]:
        c=deepcopy(base)
        c['report_dir']=str(REPORT/name)
        c['training_args'].update(output_dir=str(OUT/name/'adapter'),
            per_device_train_batch_size=micro,gradient_accumulation_steps=acc)
        if ds:
            c['training_args']['deepspeed']=str(CONFIG/'gapo/deepspeed.json')
            c['training_args']['ds3_gather_for_generation']=True
            c['training_args']['gradient_checkpointing_kwargs']={'use_reentrant':True}
        if name.startswith('benchmark'):
            c['engineering_stop_steps']=32
        else:
            c['model'].update(starting_sft_adapter=str(OUT/'dpo/adapter'),
                merged_base_path=str(OUT/'dpo_merged/model'),
                initialization='merge_zero3_dpo_then_attach_new_lora',
                reference_name='关闭新LoRA后的本轮ZeRO-3 DPO合并起点')
        c['distributed_note']=f"{'ZeRO-3' if ds else 'DDP'}；micro{micro}×acc{acc}×2=8回答；G4。"
        path=CONFIG/name/'train.yaml';path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():path.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False))


def train(name):
    target=OUT/name
    profile=target/'training_profile.json'
    if profile.exists() and shared.read(profile).get('status')=='completed':return
    cfg=CONFIG/name/'train.yaml'
    for attempt in range(1,6):
        log=target/f'training_attempt_{attempt}.log'
        if log.exists():continue
        c=yaml.safe_load(cfg.read_text())
        shared.update('training',current_model=name,attempt=attempt)
        entry='run_ddp_dpo.py' if name=='dpo' else 'run_grpo_pilot.py'
        try:
            shared.execute(['-m','torch.distributed.run','--standalone','--nproc_per_node=2',
                            ROOT/'training'/entry,'--config',cfg],log,'0,1')
            assert profile.exists() and shared.read(profile)['status']=='completed'
            return
        except Exception:
            text=log.read_text(errors='replace')
            if not any(s in text.lower() for s in ['out of memory','跳步','跳过更新']):raise
            save(REPORT/name/f'recovery_{attempt}.json',{'cause':text[-3500:],
                                                       'failed_weights_not_used':True,'config':c})
            # 保留失败日志，只清理本轮失败的Adapter及生成轨迹，避免重试混入计数。
            for item in target.iterdir():
                if item.is_dir() and item.name=='adapter':shutil.rmtree(item)
                elif item.name.startswith(('reward_trace','advantage_trace','identity','progress')):item.unlink()
            args=c['training_args']
            if 'out of memory' in text.lower() and args['per_device_train_batch_size']>1:
                args['per_device_train_batch_size']//=2;args['gradient_accumulation_steps']*=2
            elif '跳步' in text or '跳过更新' in text:
                if args.get('deepspeed'):
                    d=shared.read(Path(args['deepspeed']))
                    d['fp16']['initial_scale_power']=max(0,d['fp16']['initial_scale_power']-4)
                    own=CONFIG/name/'deepspeed.json';save(own,d);args['deepspeed']=str(own)
                else:c.setdefault('runtime',{})['fp16_initial_scale']=512.
            else:raise
            cfg.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False))
    raise RuntimeError('已达到本轮有记录的恢复次数')


def benchmark_summary():
    result={}
    for name in ['benchmark_ddp','benchmark_zero3','benchmark_zero3_larger_batch']:
        p=shared.read(OUT/name/'training_profile.json')
        ranks=p['distributed_records']
        steps=list(zip(*(r['step_measurements'][4:] for r in ranks)))
        seconds=[max(r['seconds'] for r in pair) for pair in steps]
        tokens=sum(sum(r['generated_tokens'] for r in pair) for pair in steps)
        answers=sum(sum(r['generated_responses'] for r in pair) for pair in steps)
        result[name]={'mean_update_seconds':statistics.mean(seconds),
            'median_update_seconds':statistics.median(seconds),
            'generated_tokens_per_update_wall_second':tokens/sum(seconds),
            'responses_per_update_wall_second':answers/sum(seconds),
            'peak_allocated_gib_by_rank':[r['peak_allocated_gib'] for r in ranks],
            'nvml_process_peak_gib_by_rank':[r['nvml_process_peak_gib'] for r in ranks],
            'actual_config':yaml.safe_load((CONFIG/name/'train.yaml').read_text()),
            'note':'前4步预热另报；吞吐包含更新/生成/执行奖励，采样长度可能不同；非纯生成吞吐'}
    save(REPORT/'benchmark_results.json',result)
    return result


def document(result):
    path=REPORT/'plan.md'
    text=path.read_text()
    marker='<!-- actual-results -->'
    if marker in text:text=text[:text.index(marker)]
    lines=[marker, '**实际执行记录**', '', '当前状态 '+result.get('status','running')+'。', '',
           '| 模型 | 验证EX | 703题子集EX | 可执行率 |', '|---|---:|---:|---:|']
    for name in ['dpo','dpo_merged','gapo']:
        m=result.get('validation',{}).get(name)
        if not m:lines.append('| '+name+' | 待完成 | 待完成 | 待完成 |');continue
        sub=m['reliable_execution_subset']
        lines.append(f"| {name} | {m['execution_match_count']}/{m['total']} | {sub['execution_match_count']}/{sub['total']} | {100*m['executable_rate']:.2f}% |")
    for name in ['dpo','gapo']:
        p=OUT/name/'training_profile.json'
        if p.exists():
            d=shared.read(p)
            peaks=[r['peak_allocated_gib'] for r in d['distributed_records']]
            lines+=['',f"{name} 已完成 {d['global_step']} 次更新，入口耗时 {d['elapsed_seconds']:.1f} 秒，两卡峰值已分配显存 {peaks} GiB。"]
    if result.get('error'):lines+=['', '运行异常已保存到results.json，需要解决后继续，不将待完成阶段作为成绩。']
    path.write_text(text.rstrip()+'\n\n'+'\n'.join(lines)+'\n')


def main():
    os.environ.update(CUDA_HOME='/data/SchemaTune-Qwen/environment/cuda-12.4')
    os.environ['PATH']=os.environ['CUDA_HOME']+'/bin:'+os.environ['PATH']
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        shared.OUT=OUT;shared.REPORT=REPORT;shared.CONFIG=CONFIG;shared.EVAL=EVAL
        shared.STATE.update(status='running',pid=os.getpid(),started_unix=time.time())
        result=shared.read(REPORT/'results.json') if (REPORT/'results.json').exists() else {'status':'running','validation':{}}
        result.update(status='running')
        result.pop('error',None)
        save(REPORT/'results.json',result)
        try:
            document(result)
            prepare()
            train('dpo')
            train('benchmark_ddp')
            train('benchmark_zero3_larger_batch')
            # 生成/参考切换修复会改变通信开销，两组ZeRO-3必须使用相同缓存策略。
            cfg1=CONFIG/'benchmark_zero3/train.yaml'
            c1=yaml.safe_load(cfg1.read_text())
            if not c1.get('runtime',{}).get('zero3_disable_trace_cache'):
                previous=OUT/'benchmark_zero3/before_trace_cache_fix'
                previous.mkdir(parents=True,exist_ok=True)
                for item in list((OUT/'benchmark_zero3').iterdir()):
                    if item.name=='before_trace_cache_fix':continue
                    if item.name=='adapter':shutil.rmtree(item)
                    else:shutil.move(str(item),str(previous/item.name))
                c1.setdefault('runtime',{})['zero3_disable_trace_cache']=True
                cfg1.write_text(yaml.safe_dump(c1,allow_unicode=True,sort_keys=False))
            train('benchmark_zero3')
            result['benchmark']=benchmark_summary();save(REPORT/'results.json',result);document(result)
            # 正式GAPO复用短程候选实际通过的micro/累积，避免重新测显存。
            actual=yaml.safe_load((CONFIG/'benchmark_zero3_larger_batch/train.yaml').read_text())['training_args']
            cfg=CONFIG/'gapo/train.yaml';c=yaml.safe_load(cfg.read_text())
            for key in ['per_device_train_batch_size','gradient_accumulation_steps']:c['training_args'][key]=actual[key]
            cfg.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False))
            shared.update('merging_new_dpo')
            shared.execute([Path(__file__),'--merge'],OUT/'merge.log','0')
            train('gapo')
            save(REPORT/'frozen_before_evaluation.json',{
                'dpo_sha256':shared.sha(OUT/'dpo/adapter/adapter_model.safetensors'),
                'gapo_sha256':shared.sha(OUT/'gapo/adapter/adapter_model.safetensors'),
                'test_used_for_selection':False})
            models={'dpo':{'base':str(shared.RAW),'adapter':str(OUT/'dpo/adapter')},
                    'dpo_merged':{'base':str(OUT/'dpo_merged/model'),'adapter':None},
                    'gapo':{'base':str(OUT/'dpo_merged/model'),'adapter':str(OUT/'gapo/adapter')}}
            for name,model in models.items():
                shared.update('validation',current_model=name)
                result['validation'][name]=shared.infer(name,'dev',model)
                save(REPORT/'results.json',result);document(result)
            a={r['id']:r for r in shared.rows(EVAL/'dpo_merged/dev/metrics/details.jsonl')}
            b={r['id']:r for r in shared.rows(EVAL/'gapo/dev/metrics/details.jsonl')}
            assert a.keys()==b.keys()
            result['gapo_vs_matched_dpo']={
                'fixed':sum(a[k]['execution_match']==0 and b[k]['execution_match']==1 for k in a),
                'regressed':sum(a[k]['execution_match']==1 and b[k]['execution_match']==0 for k in a)}
            result.update(status='completed',elapsed_seconds=time.time()-shared.STATE['started_unix'])
            save(REPORT/'results.json',result);document(result)
            for name in ['benchmark_ddp','benchmark_zero3','benchmark_zero3_larger_batch']:
                shutil.rmtree(OUT/name/'adapter',ignore_errors=True)
            shared.update('completed',status='completed')
        except Exception:
            result.update(status='failed',error=traceback.format_exc())
            save(REPORT/'results.json',result);document(result);shared.update('failed',status='failed',error=result['error']);raise
    (OUT/'runner.lock').unlink(missing_ok=True)


if __name__=='__main__':
    if '--merge' in sys.argv:
        from training import run_dpo_gapo_experiment as merge_entry
        merge_entry.DPO=OUT/'dpo/adapter';merge_entry.MERGED=OUT/'dpo_merged/model';merge_entry.REPORT=REPORT
        merge_entry.merge()
    else:
        if '--wait-running-dpo' in sys.argv:
            import psutil
            active=[]
            for proc in psutil.process_iter(['pid','cmdline','create_time']):
                cmd=proc.info['cmdline'] or []
                if cmd and 'python' in Path(cmd[0]).name and 'torch.distributed.run' in cmd and 'configs/cspider/deepspeed_zero3/dpo/train.yaml' in cmd:
                    active.append(proc)
            print('等待正在运行的DPO', [p.pid for p in active], flush=True)
            save(REPORT/'progress.json',{'status':'running','stage':'initial_dpo','pid':os.getpid(),
                'training_pids':[p.pid for p in active],'updated_unix':time.time()})
            while any(p.is_running() for p in active):time.sleep(2)
        main()
