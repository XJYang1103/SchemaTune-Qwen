"""定向采样训练题、固定有效信号回放比例，并完成GRPO训练与验证对照。"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save
from evaluation.audit_grpo_training_rewards import score_one
DATA=Path('/data/SchemaTune-Qwen')
SOURCE=DATA/'datasets/processed/cspider_grpo/reward_design_v1'
TARGET=DATA/'datasets/processed/cspider_grpo/signal_selection'
OUT=DATA/'outputs/cspider/grpo_signal_selection'
EVAL=DATA/'evaluations/cspider/grpo_signal_selection'
REPORT=ROOT/'experiments/cspider/grpo_signal_selection'
CONFIG=ROOT/'configs/cspider/grpo/signal_selection'
BASE=str(DATA/'frozen/cspider/grpo_sft_merged/model')


def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_rows(p,rs):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs))


def execute(command,log,gpu=None):
    log.parent.mkdir(parents=True,exist_ok=True)
    env=os.environ|{'TOKENIZERS_PARALLELISM':'false','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
    if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
    with log.open('w') as stream:
        p=subprocess.Popen([sys.executable,'-u',*map(str,command)],cwd=ROOT,env=env,
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        print('启动',p.pid,str(log),flush=True)
        code=p.wait()
    if code:raise RuntimeError('任务失败：'+str(log))


def inference_config(input_path,gpu,adapter=None,sampling=False):
    c={'model_path':BASE,'data_file':str(input_path),'gpu_index':gpu,'dtype':'float16',
       'attn_implementation':'eager','max_new_tokens':512,'do_sample':sampling,
       'seed':42+gpu if sampling else 42,'use_model_defaults':False,
       'batch_size':8 if sampling else 32,'run_kind':'grpo_signal_selection'}
    if sampling:c.update(temperature=0.8,top_p=0.95,top_k=0)
    if adapter:c['adapter_path']=str(adapter)
    return c


def sample():
    assert not (TARGET/'candidate_prompts.jsonl').exists(),'候选已存在，禁止覆盖'
    old=DATA/'datasets/processed/cspider_grpo/reward_difficulty_audit/prompts.jsonl'
    excluded={r['id'] for p in [old,SOURCE/'pilot/prompts.jsonl'] for r in rows(p)}
    available=[r for r in rows(SOURCE/'training/prompts.jsonl')
               if r['id'] not in excluded and r['reference_review_tier']=='previous_model_assisted_review']
    # 仅用训练SQL的结构定向取样，不读取验证预测来选题。
    random.Random(20261209).shuffle(available)
    available.sort(key=lambda r:-(2*bool(re.search(r'\bJOIN\b',r['reference_sql'],re.I))+
        bool(re.search(r'\bGROUP BY\b',r['reference_sql'],re.I))+
        (len(re.findall(r'\bSELECT\b',r['reference_sql'],re.I))>1)))
    selected=available[:192]
    write_rows(TARGET/'candidate_prompts.jsonl',selected)
    save(TARGET/'sampling_manifest.json',{'source':str(SOURCE/'training/prompts.jsonl'),
        'source_sha256':sha(SOURCE/'training/prompts.jsonl'),'previous_audit_sha256':sha(old),
        'candidate_count':len(selected),'available_reviewed':len(available),
        'selection':'历史辅助审阅通过、未做pilot或上轮诊断的题，优先JOIN/分组/嵌套；结构分层诊断，不估计总体成绩',
        'test_or_validation_used':False,'weights_updated':False,'seed':20261209})
    jobs=[]
    for gpu in [0,1]:
        expanded=[]
        for row in sorted(selected[gpu::2],key=lambda r:len(r['prompt'][1]['content'])):
            for index in range(4):
                expanded.append({'id':row['id']+f'_sample_{index}','source_id':row['id'],
                    'db_id':row['db_id'],'instruction':row['prompt'][0]['content'],
                    'input':row['prompt'][1]['content'],'output':row['reference_sql']})
        p=TARGET/f'sampling/gpu_{gpu}/inference_samples.jsonl';write_rows(p,expanded)
        cfg=CONFIG/f'sampling/gpu_{gpu}/inference.json';save(cfg,inference_config(p,gpu,sampling=True))
        jobs.append((gpu,cfg,EVAL/f'sampling/gpu_{gpu}'))
    save(REPORT/'progress.json',{'status':'sampling','pid':os.getpid(),'questions':192,'responses':768})
    with ThreadPoolExecutor(max_workers=2) as pool:
        fs=[pool.submit(execute,[ROOT/'inference/predict_sql.py','--config',cfg,'--output-dir',out],
            EVAL/f'sampling/gpu_{gpu}.log',gpu) for gpu,cfg,out in jobs]
        for f in fs:f.result()
    predictions=[r for _,_,out in jobs for r in rows(out/'predictions.jsonl')]
    assert len(predictions)==len({r['id'] for r in predictions})==768
    lookup={r['id']:r for r in selected}
    with ProcessPoolExecutor(max_workers=4) as pool:
        details=list(pool.map(score_one,[(lookup[r['id'].rsplit('_sample_',1)[0]],r) for r in predictions]))
    write_rows(EVAL/'sampling/details.jsonl',details)
    save(REPORT/'progress.json',{'status':'sampling_completed','responses':len(details),'next':'reference_review'})
    print('定向采样和评分完成',Counter(r.get('category','scoring_error') for r in details),flush=True)


def prepare_training():
    from transformers import AutoTokenizer
    review=read(TARGET/'reference_review.json')
    excluded=set(review['excluded_ids'])
    manual=set(review['additional_accepted_ids'])
    old=DATA/'datasets/processed/cspider_grpo/reward_difficulty_audit/prompts.jsonl'
    all_questions=rows(old)+rows(TARGET/'candidate_prompts.jsonl')
    traces=rows(DATA/'evaluations/cspider/grpo_reward_difficulty/details.jsonl')+rows(EVAL/'sampling/details.jsonl')
    tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    kept=[];informative=[];audit=[]
    for q in all_questions:
        identifier=q['id'];ds=[d for d in traces if d['source_id']==identifier]
        reasons=[]
        if identifier in excluded:reasons.append(review['excluded_ids'][identifier])
        if q['reference_review_tier']!='previous_model_assisted_review' and identifier not in manual:
            reasons.append('未完成本轮或历史语义辅助审阅')
        if len(ds)!=4 or any(d['scoring_status']!='ok' for d in ds):reasons.append('评分不完整或参考执行异常')
        length=len(tokenizer.apply_chat_template(q['prompt'],tokenize=True,add_generation_prompt=True))
        if length>3072:reasons.append('原样完整Schema超过固定3072token预算，不截断')
        if reasons:
            audit.append({'id':identifier,'decision':'excluded','reasons':reasons});continue
        # 保留原始题意与参考，只调整采样频率；同组至少一条匹配且至少一条不匹配。
        positives=sum(d['execution_match'] for d in ds)
        q=q|{'selection_initial_execution_matches':positives,'sampling_prompt_tokens':length}
        kept.append(q)
        if 0<positives<4:informative.append(q)
    assert len(informative)>=16,'可靠有效题太少，继续定向取样而非强行正式训练'
    background=[q for q in kept if q['id'] not in {r['id'] for r in informative}]
    rng=random.Random(42)
    ordinary=(kept*((1024+len(kept)-1)//len(kept)))[:1024];rng.shuffle(ordinary)
    focus=[]
    for pool,n in [(informative,768),(background,256)]:
        part=(pool*((n+len(pool)-1)//len(pool)))[:n];rng.shuffle(part);focus+=part
    rng.shuffle(focus)
    manifest={'status':'frozen_for_paired_training','unique_eligible_questions':len(kept),
        'initial_informative_questions':len(informative),'background_questions':len(background),
        'training_rows_per_arm':1024,'focused_replay_informative_rows':768,
        'initial_informative_ids':[r['id'] for r in informative],
        'selection_policy':'同一可靠候选池，普通组近似均匀回放；定向组75%部分匹配题+25%背景；不是新增1024道题',
        'reference_review_sha256':sha(TARGET/'reference_review.json'),
        'sampling_details_sha256':sha(EVAL/'sampling/details.jsonl'),
        'no_validation_or_test_used_for_training_selection':True,'files_sha256':{}}
    for name,rs in [('ordinary',ordinary),('focused',focus)]:
        p=TARGET/name/'prompts.jsonl';write_rows(p,rs);manifest['files_sha256'][name+'/prompts.jsonl']=sha(p)
        manifest[name+'_initial_informative_fraction']=sum(r['id'] in set(manifest['initial_informative_ids']) for r in rs)/len(rs)
    write_rows(TARGET/'selection_audit.jsonl',audit)
    save(TARGET/'manifest.json',manifest)
    for name in ['ordinary','focused']:
        c=yaml.safe_load((ROOT/'configs/cspider/grpo/pilot/tiered/train.yaml').read_text())
        c['status']='frozen_paired_signal_selection';c['report_dir']=str(REPORT/name)
        c['data'].update(train_file=str(TARGET/name/'prompts.jsonl'),manifest_file=str(TARGET/'manifest.json'),manifest_key=name+'/prompts.jsonl')
        c['training_args'].update(output_dir=str(OUT/name/'adapter'),max_steps=128,learning_rate=1e-6,seed=42,data_seed=42)
        p=CONFIG/name/'train.yaml';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False))
    save(REPORT/'protocol.json',{'data_manifest':str(TARGET/'manifest.json'),'data_manifest_sha256':sha(TARGET/'manifest.json'),
        'model':BASE,'reference':'same merged-SFT, newLoRA disabled','reward':'tiered_1_0.1_0',
        'axis':'uniform_vs_75_percent_initially_informative_question_replay',
        'max_steps_per_arm':128,'nominal_response_budget_per_arm':2048,
        'hypothesis':'提高组内奖励差异及有效梯度更新比例；泛化效果需完整验证',
        'evaluation':'1034题验证+预先定义703题子集，固定greedy，batch32+OOM回退',
        'stop_rule':'先做这两组；信号问题解决后以验证效果决定是否继续，不无限用测试调参。',
        'learning_rate':1e-6,'beta':0.02,'source_sha256':sha(Path(__file__)),
        'training_source_sha256':sha(ROOT/'training/run_grpo_pilot.py')})
    print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)


def evaluate(name,gpu,adapter=None):
    output=EVAL/name/'validation'
    cfg=CONFIG/name/'inference.json'
    save(cfg,inference_config(DATA/'datasets/processed/cspider_reference_checked/validation/reference.jsonl',gpu,adapter))
    execute([ROOT/'inference/predict_sql.py','--config',cfg,'--output-dir',output],EVAL/name/'inference.log',gpu)
    execute([ROOT/'evaluation/evaluate_sql.py','--split','dev','--predictions',output/'predictions.jsonl',
        '--output-dir',output/'metrics','--timeout','10'],EVAL/name/'evaluation.log')
    return read(output/'metrics/summary.json')


def run():
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (REPORT/'results.json').exists(),'正式结果已存在，禁止覆盖'
        started=time.time()
        save(REPORT/'progress.json',{'status':'training_and_baseline','pid':os.getpid(),'started_unix':started})
        def train_arm(name,gpu):
            execute([ROOT/'training/run_grpo_pilot.py','--config',CONFIG/name/'train.yaml'],OUT/name/'training.log',gpu)
            return evaluate(name,gpu,OUT/name/'adapter')
        def baseline_then_ordinary():
            baseline=evaluate('sft_baseline',0)
            return baseline,train_arm('ordinary',0)
        with ThreadPoolExecutor(max_workers=2) as pool:
            a=pool.submit(baseline_then_ordinary);b=pool.submit(train_arm,'focused',1)
            baseline,ordinary=a.result();focused=b.result()
        results={'status':'completed','elapsed_seconds':round(time.time()-started,2),
                 'sft_baseline':baseline,'ordinary':ordinary,'focused':focused,'training_profiles':{}}
        for name in ['ordinary','focused']:
            profile=read(OUT/name/'training_profile.json')
            points=[r['frac_reward_zero_std'] for r in profile['logs'] if 'frac_reward_zero_std' in r]
            results['training_profiles'][name]={'elapsed_seconds':profile['elapsed_seconds'],
                'global_step':profile['global_step'],'peak_allocated_gib':profile['peak_allocated_gib'],
                'mean_informative_group_fraction':1-sum(points)/len(points),
                'optimizer_skipped_updates':sum(r['optimizer_step_skipped'] for r in profile['optimizer_updates'])}
        base={r['id']:r for r in rows(EVAL/'sft_baseline/validation/metrics/details.jsonl')}
        for name in ['ordinary','focused']:
            records=rows(EVAL/name/'validation/metrics/details.jsonl')
            results[name+'_versus_sft']={
                'fixed':sum(not base[r['id']]['execution_match'] and r['execution_match'] for r in records),
                'regressed':sum(base[r['id']]['execution_match'] and not r['execution_match'] for r in records)}
        save(REPORT/'results.json',results)
        save(REPORT/'progress.json',{'status':'completed','elapsed_seconds':results['elapsed_seconds']})
        print('正式训练与验证全部完成',flush=True)


def learning_rate_followup(reward_and_replay=False):
    import fcntl
    import traceback
    OUT.mkdir(parents=True,exist_ok=True)
    prefix='reward_and_replay' if reward_and_replay else 'learning_rate'
    target=REPORT/(prefix+'_results.json')
    with (OUT/(prefix+'_runner.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not target.exists(),'学习率对照已有结果，禁止重复覆盖'
        names=[('binary_reward',0),('focused_35_percent',1)] if reward_and_replay else [('learning_rate_3e_minus6',0),('learning_rate_1e_minus5',1)]
        protocol={'status':'running','pid':os.getpid(),'started_unix':time.time(),
            'axis':'仅提高学习率，其余沿用75%有效题回放、三档奖励和128步',
            'hypothesis':'原1e-6模型相对SFT仅出现三道执行退步、未修复题，检查更新强度是否不足。假设而非已证实根因。',
            'data_manifest_sha256':sha(TARGET/'manifest.json'),'baseline':'sft_baseline',
            'previous_focused_model':'focused','configs':{n:sha(CONFIG/n/'train.yaml') for n,_ in names},
            'validation_reused_for_development':True,'test_not_used':True,'source_sha256':sha(Path(__file__))}
        if reward_and_replay:
            protocol.update(axis='两项分别对照已完成的tiered/75%/1e-5/128步：binary只改奖励；35%组只改回放频率。',
                hypothesis='高学习率原组修复18题但退步18题，EX持平、可执行率提高；分别检验小额可执行奖励和窄题过度回放。均为待验证假设。',
                data_manifest_sha256=sha(TARGET/'reward_and_replay_manifest.json'),
                comparison_model='learning_rate_1e_minus5')
        save(REPORT/(prefix+'_protocol.json'),protocol)
        def job(name,gpu):
            # 原普通组完成验证、进程退出后才使用GPU0，不中断已有对照。
            if gpu==0:
                while not (REPORT/'results.json').exists():time.sleep(10)
            execute([ROOT/'training/run_grpo_pilot.py','--config',CONFIG/name/'train.yaml'],OUT/name/'training.log',gpu)
            return evaluate(name,gpu,OUT/name/'adapter')
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures={name:pool.submit(job,name,gpu) for name,gpu in names}
                results={name:future.result() for name,future in futures.items()}
            results.update(status='completed',elapsed_seconds=round(time.time()-protocol['started_unix'],2))
            save(target,results)
            protocol.update(status='completed',elapsed_seconds=results['elapsed_seconds'])
            save(REPORT/(prefix+'_protocol.json'),protocol)
        except Exception:
            protocol.update(status='failed',error=traceback.format_exc())
            save(REPORT/(prefix+'_protocol.json'),protocol)
            raise


if __name__=='__main__':
    if '--sample' in sys.argv:sample()
    elif '--prepare-training' in sys.argv:prepare_training()
    elif '--run' in sys.argv:run()
    elif '--learning-rate-followup' in sys.argv:learning_rate_followup()
    elif '--reward-and-replay-followup' in sys.argv:learning_rate_followup(True)
    else:raise SystemExit('需要 --sample / --prepare-training / --run / --learning-rate-followup / --reward-and-replay-followup')
