"""在同一结构均衡题池运行配对RL实验，并自动完成固定完整验证。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save
from training.run_grpo_signal_experiments import execute, inference_config

DATA=Path('/data/SchemaTune-Qwen')
SOURCE=DATA/'datasets/processed/cspider_grpo/structure_balanced_v1'
OUT=DATA/'outputs/cspider/structure_balanced_rl'
EVAL=DATA/'evaluations/cspider/structure_balanced_rl'
REPORT=ROOT/'experiments/cspider/structure_balanced_rl'
CONFIG=ROOT/'configs/cspider/grpo/structure_balanced_rl'
BASELINE=DATA/'evaluations/cspider/grpo_signal_selection/sft_baseline/validation'
NAMES=['anchored_grpo','gapo_hdi']
EXPERIMENT='structure_balanced_rl'


def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    if EXPERIMENT == 'two_gpu_ddp':
        return prepare_ddp()
    if EXPERIMENT == 'structure_partial_reward':
        return prepare_partial_rewards()
    manifest=read(SOURCE/'manifest.json')
    train=SOURCE/'train/prompts.jsonl'
    assert manifest['files_sha256']['train/prompts.jsonl']==sha(train)
    selected=rows(train)
    assert len(selected)==len({r['id'] for r in selected})
    assert all(r['id'].startswith('cspider_train_') and r['reward_eligible'] is True for r in selected)
    configs={}
    for name in NAMES:
        c=yaml.safe_load((ROOT/'configs/cspider/grpo/signal_selection/binary_reward/train.yaml').read_text())
        c.update(status='frozen_structure_balanced_experiment',algorithm=name,
            supervised_weight=0.1 if name=='anchored_grpo' else 0.0,
            reload_via_full_evaluation=True,report_dir=str(REPORT/name))
        c['data'].update(train_file=str(train),manifest_file=str(SOURCE/'manifest.json'),manifest_key='train/prompts.jsonl')
        c['training_args'].update(output_dir=str(OUT/name/'adapter'),max_steps=128,
            learning_rate=1e-5,seed=42,data_seed=42)
        p=CONFIG/name/'train.yaml';p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False))
        configs[name]={'path':str(p),'sha256':sha(p)}
        inf=CONFIG/name/'inference.json'
        save(inf,inference_config(DATA/'datasets/processed/cspider_reference_checked/validation/reference.jsonl',NAMES.index(name),OUT/name/'adapter'))
    protocol={'status':'frozen_before_training','starting_model':read(ROOT/'experiments/cspider/grpo_pilot/merge/summary.json')['merged_base'],
        'frozen_reference':'each new LoRA disabled returns to same merged-SFT',
        'data_manifest':str(SOURCE/'manifest.json'),'data_manifest_sha256':sha(SOURCE/'manifest.json'),
        'distinct_training_questions':len(selected),'configs':configs,
        'common_rl_budget':{'updates':128,'sampled_responses':2048,'group_size':4,
            'question_occurrences':512,'learning_rate':1e-5,'beta':0.02,'seed':42},
        'supervision_note':'A在每次RL微批附加0.1权重的原题参考SQL token平均NLL；额外监督token/前向数与实际耗时单报。B无此监督。',
        'comparison_limit':'两种候选pipeline共用数据和RL预算，但监督目标不同。相对旧GRPO还改变数据；不能将分差归因为GAPO单项因果收益。',
        'evaluation':'相同完整1034题和预先定义703题子集；greedy batch32末批10；先前同基座SFT基线复用，不另跑GPU自检。',
        'baseline_predictions_sha256':sha(BASELINE/'predictions.jsonl'),
        'primary_metric':'full_validation_execution_match_count',
        'test_used':False,'new_blind_test':False,
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'training/run_grpo_pilot.py',ROOT/'training/sql_policy_trainers.py',ROOT/'preprocessing/prepare_sql_structure_balanced_data.py',ROOT/'rewards/sql_execution_reward.py',ROOT/'evaluation/evaluate_sql.py']}}
    save(REPORT/'protocol.json',protocol)
    return protocol


def prepare_partial_rewards():
    """冻结已离线检查的奖励单变量对照，不覆盖历史配置。"""
    train=SOURCE/'train/prompts.jsonl'
    assert read(SOURCE/'manifest.json')['files_sha256']['train/prompts.jsonl']==sha(train)
    configs={};comparable=[]
    for name in NAMES:
        path=CONFIG/name/'train.yaml';c=yaml.safe_load(path.read_text())
        assert c['data']['train_file']==str(train)
        assert c['reward']['mode']==('tiered' if name=='executable_control' else 'structured')
        assert c['training_args']['max_steps']==128 and c['training_args']['num_generations']==4
        assert Path(c['training_args']['output_dir'])==OUT/name/'adapter'
        assert not (OUT/name/'adapter/adapter_model.safetensors').exists(),'已有权重，禁止覆盖'
        c['status']='frozen_before_training'
        path.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False))
        configs[name]={'path':str(path),'sha256':sha(path)}
        args=dict(c['training_args']);args.pop('output_dir')
        comparable.append((c['model'],c['data'],args,c['algorithm'],c['supervised_weight']))
        inf=inference_config(DATA/'datasets/processed/cspider_reference_checked/validation/reference.jsonl',NAMES.index(name),OUT/name/'adapter')
        inf.update(model_path=c['model']['merged_base_path'],eos_token_id_override=151645)
        save(CONFIG/name/'inference.json',inf)
    assert comparable[0]==comparable[1],'奖励对照的共同训练条件不一致'
    assert len(rows(train))==488
    protocol={'status':'frozen_before_training','experiment':EXPERIMENT,
        'comparison':'可执行三档1/0.1/0 vs 可执行+结构1/(0.1+0.2*S)/0；仅改奖励，不加监督锚、不改优势或采样。',
        'configs':configs,'training_data_sha256':sha(train),'distinct_training_questions':488,
        'common_rl_budget':{'updates':128,'sampled_responses':2048,'question_occurrences':512,
            'group_size':4,'seed':42,'learning_rate':1e-5,'beta':0.02},
        'reference':'同一合并SFT，关闭新LoRA即冻结参考策略',
        'evaluation':'1034题及预定703来源一致子集，greedy/FP16/eager/batch32，EOS151645；项目EX。',
        'baseline_predictions_sha256':sha(BASELINE/'predictions.jsonl'),
        'reuse_binary_control':'experiments/cspider/starting_point_comparison/results.json models.sft_grpo',
        'test_used':False,'new_blind_test':False,'estimated_minutes':[45,75],
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'training/run_grpo_pilot.py',
            ROOT/'rewards/sql_execution_reward.py',ROOT/'rewards/sql_structure_similarity.py',
            ROOT/'inference/predict_sql.py',ROOT/'evaluation/evaluate_sql.py']}}
    save(REPORT/'protocol.json',protocol)
    return protocol


def prepare_ddp():
    """双卡演示保持单卡的全局回答预算，而非默认扩大batch。"""
    path=CONFIG/'grpo/train.yaml';c=yaml.safe_load(path.read_text())
    args=c['training_args'];train=Path(c['data']['train_file'])
    assert args['per_device_train_batch_size']*args['gradient_accumulation_steps']*2==16
    assert len(rows(train))==488 and sha(train)==read(SOURCE/'manifest.json')['files_sha256']['train/prompts.jsonl']
    inf=inference_config(DATA/'datasets/processed/cspider_reference_checked/validation/reference.jsonl',0,OUT/'grpo/adapter')
    inf.update(model_path=c['model']['merged_base_path'],eos_token_id_override=151645)
    save(CONFIG/'grpo/inference.json',inf)
    p={'status':'frozen_before_training','experiment':EXPERIMENT,'world_size':2,
        'backend':'DDP/NCCL, torchrun two processes','training_questions':488,'training_databases':109,
        'global_effective_response_batch':16,'num_generations':4,'updates':128,'sampled_responses':2048,
        'generation_batch_global':8,'generation_batch_per_rank':4,
        'control':'单卡SFT起点GRPO，micro1/累积16；双卡micro1/累积8，全局预算相同。',
        'limits':'分布式调度和采样随机序列会变化，不承诺逐位重现或双卡提升EX；没有新增种子稳定性结论。',
        'train_sha256':sha(train),'config_sha256':sha(path),'estimated_minutes':[30,60],
        'test_used':False,'source_sha256':{str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__),ROOT/'training/run_grpo_pilot.py',ROOT/'rewards/sql_execution_reward.py']}}
    save(REPORT/'protocol.json',p)
    return p


def run_model(name,gpu):
    command=[ROOT/'training/run_grpo_pilot.py','--config',CONFIG/name/'train.yaml']
    if EXPERIMENT=='two_gpu_ddp':
        execute(['-m','torch.distributed.run','--standalone','--nproc_per_node=2',*command],OUT/name/'training.log')
    else:
        execute(command,OUT/name/'training.log',gpu)
    execute([ROOT/'inference/predict_sql.py','--config',CONFIG/name/'inference.json',
        '--output-dir',EVAL/name/'validation'],EVAL/name/'inference.log',gpu)
    execute([ROOT/'evaluation/evaluate_sql.py','--split','dev','--predictions',EVAL/name/'validation/predictions.jsonl',
        '--output-dir',EVAL/name/'validation/metrics','--timeout','10'],EVAL/name/'evaluation.log')
    return read(EVAL/name/'validation/metrics/summary.json')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (REPORT/'progress.json').exists(),'已有实验记录，先检查，禁止重复启动'
        protocol=prepare();started=time.time()
        state={'status':'training','pid':os.getpid(),'started_unix':started,'estimated_minutes':protocol.get('estimated_minutes',[60,100]),
            'protocol':str(REPORT/'protocol.json')}
        save(REPORT/'progress.json',state)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures={name:pool.submit(run_model,name,gpu) for gpu,name in enumerate(NAMES)}
                metrics={name:f.result() for name,f in futures.items()}
            baseline=read(BASELINE/'metrics/summary.json')
            base_details={r['id']:r for r in rows(BASELINE/'metrics/details.jsonl')}
            result={'status':'completed','elapsed_seconds':round(time.time()-started,2),
                'baseline':baseline,'models':{},'test_used':False,'protocol_sha256':sha(REPORT/'protocol.json')}
            for name in NAMES:
                m=metrics[name];profile=read(OUT/name/'training_profile.json')
                ds=rows(EVAL/name/'validation/metrics/details.jsonl')
                assert m['total']==len(ds)==1034 and m['gold_sha256']==baseline['gold_sha256'] and m['missing_prediction_count']==0
                fixed=[d for d in ds if d['execution_match'] and not base_details[d['id']]['execution_match']]
                regressed=[d for d in ds if not d['execution_match'] and base_details[d['id']]['execution_match']]
                result['models'][name]={'metrics':m,'fixed':len(fixed),'regressed':len(regressed),
                    'subset_fixed':sum(d['reference_quality']['execution_eligible'] for d in fixed),
                    'subset_regressed':sum(d['reference_quality']['execution_eligible'] for d in regressed),
                    'training_profile':profile,'adapter_sha256':{p.name:sha(p) for p in (OUT/name/'adapter').glob('adapter*') if p.is_file()}}
            save(REPORT/'results.json',result)
            state.update(status='completed',elapsed_seconds=result['elapsed_seconds'])
            save(REPORT/'progress.json',state)
            for name in NAMES:
                duplicate=EVAL/name/'validation/evaluation_gold.jsonl'
                if duplicate.exists():duplicate.unlink()
            print('两组训练及完整验证完成',flush=True)
        except Exception:
            state.update(status='failed',error=traceback.format_exc())
            save(REPORT/'progress.json',state)
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--experiment',choices=['structure_balanced_rl','structure_partial_reward','two_gpu_ddp'],default='structure_balanced_rl')
    EXPERIMENT=parser.parse_args().experiment
    if EXPERIMENT=='structure_partial_reward':
        OUT=DATA/'outputs/cspider'/EXPERIMENT
        EVAL=DATA/'evaluations/cspider'/EXPERIMENT
        REPORT=ROOT/'experiments/cspider'/EXPERIMENT
        CONFIG=ROOT/'configs/cspider/grpo'/EXPERIMENT
        NAMES=['executable_control','grpo']
    elif EXPERIMENT=='two_gpu_ddp':
        OUT=DATA/'outputs/cspider'/EXPERIMENT
        EVAL=DATA/'evaluations/cspider'/EXPERIMENT
        REPORT=ROOT/'experiments/cspider'/EXPERIMENT
        CONFIG=ROOT/'configs/cspider/grpo'/EXPERIMENT
        NAMES=['grpo']
    main()
    lock=OUT/'runner.lock'
    if lock.exists() and read(REPORT/'progress.json')['status']=='completed':
        lock.unlink()
