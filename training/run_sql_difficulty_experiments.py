"""在双 V100 上依次完成难度探测、三组 DDP 训练与统一评测。"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training import run_formal_two_gpu_experiments as shared
from training.run_parameter_experiments import save

NAME = 'dpo_difficulty_sampling'
OUT = shared.DATA / 'outputs/cspider' / NAME
EVAL = shared.DATA / 'evaluations/cspider' / NAME
REPORT = ROOT / 'experiments/cspider' / NAME
CONFIG = ROOT / 'configs/cspider' / NAME
PREVIOUS = shared.DATA / 'outputs/cspider/dpo_gapo'
BASE = PREVIOUS / 'dpo_merged/model'
ORIGINAL_CONFIG = ROOT / 'configs/cspider/dpo_gapo/gapo_hdi/train.yaml'
TRAIN = shared.POOL / 'train/prompts.jsonl'
PROBE = OUT / 'probe/correct_by_question.json'
ARMS = {'gapo_uniform': 'gapo_hdi', 'gapo_difficulty': 'gapo_hdi',
        'grpo_difficulty': 'grpo'}


def probe(rank):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed
    from rewards.sql_execution_reward import make_sql_execution_reward

    output = PROBE.parent / f'rank_{rank}.json'
    data = shared.rows(TRAIN)[rank::2]
    if output.exists():
        assert set(shared.read(output)) == {row['id'] for row in data}
        return
    set_seed(42 + rank)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.float16, device_map={'': 0},
        attn_implementation='eager', local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    tokenizer.padding_side = 'left'
    assert tokenizer.eos_token_id == 151645
    cfg = GenerationConfig(max_new_tokens=512, do_sample=True,
                           temperature=0.8, top_p=0.95, top_k=0,
                           eos_token_id=151645, pad_token_id=tokenizer.pad_token_id,
                           bos_token_id=tokenizer.bos_token_id, num_return_sequences=4)
    reward = make_sql_execution_reward('binary', 151645)
    counts = {}
    batch_size = 8
    while len(counts) < len(data):
        batch = data[len(counts):len(counts) + batch_size]
        inputs = tokenizer.apply_chat_template(
            [r['prompt'] for r in batch], tokenize=True, add_generation_prompt=True,
            padding=True, return_dict=True, return_tensors='pt').to('cuda')
        try:
            with torch.inference_mode():
                completions = model.generate(**inputs, generation_config=cfg)[:, inputs['input_ids'].shape[1]:].tolist()
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
            print(f'探测遇到 OOM，每卡问题 batch 降为 {batch_size}', flush=True)
            continue
        for i, row in enumerate(batch):
            group = completions[i * 4:(i + 1) * 4]
            scores = reward(
                completions=tokenizer.batch_decode(group, skip_special_tokens=True),
                completion_ids=group, db_id=[row['db_id']] * 4,
                reference_sql=[row['reference_sql']] * 4,
                reward_eligible=[row['reward_eligible']] * 4, id=[row['id']] * 4)
            counts[row['id']] = int(sum(scores))
        if len(counts) % 64 < batch_size or len(counts) == len(data):
            print(f'难度探测 rank {rank}：{len(counts)}/{len(data)} 题', flush=True)
    save(output, counts)


def prepare_probe(data):
    if PROBE.exists():
        result = shared.read(PROBE)
        assert result['source_sha256'] == shared.sha(TRAIN)
        assert set(result['correct_by_id']) == {r['id'] for r in data}
        return result
    start = time.monotonic()
    def run(rank):
        shared.execute([Path(__file__), '--probe', rank],
                       PROBE.parent / f'rank_{rank}.log', rank)
        return shared.read(PROBE.parent / f'rank_{rank}.json')

    with ThreadPoolExecutor(max_workers=2) as pool:
        counts = {k: v for part in pool.map(run, range(2)) for k, v in part.items()}
    assert len(counts) == 2660 and set(counts) == {r['id'] for r in data}
    result = {'questions': len(data), 'sampled_responses': len(data) * 4,
              'histogram_correct_per_question': dict(Counter(counts.values())),
              'source_sha256': shared.sha(TRAIN), 'correct_by_id': counts,
              'wall_seconds': time.monotonic() - start}
    save(PROBE, result)
    return result


def prepare_configs():
    original = yaml.safe_load(ORIGINAL_CONFIG.read_text())
    assert Path(original['model']['merged_base_path']) == BASE
    for name, algorithm in ARMS.items():
        cfg = deepcopy(original)
        cfg.update(algorithm=algorithm, report_dir=str(REPORT / name))
        cfg['training_args']['output_dir'] = str(OUT / name / 'adapter')
        if name.endswith('_difficulty'):
            # 分层组允许重复题，训练后从真实日志核查覆盖。
            cfg['status'] = 'difficulty_sampling_fixed_budget'
            cfg['data'].update(difficulty_probe=str(PROBE), difficulty_probe_sha256=shared.sha(PROBE))
        path = CONFIG / name / 'train.yaml'
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))


def train(name):
    target = OUT / name
    profile = target / 'training_profile.json'
    if profile.exists() and shared.read(profile)['status'] == 'completed':
        assert (target / 'adapter/adapter_model.safetensors').exists()
        return
    cfg = CONFIG / name / 'train.yaml'
    settings = yaml.safe_load(cfg.read_text())
    # 队列续跑时保留旧日志，清理未完成轮次的计数和临时权重。
    for artifact in target.glob('*'):
        if artifact.name == 'adapter':
            shutil.rmtree(artifact)
        elif artifact.name.startswith(('reward_trace_', 'advantage_trace_', 'identity_')) or artifact.name in ('progress.json', 'training_profile.json'):
            artifact.unlink()
    for _ in range(2):
        attempt = len(list(target.glob('training_attempt_*.log'))) + 1
        log = target / f'training_attempt_{attempt}.log'
        shared.update('training', current_model=name, attempt=attempt)
        try:
            shared.execute(
                ['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
                 ROOT / 'training/run_grpo_pilot.py', '--config', cfg], log, '0,1')
            assert shared.read(profile)['status'] == 'completed'
            return
        except Exception:
            error = log.read_text(errors='replace')
            if settings['runtime']['fp16_initial_scale'] <= 512 or not any(
                reason in error for reason in ('FP16跳过更新', 'Loss或梯度非有限')
            ):
                raise
            save(REPORT / name / f'recovery_{attempt}.json',
                 {'error_tail': error[-3800:], 'initial_scale_before': settings['runtime']['fp16_initial_scale'],
                  'initial_scale_after': 512, 'restarted_from_frozen_dpo': True})
            for artifact in list(target.iterdir()):
                if artifact.name == 'adapter':
                    shutil.rmtree(artifact)
                elif artifact.name.startswith(('reward_trace_', 'advantage_trace_', 'identity_')) or artifact.name in ('progress.json', 'training_profile.json'):
                    artifact.unlink()
            settings['runtime']['fp16_initial_scale'] = 512
            cfg.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False))
    raise RuntimeError(f'{name} 超过训练重试次数')


def training_stats(name):
    target = OUT / name
    hist = Counter()
    seen = set()
    for rank in range(2):
        trace = shared.rows(target / f'reward_trace_rank_{rank}.jsonl')
        assert len(trace) == 5320
        for i in range(0, len(trace), 4):
            group = trace[i:i+4]
            ids = {v['id'] for v in group}
            assert len(ids) == 1 and all(v['reward'] in (0, 1) for v in group)
            seen.update(ids)
            hist[sum(v['reward'] for v in group)] += 1
    sampled_responses = 4 * sum(hist.values())
    informative = sum(hist[i] for i in (1, 2, 3))
    prof = shared.read(target / 'training_profile.json')
    assert sampled_responses == 10640 and prof['global_step'] == 1330
    return {'updates': prof['global_step'], 'sampled_responses': sampled_responses,
            'unique_questions': len(seen), 'groups_by_correct_answers': dict(hist),
            'mixed_groups': informative, 'mixed_groups_per_1000_responses': 1000 * informative / sampled_responses,
            'training_seconds': prof['elapsed_seconds'],
            'peak_allocated_gib': [r['peak_allocated_gib'] for r in prof['distributed_records']]}


def compare(split, baseline, name):
    def values(directory, model):
        return {r['id']: r['execution_match'] for r in
                shared.rows(directory / model / split / 'metrics/details.jsonl')}
    new = values(EVAL, name)
    old = values(EVAL, baseline)
    assert old.keys() == new.keys()
    return {'fixed': sum(old[k] < new[k] for k in old),
            'regressed': sum(old[k] > new[k] for k in old)}


def main():
    toolkit = shared.DATA / 'environment/cuda-12.4'
    if (toolkit / 'bin/nvcc').is_file():
        os.environ['CUDA_HOME'] = str(toolkit)
        os.environ['PATH'] = f'{toolkit}/bin:' + os.environ['PATH']
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        shared.OUT, shared.EVAL, shared.REPORT, shared.CONFIG = OUT, EVAL, REPORT, CONFIG
        started = time.time()
        shared.STATE.update(pid=os.getpid(), status='running', started_unix=started, order=list(ARMS))
        result = {'status': 'running', 'training': {}, 'dev': {}, 'test': {}}
        result_path = REPORT / 'results.json'
        try:
            data = shared.rows(TRAIN)
            assert len(data) == len({r['id'] for r in data}) == 2660
            manifest = shared.read(shared.POOL / 'manifest.json')
            assert shared.sha(TRAIN) == manifest['files_sha256']['train/prompts.jsonl']
            assert (BASE / 'config.json').exists()
            shared.update('probing_frozen_dpo')
            findings = prepare_probe(data)
            result['probe'] = {k: v for k, v in findings.items() if k != 'correct_by_id'}
            prepare_configs()
            save(REPORT / 'protocol.json', {
                'baseline': 'gapo_uniform', 'arms': ARMS, 'seed': 42, 'starting_model': str(BASE),
                'training_questions': len(data), 'training_source_sha256': shared.sha(TRAIN),
                'difficulty_probe_sha256': shared.sha(PROBE), 'responses_per_update': 8,
                'sampling_target_easy_mixed_hard': [0.2, 0.7, 0.1],
                'feedback_update': 'EMA 0.5，阈值 0.125 / 0.875，双卡同步，实际生成前选题',
                'test_protocol': '按完整验证EX选最高，平手优先A再B，测试A和入选组'})
            for name in ARMS:
                train(name)
                result['training'][name] = training_stats(name)
                save(result_path, result)
            models = {name: {'base': str(BASE), 'adapter': str(OUT / name / 'adapter')} for name in ARMS}
            save(REPORT / 'frozen_before_evaluation.json', {
                name: {'adapter_sha256': shared.sha(Path(model['adapter']) / 'adapter_model.safetensors'),
                       'config_sha256': shared.sha(CONFIG / name / 'train.yaml')}
                for name, model in models.items()})
            for name, model in models.items():
                shared.update('validation', current_model=name)
                result['dev'][name] = shared.infer(name, 'dev', model)
                save(result_path, result)
            baseline = next(iter(ARMS))
            winner = max(ARMS, key=lambda name: result['dev'][name]['execution_match_count'])
            result['selected_by_validation'] = winner
            result['dev_vs_uniform'] = {name: compare('dev', baseline, name) for name in ARMS if name != baseline}
            save(result_path, result)
            for name in dict.fromkeys([baseline, winner]):
                shared.update('test_reassessment', current_model=name)
                result['test'][name] = shared.infer(name, 'test', models[name])
                save(result_path, result)
            if winner != baseline:
                result['test_vs_uniform'] = compare('test', baseline, winner)
            result.update(status='completed', elapsed_seconds=time.time() - started)
            save(result_path, result)
            for rank in range(2):
                (PROBE.parent / f'rank_{rank}.json').unlink(missing_ok=True)
            shared.update('completed', status='completed', selected_by_validation=winner)
        except Exception:
            result.update(status='failed', error=traceback.format_exc())
            save(result_path, result)
            shared.update('failed', status='failed', error=result['error'])
            raise


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--probe':
        probe(int(sys.argv[2]))
    else:
        main()
