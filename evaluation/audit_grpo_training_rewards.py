"""抽取训练候选并生成每题四答，离线比较两种奖励的组内学习信号。"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = Path('/data/SchemaTune-Qwen')
SOURCE = DATA / 'datasets/processed/cspider_grpo/reward_design_v1'
SAMPLE = DATA / 'datasets/processed/cspider_grpo/reward_difficulty_audit'
REPORT = ROOT / 'experiments/cspider/grpo_reward_difficulty'
OUT = DATA / 'evaluations/cspider/grpo_reward_difficulty'
CONFIG = ROOT / 'configs/cspider/grpo/reward_difficulty'


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.writing')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(v, ensure_ascii=False) + '\n' for v in values))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    manifest = json.loads((SOURCE / 'manifest.json').read_text())
    training = SOURCE / 'training/prompts.jsonl'
    pilot = SOURCE / 'pilot/prompts.jsonl'
    for key, path in [('training/prompts.jsonl', training), ('pilot/prompts.jsonl', pilot)]:
        assert sha(path) == manifest['files_sha256'][key]
    previous_ids = {r['id'] for r in read_rows(pilot)}
    candidates = sorted((r for r in read_rows(training) if r['id'] not in previous_ids), key=lambda r: r['id'])
    selected = random.Random(20261208).sample(candidates, 128)
    assert len({r['id'] for r in selected}) == 128
    assert all(r['id'].startswith('cspider_train_') and r['reward_eligible'] is True for r in selected)
    # 仅按输入长度安排生成顺序，不按答案正误或SQL题型挑选样本。
    selected.sort(key=lambda r: (len(r['prompt'][1]['content']), r['id']))
    write_rows(SAMPLE / 'prompts.jsonl', selected)
    information = {
        'source': str(training), 'source_sha256': sha(training),
        'seed': 20261208, 'selection': 'uniform_random_without_replacement_excluding_previous_pilot',
        'candidate_count_after_excluding_pilot': len(candidates), 'questions': len(selected),
        'databases': len({r['db_id'] for r in selected}), 'responses_per_question': 4,
        'review_tiers': dict(Counter(r['reference_review_tier'] for r in selected)),
        'selected_ids': [r['id'] for r in selected], 'sample_sha256': sha(SAMPLE / 'prompts.jsonl'),
        'validation_or_test_used': False, 'weights_updated': False,
        'limitation': '训练来源小样本诊断；执行匹配不保证语义正确，不能作为验证集泛化分数。',
    }
    save(SAMPLE / 'manifest.json', information)
    jobs = []
    for gpu in [0, 1]:
        shard = selected[gpu::2]
        expanded = []
        for row in shard:
            assert [m['role'] for m in row['prompt']] == ['system', 'user']
            for index in range(4):
                expanded.append({
                    'id': row['id'] + f'_sample_{index}', 'source_id': row['id'],
                    'candidate_index': index, 'db_id': row['db_id'],
                    'instruction': row['prompt'][0]['content'], 'input': row['prompt'][1]['content'],
                    'output': row['reference_sql'],
                })
        sample_path = SAMPLE / f'gpu_{gpu}/inference_samples.jsonl'
        write_rows(sample_path, expanded)
        config = {
            'model_path': str(DATA / 'frozen/cspider/grpo_sft_merged/model'),
            'data_file': str(sample_path), 'gpu_index': gpu, 'dtype': 'float16',
            'attn_implementation': 'eager', 'max_new_tokens': 512,
            'do_sample': True, 'temperature': 0.8, 'top_p': 0.95, 'top_k': 0,
            'seed': 42 + gpu, 'use_model_defaults': False, 'batch_size': 32,
            'run_kind': 'grpo_training_reward_difficulty_audit',
        }
        config_path = CONFIG / f'gpu_{gpu}/inference.json'
        save(config_path, config)
        jobs.append({'gpu': gpu, 'config': str(config_path), 'output': str(OUT / f'gpu_{gpu}'),
                     'log': str(OUT / f'gpu_{gpu}.log'), 'responses': len(expanded)})
    return information, jobs


def generate(job):
    environment = os.environ | {'CUDA_VISIBLE_DEVICES': str(job['gpu']),
        'TOKENIZERS_PARALLELISM': 'false', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
    with Path(job['log']).open('w') as log:
        process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'inference/predict_sql.py'),
            '--config', job['config'], '--output-dir', job['output']], cwd=ROOT,
            env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        save(REPORT / f'gpu_{job["gpu"]}/progress.json', job | {'status': 'generating', 'pid': process.pid})
        code = process.wait()
    if code:
        raise RuntimeError('生成失败，查看：' + job['log'])
    metadata = json.loads((Path(job['output']) / 'run_config.json').read_text())
    assert metadata['completed'] and metadata['sample_count'] == job['responses']
    save(REPORT / f'gpu_{job["gpu"]}/progress.json', job | {'status': 'completed', 'metadata': metadata})
    return metadata


def score_one(item):
    from rewards.sql_execution_reward import classify_sql, reward_from_classification
    question, prediction = item
    result = {'id': prediction['id'], 'source_id': question['id'], 'db_id': question['db_id'],
        'reference_sql': question['reference_sql'], 'prediction': prediction['prediction'],
        'finish_reason': prediction['finish_reason'], 'generated_tokens': prediction['generated_tokens'],
        'reference_review_tier': question['reference_review_tier']}
    try:
        classified = classify_sql(prediction['prediction'], question['db_id'], question['reference_sql'],
                                  question['reward_eligible'], prediction['finish_reason'])
    except Exception as error:
        # 参考或评分基础设施异常单独记录，不能冒充模型错误或静默缩小分母。
        return result | {'scoring_status': 'error', 'error': repr(error)}
    return result | classified | {'scoring_status': 'ok',
        'binary_reward': reward_from_classification(classified, 'binary'),
        'tiered_reward': reward_from_classification(classified, 'tiered')}


def summarize(details, metadata):
    grouped = defaultdict(list)
    for detail in details:
        grouped[detail['source_id']].append(detail)
    groups = []
    for identifier, records in sorted(grouped.items()):
        assert len(records) == 4
        item = {'id': identifier, 'db_id': records[0]['db_id'], 'response_ids': [r['id'] for r in records]}
        if any(r['scoring_status'] != 'ok' for r in records):
            groups.append(item | {'status': 'scoring_error'})
            continue
        matches = sum(r['execution_match'] for r in records)
        item.update(status='scored', execution_matches=matches,
            difficulty='all_correct' if matches == 4 else 'all_incorrect' if matches == 0 else 'mixed_correctness')
        for mode in ['binary', 'tiered']:
            values = [r[mode + '_reward'] for r in records]
            item[mode + '_rewards'] = values
            item[mode + '_informative'] = len(set(values)) > 1
        groups.append(item)
    write_rows(REPORT / 'groups.jsonl', groups)
    scored = [g for g in groups if g['status'] == 'scored']
    totals = {mode: {'informative_groups': sum(g[mode + '_informative'] for g in scored),
                     'zero_variance_groups': sum(not g[mode + '_informative'] for g in scored),
                     'scored_group_denominator': len(scored)} for mode in ['binary', 'tiered']}
    result = {'status': 'completed', 'questions_requested': 128, 'responses_requested': 512,
        'responses_generated': len(details), 'groups_scored': len(scored),
        'groups_with_scoring_error': len(groups) - len(scored),
        'difficulty_counts': dict(Counter(g['difficulty'] for g in scored)),
        'response_categories': dict(Counter(r.get('category', 'scoring_error') for r in details)),
        'reward_signals': totals,
        'extra_informative_groups_from_tiered': sum(g['tiered_informative'] and not g['binary_informative'] for g in scored),
        'response_execution_matches': sum(r.get('execution_match', False) for r in details),
        'inference_profiles': metadata,
        'scope': '同一个merged-SFT模型对训练候选的采样诊断；没有训练更新，也没有验证集/测试集效果结论。',
        'reference_semantics_proven': False,
        'details': str(OUT / 'details.jsonl'), 'groups': str(REPORT / 'groups.jsonl')}
    save(REPORT / 'metrics/summary.json', result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name, counts in [('question_difficulty', result['difficulty_counts']),
                         ('response_categories', result['response_categories'])]:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(list(counts), list(counts.values()))
        ax.set(ylabel='Count', title=name.replace('_', ' '))
        ax.tick_params(axis='x', labelrotation=15)
        fig.tight_layout()
        (REPORT / 'figures').mkdir(exist_ok=True)
        fig.savefig(REPORT / 'figures' / (name + '.png'))
        plt.close(fig)
    text = ['# GRPO训练题奖励难度诊断', '', '这是训练来源的采样诊断，不是泛化成绩，也没有更新模型。', '',
        f'- 生成回答：{len(details)}/512；成功评分问题：{len(scored)}/128。',
        f'- 问题分类：{result["difficulty_counts"]}。',
        f'- 二元奖励有效组：{totals["binary"]["informative_groups"]}/{len(scored)}。',
        f'- 三档奖励有效组：{totals["tiered"]["informative_groups"]}/{len(scored)}。',
        f'- 三档新增有效组：{result["extra_informative_groups_from_tiered"]}。', '',
        '执行匹配仍可能碰巧一致；所有候选是否语义正确需要下一步针对性审计。',
        '本轮只有推理和评分，不产生Loss或梯度曲线。']
    (REPORT / 'results.md').write_text('\n'.join(text) + '\n')
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (REPORT / 'summary.json').exists(), '已有运行记录，先检查，不重复启动或覆盖'
        started = time.time()
        sample, jobs = prepare()
        state = {'status': 'generating', 'pid': os.getpid(), 'started_unix': started,
            'estimated_minutes': [20, 40], 'sample': sample, 'jobs': jobs,
            'script_sha256': sha(Path(__file__)),
            'reward_script_sha256': sha(ROOT / 'rewards/sql_execution_reward.py'),
            'model_identity_record': str(ROOT / 'experiments/cspider/grpo_pilot/merge/summary.json')}
        save(REPORT / 'summary.json', state)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                metadata = list(pool.map(generate, jobs))
            state.update(status='scoring', inference_profiles=metadata)
            save(REPORT / 'summary.json', state)
            questions = {r['id']: r for r in read_rows(SAMPLE / 'prompts.jsonl')}
            predictions = [r for job in jobs for r in read_rows(Path(job['output']) / 'predictions.jsonl')]
            assert len(predictions) == len({r['id'] for r in predictions}) == 512
            work = [(questions[r['id'].rsplit('_sample_', 1)[0]], r) for r in predictions]
            details = []
            with ProcessPoolExecutor(max_workers=4) as pool, (OUT / 'details.jsonl').open('w') as stream:
                futures = [pool.submit(score_one, item) for item in work]
                for future in as_completed(futures):
                    result = future.result()
                    details.append(result)
                    stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                    stream.flush()
                    if len(details) % 32 == 0:
                        save(REPORT / 'scoring_progress.json', {'scored_responses': len(details), 'total': 512})
            result = summarize(details, metadata)
            state.update(status='completed', elapsed_seconds=round(time.time() - started, 2),
                         metrics_file=str(REPORT / 'metrics/summary.json'),
                         next='审计满分候选与共同失败题，确认参考可靠性，再构建少量边界数据库副本。')
            save(REPORT / 'summary.json', state)
            save(REPORT / 'cleanup.json', {'deleted': [],
                'note': '未生成临时权重；输入清单、预测、评分、配置、日志均为可复现证据，保留。'})
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        except Exception:
            state.update(status='failed', error=traceback.format_exc())
            save(REPORT / 'summary.json', state)
            raise


if __name__ == '__main__':
    main()
