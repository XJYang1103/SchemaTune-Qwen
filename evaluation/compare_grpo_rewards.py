"""CPU核对二元/三档奖励及EOS接口；人工拼组不冒充在线采样。"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rewards.sql_execution_reward import classify_sql, reward_from_classification, make_sql_execution_reward
from training.run_parameter_experiments import save

DATA = Path('/data/SchemaTune-Qwen/datasets/processed/cspider_grpo')
REPORT = ROOT / 'experiments/cspider/grpo_reward_design'


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    target = REPORT / 'reward_check'
    if target.exists():
        raise RuntimeError('奖励设计已有检查结果，禁止覆盖')
    previous = rows(ROOT / 'experiments/cspider/grpo_preparation/reward_check/details.jsonl')
    source = {r['id']: r for r in rows(DATA / 'execution_reward_v1/training/prompts.jsonl')}
    details = []
    for old in previous:
        row = source[old['id']]
        finish = 'length' if old['case'] == 'truncated_reference' else None
        result = classify_sql(old['sql'], row['db_id'], row['reference_sql'], True, finish)
        binary = reward_from_classification(result, 'binary')
        tiered = reward_from_classification(result, 'tiered')
        assert binary == old['expected_reward']
        assert tiered == (1.0 if binary == 1 else 0.1 if result['category'] == 'executable_incorrect' else 0.0)
        details.append({**old, **result, 'binary_reward': binary, 'tiered_reward': tiered})
    # 避免为了检查超时分类而刻意执行慢查询或资源耗尽查询。
    for status in ['timeout', 'resource_limit', 'error']:
        classified = {'category': 'invalid_or_failed', 'prediction_status': status}
        assert reward_from_classification(classified, 'binary') == reward_from_classification(classified, 'tiered') == 0

    from transformers import AutoTokenizer
    model = '/data/qwen-project/models/Qwen3-4B-Instruct-2507'
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    eos = tokenizer.eos_token_id
    assert eos == 151645 and tokenizer.pad_token_id == 151643
    reference = previous[0]
    negative = next(r for r in previous if r['id'] == reference['id'] and r['case'] == 'reviewed_rejected')
    row = source[reference['id']]
    completions = [[{'role': 'assistant', 'content': sql}] for sql in
                   [reference['sql'], negative['sql'], 'SELECT grpo_nonexistent_column FROM sqlite_master', reference['sql']]]
    # 人工EOS标记只检查接口合同，不称为模型实际生成token。
    tokens = [[10, eos], [11, eos], [12, eos], [13, 14]]
    meta = {'db_id': [row['db_id']] * 4, 'reference_sql': [row['reference_sql']] * 4,
            'reward_eligible': [True] * 4, 'id': [row['id']] * 4, 'prompts': [row['prompt']] * 4}
    callbacks = {}
    for mode, expected in [('binary', [1, 0, 0, 0]), ('tiered', [1, 0.1, 0, 0])]:
        callback = make_sql_execution_reward(mode, eos)
        values = callback(completions=completions, completion_ids=tokens, **meta)
        assert values == expected
        assert callback.last_batch_details[-1]['category'] == 'truncated'
        callbacks[mode] = {'name': callback.__name__, 'rewards': values,
                           'last_batch_details': callback.last_batch_details}
        bad = meta | {'id': [row['id']] * 3 + ['wrong_group_id']}
        try:
            callback(completions=completions, completion_ids=tokens, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError('错位问题组未阻断')
        bad = meta | {'reward_eligible': [False] * 4}
        try:
            callback(completions=completions, completion_ids=tokens, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError('未准入参考未阻断')
    groups = []
    for name, categories in [
            ('mixed_correctness', ['execution_correct', 'executable_incorrect', 'invalid_or_failed', 'truncated']),
            ('all_wrong_mixed_validity', ['executable_incorrect', 'executable_incorrect', 'invalid_or_failed', 'truncated']),
            ('all_executable_wrong', ['executable_incorrect'] * 4)]:
        record = {'name': name, 'categories': categories, 'scope': '人工分组说明，不是新模型rollout'}
        for mode in ['binary', 'tiered']:
            values = [reward_from_classification({'category': c}, mode) for c in categories]
            mean = statistics.mean(values); std = statistics.stdev(values)
            record[mode] = {'rewards': values, 'sample_std': std,
                            'advantages': [(v - mean) / (std + 1e-4) for v in values]}
        groups.append(record)
    assert groups[1]['binary']['sample_std'] == 0 < groups[1]['tiered']['sample_std']
    assert groups[2]['binary']['sample_std'] == groups[2]['tiered']['sample_std'] == 0

    # 已发现的实际数据库偶合必须公开；隔离数据，而不是谎称三档已修复。
    collision = source['cspider_train_08503']
    collision_result = classify_sql('SELECT 0', collision['db_id'], collision['reference_sql'], True)
    assert collision_result['category'] == 'execution_correct'
    collision_record = {'id': collision['id'], 'db_id': collision['db_id'],
                        'question': collision['prompt'][1]['content'].split('问题：')[-1].strip(),
                        'reference_sql': collision['reference_sql'], 'demonstration_sql': 'SELECT 0',
                        'binary_reward': 1, 'tiered_reward': 1, 'result': collision_result,
                        'scope': '人工构造的错误答案在当前库碰巧匹配，不是真实模型输出；已从新训练视图隔离。'}
    pilot = rows(DATA / 'reward_design_v1/pilot/prompts.jsonl')
    lengths = []
    for item in pilot:
        assert [m['role'] for m in item['prompt']] == ['system', 'user']
        assert item['id'] != collision['id']
        lengths.append({'id': item['id'], 'prompt_tokens': len(tokenizer.apply_chat_template(
            item['prompt'], tokenize=True, add_generation_prompt=True))})
    assert max(x['prompt_tokens'] for x in lengths) <= 3072
    target.mkdir(parents=True)
    (target / 'details.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in details))
    save(target / 'callback_checks.json', callbacks)
    save(target / 'group_examples.json', groups)
    save(target / 'known_reward_collision.json', collision_record)
    save(target / 'prompt_lengths.json', lengths)
    summary = {'status': 'passed', 'real_questions': len({r['id'] for r in details}), 'scored_cases': len(details),
               'categories': dict(Counter(r['category'] for r in details)),
               'callback_eos_and_group_binding_passed': True, 'reference_admission_gate_passed': True,
               'timeout_resource_classification_only_checked': True, 'known_collision_reproduced_not_solved': True,
               'pilot': len(pilot), 'pilot_max_prompt_tokens': max(x['prompt_tokens'] for x in lengths),
               'eos_token_id': eos, 'pad_token_id': tokenizer.pad_token_id,
               'gpu_used': False, 'training_started': False,
               'reward_code_sha256': hashlib.sha256((ROOT / 'rewards/sql_execution_reward.py').read_bytes()).hexdigest(),
               'limitations': ['接口人工EOS检查不替代真实生成/截断mask的GPU验收。',
                               '同组全0或全0.1仍缺少相对信号；本步没有测实际rollout零方差组比例。',
                               '单数据库执行偶合仍在，参考未全量人工审核，SQL超时为协作式而非I/O硬墙钟超时。']}
    save(target / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
