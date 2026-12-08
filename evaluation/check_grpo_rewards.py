"""用少量实际训练题验证GRPO奖励接口，不加载模型或开展训练。"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rewards.sql_execution_reward import score_sql, sql_execution_reward
from training.run_parameter_experiments import save

DATA = Path('/data/SchemaTune-Qwen/datasets/processed')
REPORT = ROOT / 'experiments/cspider/grpo_preparation/reward_check'


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    if REPORT.exists():
        raise RuntimeError('奖励检查已有结果，禁止覆盖')
    training = rows(DATA / 'cspider_grpo/execution_reward_v1/training/prompts.jsonl')
    lookup = {r['id']: r for r in training}
    pairs = rows(DATA / 'cspider_preferences/quality_reviewed_v1/pairs.jsonl')
    details = []
    # 重用审核过的真实偏好，但要求原始问题完全相同，不借用改写问题的标签。
    for pair in pairs:
        row = lookup.get(pair['prompt_id'])
        if row is None or pair['instruction'] != row['prompt'][1]['content']:
            continue
        for name, sql, expected in [('reference', row['reference_sql'], 1.0),
                                    ('reviewed_chosen', pair['chosen'], 1.0),
                                    ('reviewed_rejected', pair['rejected'], 0.0)]:
            result = score_sql(sql, row['db_id'], row['reference_sql'], True)
            details.append({'id': row['id'], 'db_id': row['db_id'],
                            'question': row['prompt'][1]['content'].split('问题：')[-1].strip(),
                            'case': name, 'sql': sql, 'reference_sql': row['reference_sql'],
                            'expected_reward': expected, **result})
            assert result['reward'] == expected, (row['id'], name, result)
        if len(details) >= 12:
            break
    assert details, '找不到匹配原问题的已审阅实例，需人工选例'
    row = lookup[details[0]['id']]
    for name, sql, expected, finish in [
            ('missing_column', 'SELECT grpo_nonexistent_column FROM sqlite_master', 0.0, None),
            ('write_statement', 'DELETE FROM sqlite_master', 0.0, None),
            ('truncated_reference', row['reference_sql'], 0.0, 'length')]:
        result = score_sql(sql, row['db_id'], row['reference_sql'], True, finish)
        assert result['reward'] == expected
        details.append({'id': row['id'], 'case': name, 'sql': sql, 'expected_reward': expected, **result})
    # 只核验训练器会使用的对话格式与重复元数据对齐，不模拟训练更新。
    callback = sql_execution_reward(
        completions=[[{'role': 'assistant', 'content': row['reference_sql']}]],
        db_id=[row['db_id']], reference_sql=[row['reference_sql']], reward_eligible=[True])
    assert callback == [1.0]
    try:
        score_sql(row['reference_sql'], row['db_id'], row['reference_sql'], False)
    except ValueError:
        blocked = True
    else:
        blocked = False
    assert blocked
    REPORT.mkdir(parents=True)
    (REPORT / 'details.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in details))
    summary = {'status': 'passed', 'scored_cases': len(details),
               'real_questions': len({r['id'] for r in details}), 'callback_alignment_passed': True,
               'ineligible_reference_blocked': blocked, 'gpu_used': False,
               'scope': '评分接口及实际偏好样例检查；不是模型推理结果或语义正确率，不覆盖全部候选参考的语义审核。',
               'remaining_limits': ['当前数据库执行偶合仍可能得1，尤其聚合和常量答案；非空参考过滤不能消除此风险。',
                                    '实际GRPO分组、截断mask、优势、参考策略身份尚需下一步在线采样小实验核验。']}
    save(REPORT / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
