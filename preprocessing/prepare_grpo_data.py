"""构建GRPO首版候选数据与64题试跑子集；不读项目测试答案。"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocessing.expand_sql_preferences import risk_flags
from training.run_parameter_experiments import save

DATA = Path('/data/SchemaTune-Qwen')
OUT = DATA / 'datasets/processed/cspider_grpo/execution_reward_v1'
REPORT = ROOT / 'experiments/cspider/grpo_preparation'


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))


def main():
    if OUT.exists():
        raise RuntimeError('GRPO数据版本已存在，禁止覆盖')
    source = DATA / 'datasets/processed/cspider_reference_checked/training/train_sft.jsonl'
    original = rows(source)
    execution_audit = DATA / 'datasets/audit/cspider_v1/train_reference_execution.jsonl'
    executions = {r['id']: r for r in rows(execution_audit)}
    blocked = {r['id'] for r in read(ROOT / 'preprocessing/training_failure_reviews.json')['records']}
    expanded = read(ROOT / 'preprocessing/expanded_preference_reviews.json')
    blocked.update(expanded['quarantined_prompts'])
    for filename in ['preference_quality_reviews.json', 'constructed_preference_quality_reviews.json']:
        blocked.update(r['prompt_id'] for r in read(ROOT / 'preprocessing' / filename)['records']
                       if r['decision'] == 'exclude')
    approved = set()
    for rel in ['preference_expansion/reference_review/summary.json',
                'targeted_preferences/reference_review/part_1/summary.json',
                'targeted_preferences/reference_review/part_2/summary.json']:
        for decision in read(ROOT / 'experiments/cspider' / rel)['decisions']:
            if decision['id'].startswith('calibration_'):
                continue
            if decision['verdict'] == 'accept':
                approved.add(decision['id'])
            else:
                blocked.add(decision['id'])
    holdout = set(read(DATA / 'datasets/processed/cspider_preferences/reviewed_v1/manifest.json')['holdout_db_ids'])
    candidates = []; audit = []
    for row in original:
        reasons = risk_flags(row)
        if row['id'] in blocked:
            reasons.append('previous_review_risk_or_original_question_requires_review')
        # 首版保守隔离JOIN后COUNT(*)，不把关联行数自动当实体数。
        import re
        if re.search(r'\bJOIN\b', row['output'], re.I) and re.search(r'COUNT\s*\(\s*\*\s*\)', row['output'], re.I):
            reasons.append('joined_count_star_requires_unit_review')
        if reasons:
            audit.append({'id': row['id'], 'decision': 'excluded_from_first_pool', 'reasons': sorted(set(reasons))})
        else:
            candidates.append(row)
    # 每个数据库至少争取一个问题，随后优先复用已有辅助审核通过的原问题。
    rng = random.Random(20261208)
    groups = defaultdict(list)
    for row in candidates:
        groups[row['db_id']].append(row)
    for group in groups.values():
        rng.shuffle(group)
        group.sort(key=lambda r: r['id'] not in approved)
    ordered = [groups[key].pop(0) for key in sorted(groups)]
    remaining = [r for group in groups.values() for r in group]
    rng.shuffle(remaining); remaining.sort(key=lambda r: r['id'] not in approved)
    ordered.extend(remaining)
    selected = []
    for row in ordered:
        if len(selected) >= 1000:
            break
        # 原始问题和SQL未修改，复用已经完成的参考执行记录，不再全量重跑。
        execution = executions.get(row['id'], {})
        if execution.get('status') != 'ok' or not execution.get('result_rows'):
            audit.append({'id': row['id'], 'decision': 'excluded_from_first_pool',
                          'reasons': ['historical_reference_failed_empty_or_missing']})
            continue
        selected.append({'id': row['id'], 'db_id': row['db_id'],
                         'prompt': [{'role': 'system', 'content': row['instruction']},
                                    {'role': 'user', 'content': row['input']}],
                         'reference_sql': row['output'], 'reward_eligible': True,
                         'split': 'validation' if row['db_id'] in holdout else 'train',
                         'reference_review_tier': 'previous_model_assisted_review' if row['id'] in approved else 'source_and_program_rules_only',
                         'reference_result_rows': execution['result_rows'],
                         'requires_rollout_reward_audit': True})
    selected_ids = {r['id'] for r in selected}
    audited_ids = {r['id'] for r in audit}
    for row in original:
        if row['id'] in selected_ids:
            audit.append({'id': row['id'], 'decision': 'candidate_selected', 'reasons': []})
        elif row['id'] not in audited_ids:
            audit.append({'id': row['id'], 'decision': 'not_selected_by_first_pool_budget', 'reasons': []})
    training = [r for r in selected if r['split'] == 'train']
    validation = [r for r in selected if r['split'] == 'validation']
    assert training and validation and not {r['db_id'] for r in training} & {r['db_id'] for r in validation}
    # 小样本子集从训练部分取，不把留出题混入流程训练。
    pilot = []; used = set()
    for row in training:
        if row['db_id'] not in used:
            pilot.append(row); used.add(row['db_id'])
        if len(pilot) == 64:
            break
    if len(pilot) < 64:
        pilot.extend(r for r in training if r['id'] not in {p['id'] for p in pilot})
        pilot = pilot[:64]
    write_rows(OUT / 'training/prompts.jsonl', training)
    write_rows(OUT / 'validation/prompts.jsonl', validation)
    write_rows(OUT / 'pilot/prompts.jsonl', pilot)
    write_rows(OUT / 'audit.jsonl', audit)
    summary = {'status': 'candidate_data_ready_for_reward_and_rollout_audit', 'source': str(source),
               'source_sha256': sha(source), 'source_rows': len(original), 'candidate_pool': len(selected),
               'reference_execution_audit': str(execution_audit), 'reference_execution_audit_sha256': sha(execution_audit),
               'reference_execution_policy': '复用未改写原SQL的历史执行记录；全NULL等异常在奖励运行时检查，不宣称已全量重验。',
               'training': len(training), 'internal_validation': len(validation), 'pilot': len(pilot),
               'databases': len({r['db_id'] for r in selected}),
               'review_tiers': dict(Counter(r['reference_review_tier'] for r in selected)),
               'test_answers_read': False, 'training_started': False,
               'quality_limit': '候选而非人工金标。source_and_program_rules_only未通过逐题语义审核，正式训练前仍需试采样奖励审计；空结果隔离不意味着原题错误。内部留出库此前用于SFT，不是独立泛化测试。',
               'audit_decisions': dict(Counter(r['decision'] for r in audit))}
    summary['files_sha256'] = {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()}
    save(OUT / 'manifest.json', summary); save(REPORT / 'data/summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
