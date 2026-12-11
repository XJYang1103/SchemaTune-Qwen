"""构建现有质量规则下的全部RL训练题；不按模型成败或结构配额截取。"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocessing.prepare_sql_structure_balanced_data import (
    DATA, SOURCE, MANUAL_ACCEPT, candidates, category, features, reference_admission,
)

OUTPUT = DATA / 'datasets/processed/cspider_grpo/full_quality_v1'
PREFERENCES = DATA / 'datasets/processed/cspider_preferences/quality_reviewed_v1/pairs.jsonl'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))


def preference_holdout():
    held = [r for r in rows(PREFERENCES) if r['split'] == 'validation']
    identifiers = set()
    for record in held:
        match = re.search(r'cspider_train_\d+', record.get('source_id') or record['prompt_id'])
        if match is None:
            raise ValueError('偏好留出缺少可追溯原题ID：' + record['id'])
        identifiers.add(match.group(0))
    assert len(held) == len(identifiers) == 42
    return identifiers, {r['db_id'] for r in held}


def main():
    started = time.perf_counter()
    manifest_path = OUTPUT / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        assert old['status'] == 'full_quality_training_ready'
        assert old['source_sha256'] == sha(SOURCE)
        assert old['preference_pairs_sha256'] == sha(PREFERENCES)
        assert old['preparation_script_sha256'] == sha(Path(__file__))
        for relative, expected in old['files_sha256'].items():
            assert sha(OUTPUT / relative) == expected
        print(json.dumps({'status': 'reused_completed_dataset', 'questions': old['questions'],
                          'training_rows': old['training_rows'], 'manifest': str(manifest_path)}, ensure_ascii=False))
        return
    assert not OUTPUT.exists(), '数据版本存在但缺少完成清单，不能静默覆盖'
    available, audit, executions_path, train_dbs, internal_dbs, validation_dbs = candidates()
    held_ids, held_dbs = preference_holdout()
    assert train_dbs.isdisjoint(internal_dbs | validation_dbs)
    assert train_dbs.isdisjoint(held_dbs), '当前冻结RL训练库与偏好留出库有交集'
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(DATA / 'frozen/cspider/grpo_sft_merged/model', local_files_only=True)
    prospective = []
    excluded_preference = 0
    for row, previously_reviewed, flags, historical in available:
        if row['id'] in held_ids:
            excluded_preference += 1
            audit.append({'id': row['id'], 'decision': 'excluded', 'reasons': ['preference_internal_holdout']})
            continue
        messages = [{'role': 'system', 'content': row['instruction']}, {'role': 'user', 'content': row['input']}]
        prompt_length = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
        full_length = len(tokenizer.apply_chat_template(messages + [{'role': 'assistant', 'content': row['output']}],
                                                       tokenize=True, add_generation_prompt=False))
        if full_length > 3072:
            audit.append({'id': row['id'], 'decision': 'excluded', 'reasons': ['complete_prompt_plus_gold_eos_exceeds_3072'],
                          'prompt_tokens': prompt_length, 'full_tokens': full_length})
            continue
        tier = ('current_targeted_assistant_review' if row['id'] in MANUAL_ACCEPT else
                'previous_model_assisted_review' if previously_reviewed else 'source_and_program_rules_only')
        prospective.append({'id': row['id'], 'source_id': row['id'], 'db_id': row['db_id'],
            'prompt': messages, 'reference_sql': row['output'], 'split': 'train', 'reward_eligible': True,
            'reference_review_tier': tier,
            'reference_review_reason': MANUAL_ACCEPT.get(row['id'], '沿用来源和程序风险规则；不称已逐题人工审核'),
            'reference_risk_flags_reviewed': flags, 'prompt_tokens': prompt_length,
            'prompt_plus_gold_eos_tokens': full_length, 'structure_category': category(row['output']),
            'requires_online_reference_guard': True})
    # 全量重新核验参考的非空/非全NULL，SQLite以只读方式执行，不改数据库。
    with ProcessPoolExecutor(max_workers=4) as pool:
        checks = {r['id']: r for r in pool.map(reference_admission, prospective)}
    unique = []
    for record in prospective:
        check = checks[record['id']]
        if not check['accepted']:
            audit.append({'id': record['id'], 'decision': 'excluded',
                          'reasons': ['reference_failed_empty_or_all_null'], 'reference_check': check})
            continue
        record.update(reference_result_rows=check['result_rows'], reference_admission=check['check'])
        unique.append(record)
        audit.append({'id': record['id'], 'decision': 'selected', 'reasons': [], 'reference_check': check})
    unique.sort(key=lambda r: r['id'])
    assert unique and len(unique) == len({r['id'] for r in unique})
    assert {r['db_id'] for r in unique}.isdisjoint(internal_dbs | validation_dbs | held_dbs)
    assert {r['source_id'] for r in unique}.isdisjoint(held_ids)
    training = [dict(r) for r in unique]
    padding = []
    # 全局8回答/G4时每更新2题；仅重复尾部所需题次，不伪装新增独立题。
    if len(training) % 2:
        duplicate = dict(unique[0], padding_repeat=True, padding_reason='complete_two_prompt_global_update')
        training.append(duplicate)
        padding.append({'source_id': duplicate['source_id'], 'id': duplicate['id'], 'added_occurrences': 1})
    OUTPUT.mkdir(parents=True)
    write_rows(OUTPUT / 'train/prompts.jsonl', training)
    write_rows(OUTPUT / 'train/unique_prompts.jsonl', unique)
    write_rows(OUTPUT / 'audit.jsonl', audit)
    manifest = {'status': 'full_quality_training_ready', 'source': str(SOURCE), 'source_sha256': sha(SOURCE),
        'preparation_script_sha256': sha(Path(__file__)),
        'candidate_rules_script_sha256': sha(ROOT / 'preprocessing/prepare_sql_structure_balanced_data.py'),
        'preference_pairs_sha256': sha(PREFERENCES),
        'reference_execution_audit': str(executions_path), 'reference_execution_audit_sha256': sha(executions_path),
        'available_before_length_and_reference_admission': len(available),
        'questions': len(unique), 'unique_questions': len(unique), 'training_rows': len(training),
        'padding_occurrences': len(padding), 'padding': padding,
        'databases': len({r['db_id'] for r in unique}),
        'category_counts': dict(Counter(r['structure_category'] for r in unique)),
        'overlapping_feature_counts': dict(Counter(k for r in unique for k, v in features(r['reference_sql']).items() if v)),
        'review_tiers': dict(Counter(r['reference_review_tier'] for r in unique)),
        'excluded_preference_holdout_from_candidates': excluded_preference,
        'preference_holdout_source_ids': sorted(held_ids), 'preference_holdout_database_ids': sorted(held_dbs),
        'frozen_training_database_ids': sorted(train_dbs), 'excluded_internal_holdout_database_ids': sorted(internal_dbs),
        'project_validation_database_disjoint': True, 'preference_holdout_disjoint': True,
        'max_prompt_tokens': max(r['prompt_tokens'] for r in unique),
        'max_prompt_plus_gold_eos_tokens': max(r['prompt_plus_gold_eos_tokens'] for r in unique),
        'recommended_training': {'world_size': 2, 'micro_batch': 2, 'gradient_accumulation': 2,
            'global_response_batch': 8, 'num_generations': 4, 'generation_batch_size': 8,
            'question_occurrences': len(training), 'sampled_responses': len(training) * 4,
            'max_steps': len(training) // 2, 'effective_epochs': 1},
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'audit_decision_counts': dict(Counter(r['decision'] for r in audit)),
        'test_data_used': False, 'model_prediction_used_for_selection': False,
        'reference_sql_or_question_modified': False,
        'limits': '使用全部现规则候选，非结构配额抽样；仅部分题有辅助语义审阅，其余使用来源/程序规则，均不是人工金标。非空非NULL执行不证明语义正确，不消除结果碰撞。保留既有内部留出库，未重新定义官方划分。',
        'files_sha256': {str(p.relative_to(OUTPUT)): sha(p) for p in OUTPUT.rglob('*') if p.is_file()}}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in manifest.items() if k not in {'files_sha256', 'preference_holdout_source_ids',
        'frozen_training_database_ids', 'excluded_internal_holdout_database_ids', 'preference_holdout_database_ids'}}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
