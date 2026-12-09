"""从原训练集按SQL结构补齐共同训练题池，不按模型答题成败筛选。"""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocessing.expand_sql_preferences import risk_flags

DATA = Path('/data/SchemaTune-Qwen')
SOURCE = DATA / 'datasets/processed/cspider_reference_checked/training/train_sft.jsonl'
OUTPUT = DATA / 'datasets/processed/cspider_grpo/structure_balanced_v1'
QUOTAS = {'count_distinct': 64, 'distinct': 32, 'set_or_notin': 32,
          'nested': 48, 'join_aggregation': 64, 'background': 256}

# 本轮逐题阅读中文问题与参考SQL后填写；仍为辅助审阅，不称人工金标。
MANUAL_ACCEPT = {}
for numbers, reason in [
    ('''00010 00125 00127 00231 00280 00689 00726 00732 00736 00971 00985 01007 01118
    01169 01193 01285 01543 01648 01772 01880 01968 02299 02630 02709 02750 02762 02845
    03026 03028 03030 03089 03095 03191 03230 03721 03758 03780 03938 04080 04082 04404
    04406 04555 04647 04713 04853 04872 04958 04961 05046 05048 05062 05148 05192 05414
    05611 05616 05691 05694 05700 05859 05905 05971 05999 06001 06033 06163 06220 06338
    06473 06769 06984''', '逐题核对不同值/参与实体的计数对象与DISTINCT字段，不以关联记录数量替代实体数'),
    ('''00131 00193 00219 00657 00687 00729 00733 00759 00763 01198 01500 01653 01758
    01972 01981 02086 02742 03090 03138 03149 03956 04114 04218 04242 04244 04982 05104
    05380 05468 05470 05650 05654 05846 05889 05907 06151 06352 06559 06567 06569 06717
    06719 06925 06966''', '逐题核对要求列出的不同值/不同组合，与SELECT DISTINCT投影对应'),
    ('''00206 00795 01145 01273 01770 01986 02091 02483 02528 02530 02810 04026 04248
    04703 04765 04767 04894 05499 05610 05649 05883 06023 06037 06330 06710 06773 06790
    06988 06021 06035 06763 06771 06787''', '逐题核对交集/并集/差集量词与投影，显式ID差集不依赖NOT IN的NULL行为'),
    ('''00299 00757 00801 01519 01545 01639 01673 01784 01787 01801 01808 01889 02430
    02464 02466 02634 02704 03044 03082 03301 03394 03475 03495 03860 03862 04408 04466
    04747 04940 05020 05038 05108 05300 05400 05607 05663 05714 05744 06067 06317 06481
    06585 06853 06923 07252 07552 07556 07561''', '逐题核对平均/最大最小/成员子查询及比较方向；排除量词、列序、日期算术与全局/组内均值歧义'),
    ('''00211 00663 00739 00909 01161 01291 01504 01505 01539 01756 01760 01762 01764
    01990 02095 02096 02281 02494 02600 02602 02814 02815 03022 03052 03062 03127 03209
    03213 03463 03560 03602 03820 03822 03827 03864 03932 03934 04093 04276 04278 04843
    05154 05312 05320 05366 05376 05378 05392 05590 05593 05736 05738 05741 05872 05880
    06031 06173 06341 06362 06495 06497 06499 06597 06654 06656 06688 06755 06757 06761
    06868 06879 06899 06929 08362 08364 08365 08368 08370 08371''', '逐题核对JOIN路径与聚合对象：交易/记录/物品/人员粒度，避免已知双一对多乘法膨胀和申请/支付额混淆'),
]:
    for number in numbers.split():
        MANUAL_ACCEPT['cspider_train_' + number] = reason

MANUAL_ACCEPT['cspider_train_00268'] = '问题明确未关联演员的音乐剧；本轮检查actor.Musical_ID当前无NULL，NOT IN与当前实例相符，不声称反事实NULL稳健'
MANUAL_ACCEPT['cspider_train_02458'] = '问题明确未评分电影；本轮检查Rating.mID当前无NULL，NOT IN与当前实例相符，不声称反事实NULL稳健'

MANUAL_REJECT = {
    'cspider_train_' + number: reason
    for numbers, reason in [
        ('00725 02044 02152 04960 05193 05415 05690', '问题要求的实体/列表与SQL计数对象或输出形式不一致'),
        ('01272', '问题问公寓数量，SQL返回号码列表；使用明确问号码的01273'),
        ('02529', '问题说或，参考INTERSECT表示两者都满足'),
        ('03661 03662', 'JOIN缺失ON连接条件导致笛卡尔积'),
        ('06191 06192 06979', '中文翻译或返回对象不清楚，不猜测修复'),
        ('00198 01518 01522 01786 01795 02462 02463 03469 03473 05732 05734 06103 06107', '逐题发现比较方向/日期/实体关联/列序/聚合范围或中文输出歧义'),
        ('01906 01991 02419 02901 03155 03237 04594 04596 05594 05598', '聚合粒度、乘法连接、边界或COUNT实体/记录单位存在明确或待解风险'),
        ('06872', '中文航空公司与SQL英文公司不对应，不能按来源一致自动认定正确'),
        ('08322 08323 08324 08325 08326 08345 08358 08359 08360 08361', '按title/name而非实体ID计数，未完成计数单位核对，不用于本轮新监督'),
        ('08503 08504', '已知2013电影零值COUNT与SELECT 0执行偶合，隔离同SQL问题族'),
        ('04738', '同SQL族已发现价格等于均值时的执行偶合，保守隔离'),
    ]
    for number in numbers.split()
}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def category(sql):
    upper = sql.upper()
    if re.search(r'COUNT\s*\(\s*DISTINCT', upper):
        return 'count_distinct'
    if re.search(r'\b(?:UNION|INTERSECT|EXCEPT)\b|\bNOT\s+IN\b', upper):
        return 'set_or_notin'
    if len(re.findall(r'\bSELECT\b', upper)) > 1:
        return 'nested'
    if re.search(r'\bJOIN\b', upper) and re.search(r'\b(?:COUNT|SUM|AVG|MIN|MAX)\s*\(', upper):
        return 'join_aggregation'
    if re.search(r'\bDISTINCT\b', upper):
        return 'distinct'
    return 'background'


def features(sql):
    return {name: bool(re.search(pattern, sql, re.I)) for name, pattern in {
        'join': r'\bJOIN\b', 'group': r'\bGROUP\s+BY\b', 'distinct': r'\bDISTINCT\b',
        'count_distinct': r'COUNT\s*\(\s*DISTINCT', 'nested': r'\bSELECT\b[\s\S]*\bSELECT\b',
        'set_operation': r'\b(?:UNION|INTERSECT|EXCEPT)\b', 'not_in': r'\bNOT\s+IN\b',
        'join_aggregation': r'(?=[\s\S]*\bJOIN\b)(?=[\s\S]*\b(?:COUNT|SUM|AVG|MIN|MAX)\s*\()',
    }.items()}


def history():
    blocked = {r['id'] for r in read(ROOT / 'preprocessing/training_failure_reviews.json')['records']}
    approved = set()
    blocked.update(read(ROOT / 'preprocessing/expanded_preference_reviews.json')['quarantined_prompts'])
    for filename in ['preference_quality_reviews.json', 'constructed_preference_quality_reviews.json']:
        blocked.update(r['prompt_id'] for r in read(ROOT / 'preprocessing' / filename)['records'] if r['decision'] == 'exclude')
    for rel in ['preference_expansion/reference_review/summary.json',
                'targeted_preferences/reference_review/part_1/summary.json',
                'targeted_preferences/reference_review/part_2/summary.json']:
        for item in read(ROOT / 'experiments/cspider' / rel)['decisions']:
            if item['id'].startswith('calibration_'):
                continue
            (approved if item['verdict'] == 'accept' else blocked).add(item['id'])
    latest = read(DATA / 'datasets/processed/cspider_grpo/signal_selection/reference_review.json')
    blocked.update(latest['excluded_ids'])
    approved.update(latest['additional_accepted_ids'])
    blocked.update(MANUAL_REJECT)
    return approved, blocked


def candidates():
    approved, blocked = history()
    previous = DATA / 'datasets/processed/cspider_grpo/reward_design_v1'
    train_dbs = {r['db_id'] for r in rows(previous / 'training/prompts.jsonl')}
    holdout_dbs = {r['db_id'] for r in rows(previous / 'validation/prompts.jsonl')}
    validation_dbs = {r['db_id'] for r in rows(DATA / 'datasets/processed/cspider_reference_checked/validation/reference.jsonl')}
    assert train_dbs.isdisjoint(holdout_dbs | validation_dbs)
    executions_path = DATA / 'datasets/audit/cspider_v1/train_reference_execution.jsonl'
    executions = {r['id']: r for r in rows(executions_path)}
    result = []
    audit = []
    for row in rows(SOURCE):
        identifier = row['id']; reasons = []
        if row['db_id'] not in train_dbs:
            reasons.append('outside_frozen_training_database_pool')
        if identifier in blocked:
            reasons.append('previous_or_current_semantic_risk')
        execution = executions.get(identifier, {})
        if execution.get('status') != 'ok' or not execution.get('result_rows'):
            reasons.append('historical_reference_failed_empty_or_missing')
        flags = risk_flags(row)
        # 风险项不会整体放行，仅本轮逐题确认的ID可以保留并注明理由。
        if flags and identifier not in MANUAL_ACCEPT:
            reasons.extend(flags)
        if reasons:
            audit.append({'id': identifier, 'decision': 'excluded', 'reasons': reasons})
            continue
        result.append((row, identifier in approved, flags, execution))
    return result, audit, executions_path, train_dbs, holdout_dbs, validation_dbs


def preview(label):
    selected, _, _, _, _, _ = candidates()
    group = [(r, old, flags, e) for r, old, flags, e in selected if category(r['output']) == label]
    group.sort(key=lambda item: (not item[1], item[0]['id']))
    for row, old, flags, _ in group:
        print(row['id'], 'OLD' if old else 'NEW', row['input'].split('问题：')[-1].strip(), 'SQL', row['output'], 'FLAGS', flags)


def reference_admission(row):
    from evaluation.evaluate_sql import execute_sql
    path = DATA / 'datasets/raw/cspider/full_CSpider/CSpider/database' / row['db_id'] / (row['db_id'] + '.sqlite')
    result = execute_sql(path, row['reference_sql'], timeout=10)
    accepted = (result['status'] == 'ok' and bool(result.get('rows')) and
                not all(all(value is None for value in values) for values in result.get('rows', [])))
    return {'id': row['id'], 'accepted': bool(accepted), 'execution_status': result['status'],
            'result_rows': len(result.get('rows', [])), 'error': result.get('error'),
            'check': 'new_reference_admission_nonempty_nonnull'}


def main():
    assert not OUTPUT.exists(), '数据版本已存在，拒绝静默覆盖'
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(DATA / 'frozen/cspider/grpo_sft_merged/model', local_files_only=True)
    available, audit, execution_path, train_dbs, holdout_dbs, validation_dbs = candidates()
    buckets = defaultdict(list)
    for row, old, flags, execution in available:
        if not old and row['id'] not in MANUAL_ACCEPT:
            continue
        messages = [{'role': 'system', 'content': row['instruction']}, {'role': 'user', 'content': row['input']}]
        length = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
        full_length = len(tokenizer.apply_chat_template(messages + [{'role': 'assistant', 'content': row['output']}], tokenize=True, add_generation_prompt=False))
        if full_length > 3072:
            audit.append({'id': row['id'], 'decision': 'excluded', 'reasons': ['complete_prompt_plus_gold_eos_exceeds_3072'], 'tokens': full_length})
            continue
        record = {'id': row['id'], 'db_id': row['db_id'], 'prompt': messages,
                  'reference_sql': row['output'], 'reward_eligible': True, 'split': 'train',
                  'reference_review_tier': 'current_targeted_assistant_review' if row['id'] in MANUAL_ACCEPT else 'previous_model_assisted_review',
                  'reference_review_reason': MANUAL_ACCEPT.get(row['id'], '复用历史辅助语义审阅通过身份；不代表人工金标'),
                  'reference_risk_flags_reviewed': flags, 'reference_result_rows': execution['result_rows'],
                  'prompt_tokens': length, 'prompt_plus_gold_eos_tokens': full_length, 'structure_category': category(row['output']),
                  'requires_online_reference_guard': True}
        buckets[record['structure_category']].append(record)
    rng = random.Random(20261210); selected = []; used_sql = set()
    for label, quota in QUOTAS.items():
        candidates_for_label = buckets[label][:]
        rng.shuffle(candidates_for_label)
        candidates_for_label.sort(key=lambda r: (r['reference_review_tier'] != 'current_targeted_assistant_review', not bool(r['reference_risk_flags_reviewed'])))
        chosen = []
        for row in candidates_for_label:
            fingerprint = (row['db_id'], re.sub(r'\s+', ' ', row['reference_sql'].lower()).strip(' ;'))
            if fingerprint in used_sql:
                continue
            chosen.append(row); used_sql.add(fingerprint)
            if len(chosen) == quota:
                break
        if len(chosen) < quota:
            # 配额不足宁可如实减少，不反复复制少量题伪装结构覆盖。
            print('配额不足', label, len(chosen), '/', quota, flush=True)
        selected.extend(chosen)
    # 复用先前奖励准入已确认非空/非全NULL的题，新增题仅做一次必要准入。
    known_keys = set()
    for path in [DATA / 'evaluations/cspider/grpo_reward_difficulty/details.jsonl',
                 DATA / 'evaluations/cspider/grpo_signal_selection/sampling/details.jsonl']:
        for record in rows(path):
            if record.get('scoring_status') == 'ok':
                known_keys.add((record['db_id'], record['reference_sql']))
    new_references = [r for r in selected if (r['db_id'], r['reference_sql']) not in known_keys]
    with ProcessPoolExecutor(max_workers=4) as pool:
        checks = {item['id']: item for item in pool.map(reference_admission, new_references)}
    kept = []
    for record in selected:
        check = checks.get(record['id'], {'accepted': True, 'check': 'reused_previous_online_reward_reference_guard'})
        if check['accepted']:
            record['reference_admission'] = check['check']
            kept.append(record)
        else:
            audit.append({'id': record['id'], 'decision': 'excluded', 'reasons': ['new_reference_admission_failed_empty_or_all_null'], 'check': check})
    selected = kept
    # 固定G4、累积16时每次更新4道题，保持epoch尾部完整，不复制题凑数。
    overflow = len(selected) % 4
    if overflow:
        removable = [r for r in reversed(selected) if r['structure_category'] == 'background'][:overflow]
        remove_ids = {r['id'] for r in removable}
        selected = [r for r in selected if r['id'] not in remove_ids]
        for identifier in remove_ids:
            audit.append({'id': identifier, 'decision': 'not_selected', 'reasons': ['drop_background_for_multiple_of_four']})
    used_sql = {(r['db_id'], re.sub(r'\s+', ' ', r['reference_sql'].lower()).strip(' ;')) for r in selected}
    rng.shuffle(selected)
    assert len({r['id'] for r in selected}) == len(selected)
    selected_ids = {r['id'] for r in selected}
    for row, _, _, _ in available:
        audit.append({'id': row['id'], 'decision': 'selected' if row['id'] in selected_ids else 'not_selected',
                      'reasons': [] if row['id'] in selected_ids else ['review_or_unique_structure_quota']})
    target = OUTPUT / 'train/prompts.jsonl';target.parent.mkdir(parents=True)
    target.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in selected))
    audit_path = OUTPUT / 'audit.jsonl'
    audit_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in audit))
    manifest = {'status': 'structure_balanced_shared_training_pool', 'source': str(SOURCE),
                'source_sha256': sha(SOURCE), 'preparation_script_sha256': sha(Path(__file__)),
                'reference_execution_audit': str(execution_path), 'reference_execution_audit_sha256': sha(execution_path),
                'questions': len(selected), 'distinct_sql_by_database': len(used_sql),
                'databases': len({r['db_id'] for r in selected}),
                'category_quotas': QUOTAS, 'category_counts': dict(Counter(r['structure_category'] for r in selected)),
                'overlapping_feature_counts': dict(Counter(name for r in selected for name, present in features(r['reference_sql']).items() if present)),
                'review_tiers': dict(Counter(r['reference_review_tier'] for r in selected)),
                'max_prompt_tokens': max(r['prompt_tokens'] for r in selected), 'seed': 20261210,
                'max_prompt_plus_gold_eos_tokens': max(r['prompt_plus_gold_eos_tokens'] for r in selected),
                'reference_admission_counts': dict(Counter(r['reference_admission'] for r in selected)),
                'frozen_training_database_ids': sorted(train_dbs), 'excluded_internal_holdout_database_ids': sorted(holdout_dbs),
                'project_validation_database_disjoint': {r['db_id'] for r in selected}.isdisjoint(validation_dbs),
                'model_prediction_used_for_selection': False, 'test_data_used': False,
                'reference_sql_or_question_modified': False,
                'limits': '历史执行与已完成奖励准入证据复用；新增选定题完成非空非全NULL准入，均不证明语义完全正确或消除执行偶合。在线奖励仍对参考异常阻断。语义审阅为助手银标，不是人工金标。',
                'files_sha256': {'train/prompts.jsonl': sha(target), 'audit.jsonl': sha(audit_path)}}
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    if '--preview' in sys.argv:
        preview(sys.argv[sys.argv.index('--preview') + 1])
    else:
        main()
