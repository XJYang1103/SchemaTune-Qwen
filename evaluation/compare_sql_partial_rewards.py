"""复用训练采样，比较二元、可执行三档和结构部分奖励；不重新生成回答。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rewards.sql_execution_reward import add_structure_feedback, reward_from_classification

DATA = Path('/data/SchemaTune-Qwen')


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', action='store_true', help='将关键离线诊断追加到已有实验结果')
    args = parser.parse_args()
    trace = DATA / 'outputs/cspider/starting_point_comparison/sft_grpo/reward_trace.jsonl'
    source = DATA / 'datasets/processed/cspider_grpo/structure_balanced_v1/train/prompts.jsonl'
    metadata = {r['id']: r for r in read_rows(source)}
    records = read_rows(trace)
    assert len(records) == 2048
    modes = ['binary', 'tiered', 'structured']
    groups = Counter()
    categories = Counter()
    structure_statuses = Counter()
    examples = []
    for start in range(0, len(records), 4):
        group = records[start:start + 4]
        assert len(group) == 4 and len({r['id'] for r in group}) == 1
        rid = group[0]['id']
        row = metadata[rid]
        assert row['reward_eligible'] is True and row['split'] == 'train'
        scores = {mode: [] for mode in modes}
        predictions = []
        for record in group:
            text = record['completion'][0]['content']
            enriched = add_structure_feedback(text, row['reference_sql'], record, row['db_id'])
            categories[record['category']] += 1
            if 'structure' in enriched:
                structure_statuses[enriched['structure']['status']] += 1
            for mode in modes:
                value = reward_from_classification(enriched, mode)
                scores[mode].append(value)
                if record['category'] == 'execution_correct':
                    assert value == 1.0
                else:
                    assert 0 <= value <= 0.3
            assert scores['binary'][-1] == record['reward']
            structure = enriched.get('structure')
            compact = None if structure is None else {
                'score': structure['score'], 'status': structure['status'],
                'components': {key: value['score'] for key, value in structure['components'].items()}}
            predictions.append({'sql': text, 'reward': scores['structured'][-1], 'structure': compact})
        kind = 'all_correct' if all(v == 1 for v in scores['binary']) else (
            'all_wrong' if all(v == 0 for v in scores['binary']) else 'mixed')
        groups[kind] += 1
        for mode in modes:
            if max(scores[mode]) - min(scores[mode]) > 1e-8:
                groups[mode + '_informative'] += 1
                if kind == 'all_wrong':
                    groups[mode + '_all_wrong_informative'] += 1
        if kind == 'all_wrong' and (len(examples) < 3 or rid == 'cspider_train_03862'):
            examples.append({'id': rid, 'reference_sql': row['reference_sql'],
                             'scores': scores, 'predictions': predictions})
    code_files = [Path(__file__), ROOT / 'rewards/sql_execution_reward.py', ROOT / 'rewards/sql_structure_similarity.py']
    summary = {'status': 'offline_rescored', 'groups': dict(groups), 'responses': len(records),
               'categories': dict(categories), 'structure_statuses': dict(structure_statuses),
               'formula': 'EX=1 -> 1; executable EX=0 -> 0.1+0.2*S; otherwise 0',
               'source_trace_sha256': hashlib.sha256(trace.read_bytes()).hexdigest(),
               'data_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
               'examples': examples,
               'limitations': ['复用普通GRPO产生的候选，仅诊断奖励信号，不代表新策略训练收益或验证成绩。',
                               '结构相似不是语义正确证明；组内标准化可能放大小额奖励差异。']}
    if args.save:
        path = ROOT / 'experiments/cspider/starting_point_comparison/results.json'
        previous = json.loads(path.read_text())
        previous['partial_reward_diagnostic'] = summary
        path.write_text(json.dumps(previous, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
