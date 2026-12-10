"""GRPO的执行一致奖励；复用项目只读SQLite协议，不把执行一致当语义证明。"""
from functools import lru_cache
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.evaluate_sql import execute_sql, extract_sql, results_equal

DB_ROOT = Path('/data/SchemaTune-Qwen/datasets/raw/cspider/full_CSpider/CSpider/database')
REWARD_MODES = {'binary', 'tiered', 'structured'}


@lru_cache(maxsize=1024)
def reference_result(db_id, reference_sql):
    # 训练来源数据库目录固定，不接受任意路径或测试库路径。
    if not db_id or Path(db_id).name != db_id or db_id in {'.', '..'}:
        raise ValueError('不合法的数据库ID')
    path = DB_ROOT / db_id / (db_id + '.sqlite')
    if not path.is_file():
        raise ValueError('训练来源数据库不存在：' + db_id)
    result = execute_sql(path, reference_sql, timeout=10)
    if result['status'] != 'ok' or not result['rows']:
        raise RuntimeError('参考答案执行失败或空结果，停止评分并检查数据：' + db_id)
    if all(all(value is None for value in row) for row in result['rows']):
        raise RuntimeError('参考仅返回NULL，不能直接作为本轮奖励依据')
    return result


def classify_sql(prediction, db_id, reference_sql, reward_eligible, finish_reason=None):
    """只执行一次并分类，各奖励方案共享相同的SQL结果判断。"""
    if reward_eligible is not True:
        raise ValueError('样本未通过本轮奖励准入，禁止进入训练更新')
    gold = reference_result(db_id, reference_sql)
    if finish_reason == 'length':
        return {'category': 'truncated', 'reason': 'truncated', 'prediction_status': 'not_executed',
                'execution_match': False}
    sql, removed_fence = extract_sql(prediction)
    result = execute_sql(DB_ROOT / db_id / (db_id + '.sqlite'), sql, timeout=10)
    match = results_equal(gold, result)
    category = 'execution_correct' if match else ('executable_incorrect' if result['status'] == 'ok' else 'invalid_or_failed')
    return {'category': category, 'reason': 'execution_match' if match else 'execution_mismatch_or_failure',
            'execution_match': match,
            'prediction_status': result['status'], 'prediction_error': result.get('error'),
            'reference_rows': len(gold['rows']), 'prediction_rows': len(result.get('rows', [])),
            'removed_code_fence': removed_fence}


def reward_from_classification(result, reward_mode='binary'):
    """只给完整执行成功的错误SQL小额分；超时、资源超限、截断都不给。"""
    if reward_mode not in REWARD_MODES:
        raise ValueError('未知奖励方案：' + str(reward_mode))
    if result['category'] == 'execution_correct':
        return 1.0
    if reward_mode == 'tiered' and result['category'] == 'executable_incorrect':
        return 0.1
    if reward_mode == 'structured' and result['category'] == 'executable_incorrect':
        score = float(result['structure']['score'])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('结构相似度必须在0到1之间')
        return min(0.3, 0.1 + 0.2 * score)
    return 0.0


def add_structure_feedback(prediction, reference_sql, result, db_id=None):
    """只对可执行但答错的SQL计算辅助结构分；不改变执行判定。"""
    if result['category'] != 'executable_incorrect':
        return result
    from rewards.sql_structure_similarity import structure_similarity
    sql, _ = extract_sql(prediction)
    return {**result, 'structure': structure_similarity(sql, reference_sql, db_id)}


def score_sql(prediction, db_id, reference_sql, reward_eligible, finish_reason=None, reward_mode='binary'):
    """离线单条检查默认保留旧二元协议；在线使用绑定EOS的奖励工厂。"""
    result = classify_sql(prediction, db_id, reference_sql, reward_eligible, finish_reason)
    if reward_mode == 'structured':
        result = add_structure_feedback(prediction, reference_sql, result, db_id)
    return {**result, 'reward': reward_from_classification(result, reward_mode), 'reward_mode': reward_mode}


def sql_execution_reward(completions, db_id, reference_sql, reward_eligible, **kwargs):
    """旧离线二元接口；在线GRPO必须使用make_sql_execution_reward绑定EOS。"""
    if 'completion_ids' in kwargs:
        raise ValueError('在线回答必须用make_sql_execution_reward，不能遗漏EOS截断判定')
    if not (len(completions) == len(db_id) == len(reference_sql) == len(reward_eligible)):
        raise ValueError('回答与奖励元数据未对齐')
    scores = []
    reasons = kwargs.get('finish_reason')
    if reasons is None:
        reasons = [None] * len(completions)
    if len(reasons) != len(completions):
        raise ValueError('截断标记与回答数量未对齐')
    for completion, database, gold, eligible, reason in zip(
            completions, db_id, reference_sql, reward_eligible, reasons):
        if isinstance(completion, list):
            if len(completion) != 1 or completion[0].get('role') != 'assistant':
                raise ValueError('只接受单条assistant回答')
            text = completion[0]['content']
        else:
            text = completion
        scores.append(score_sql(text, database, gold, eligible, reason)['reward'])
    return scores


def make_sql_execution_reward(reward_mode, eos_token_id, group_size=4):
    """构造具名TRL回调，依据真实回答token判定截断，并核对同题分组。"""
    if reward_mode not in REWARD_MODES or not isinstance(eos_token_id, int):
        raise ValueError('必须指定奖励方案及与TRL一致的单个EOS ID')
    if group_size < 2:
        raise ValueError('GRPO每题至少两个回答')

    def reward(completions, completion_ids, db_id, reference_sql, reward_eligible, id, **kwargs):
        count = len(completions)
        if not all(len(items) == count for items in [completion_ids, db_id, reference_sql, reward_eligible, id]):
            raise ValueError('回答、token和奖励元数据数量不一致')
        if count == 0 or count % group_size:
            raise ValueError('本地采样批必须包含完整同题组')
        prompts = kwargs.get('prompts')
        if prompts is not None and len(prompts) != count:
            raise ValueError('prompt与回答数量不一致')
        for start in range(0, count, group_size):
            for values in [id, db_id, reference_sql, reward_eligible]:
                if any(values[j] != values[start] for j in range(start, start + group_size)):
                    raise ValueError('同题组内ID、数据库、参考或准入标记错位')
            if prompts is not None and any(prompts[j] != prompts[start] for j in range(start, start + group_size)):
                raise ValueError('同题组内提示词不一致')
        details = []
        for index, completion in enumerate(completions):
            tokens = completion_ids[index]
            if hasattr(tokens, 'tolist'):
                tokens = tokens.tolist()
            if not isinstance(tokens, (list, tuple)) or not tokens:
                raise ValueError('回答token缺失，不能默认已正常结束')
            finish = 'eos' if eos_token_id in tokens else 'length'
            if isinstance(completion, list):
                if len(completion) != 1 or completion[0].get('role') != 'assistant':
                    raise ValueError('仅接受单条assistant回答')
                text = completion[0]['content']
            else:
                text = completion
            result = score_sql(text, db_id[index], reference_sql[index], reward_eligible[index], finish, reward_mode)
            details.append({'id': id[index], 'db_id': db_id[index], 'finish_reason': finish,
                            'completion_tokens': len(tokens), **result})
        # 训练回调可读取最近一批诊断；只保留一批，避免长训练积累所有结果。
        reward.last_batch_details = details
        return [item['reward'] for item in details]

    reward.__name__ = 'sql_execution_' + reward_mode
    reward.last_batch_details = []
    return reward
