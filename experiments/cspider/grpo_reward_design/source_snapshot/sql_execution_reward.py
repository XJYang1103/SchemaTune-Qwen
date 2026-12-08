"""GRPO的执行一致奖励；复用项目只读SQLite协议，不把执行一致当语义证明。"""
from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.evaluate_sql import execute_sql, extract_sql, results_equal

DB_ROOT = Path('/data/SchemaTune-Qwen/datasets/raw/cspider/full_CSpider/CSpider/database')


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


def score_sql(prediction, db_id, reference_sql, reward_eligible, finish_reason=None):
    """给单条SQL评分；参考异常抛错，不能误当成模型得0分。"""
    if reward_eligible is not True:
        raise ValueError('样本未通过本轮奖励准入，禁止进入训练更新')
    gold = reference_result(db_id, reference_sql)
    if finish_reason == 'length':
        return {'reward': 0.0, 'reason': 'truncated', 'prediction_status': 'not_executed'}
    sql, removed_fence = extract_sql(prediction)
    result = execute_sql(DB_ROOT / db_id / (db_id + '.sqlite'), sql, timeout=10)
    match = results_equal(gold, result)
    return {'reward': float(match), 'reason': 'execution_match' if match else 'execution_mismatch_or_failure',
            'prediction_status': result['status'], 'prediction_error': result.get('error'),
            'reference_rows': len(gold['rows']), 'prediction_rows': len(result.get('rows', [])),
            'removed_code_fence': removed_fence}


def sql_execution_reward(completions, db_id, reference_sql, reward_eligible, **kwargs):
    """TRL自定义奖励入口；finish_reason缺失时由训练器负责屏蔽截断回答。"""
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
