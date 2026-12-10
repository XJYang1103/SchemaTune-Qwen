"""SQL的保守组件相似度；不是语义正确性证明，不替代执行奖励。

普通常量仅保留类型；LIMIT/OFFSET保留数值。复杂CTE、窗口与歧义列显式拒绝。
八类组件等权，组件内采用多重集合F1；缺少双方组件不赠送分数。
"""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import sqlglot
from sqlglot import exp


SCHEMA_PATH = Path('/data/SchemaTune-Qwen/datasets/raw/cspider/full_CSpider/CSpider/tables.json')
COMPONENTS = ('select', 'from_join', 'where', 'group', 'having', 'order', 'limit', 'nesting')


class UnsupportedStructure(ValueError):
    """不能可靠消歧时不猜测，也不提供结构奖励。"""


@lru_cache(maxsize=256)
def _schema(db_id):
    if db_id is None:
        return {}
    for entry in json.loads(SCHEMA_PATH.read_text()):
        if entry['db_id'] == db_id:
            tables = {name.lower(): set() for name in entry['table_names_original']}
            for owner, column in entry['column_names_original']:
                if owner >= 0:
                    tables[entry['table_names_original'][owner].lower()].add(column.lower())
            return tables
    raise UnsupportedStructure('schema_unknown_database')


def _features(sql, db_id):
    if not isinstance(sql, str) or len(sql) > 100000:
        raise ValueError('invalid_sql_text')
    statements = [s for s in sqlglot.parse(sql, read='sqlite') if s is not None]
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise UnsupportedStructure('single_readonly_query_required')
    tree = statements[0]
    if any(tree.find_all(exp.With, exp.Window, exp.Lateral)):
        raise UnsupportedStructure('cte_window_lateral_not_supported')
    schema = _schema(db_id)
    features = {key: Counter() for key in COMPONENTS}

    def record(role, path, signature):
        # 保留完整组件及其子树；不能用仅单侧召回率靠堆砌列名刷分。
        features[role][json.dumps((path, signature), ensure_ascii=False, sort_keys=True)] += 1

    def query(node, path, parents):
        if isinstance(node, exp.Subquery):
            node = node.this
        if isinstance(node, exp.SetOperation):
            kind = (node.key, node.args.get('distinct', True))
            record('nesting', path, kind)
            left = query(node.this, path + '/left', parents)
            right = query(node.expression, path + '/right', parents)
            if node.args.get('order') or node.args.get('limit') or node.args.get('offset'):
                raise UnsupportedStructure('set_order_limit_not_supported')
            return (kind, left, right)
        if not isinstance(node, exp.Select):
            raise UnsupportedStructure('unsupported_query_type')
        unsupported = set(node.args) - {'kind', 'hint', 'distinct', 'expressions', 'limit', 'exclude',
            'operation_modifiers', 'from_', 'joins', 'where', 'group', 'having', 'order', 'offset'}
        if any(node.args[k] for k in unsupported) or node.args.get('exclude') or node.args.get('operation_modifiers'):
            raise UnsupportedStructure('unsupported_select_modifier')
        sources = []
        from_node = node.args.get('from_')
        if from_node is not None:
            sources.append(from_node.this)
        sources.extend(j.this for j in node.args.get('joins', []))
        aliases, occurrence = {}, Counter()
        for index, source in enumerate(sources):
            if isinstance(source, exp.Table):
                if source.db or source.catalog:
                    raise UnsupportedStructure('qualified_database_not_supported')
                table = source.name.lower()
                occurrence[table] += 1
                target = (table, occurrence[table])
            elif isinstance(source, exp.Subquery) and source.alias:
                target = ('derived', index)
            else:
                raise UnsupportedStructure('unsupported_from_source')
            alias = source.alias_or_name.lower()
            if alias in aliases:
                raise UnsupportedStructure('duplicate_source_alias')
            aliases[alias] = target
        env = [aliases, *parents]
        output_aliases = {p.alias.lower(): p.this for p in node.expressions if isinstance(p, exp.Alias)}
        nested = [0]

        def canon(value, role, literal_values=False, expand_output=False):
            if value is None or isinstance(value, (bool, int, float, str)):
                return value
            if isinstance(value, list):
                return tuple(canon(x, role, literal_values, expand_output) for x in value)
            if isinstance(value, exp.Alias):
                return canon(value.this, role, literal_values, expand_output)
            if isinstance(value, exp.Column):
                name, owner = value.name.lower(), value.table.lower()
                if owner:
                    matches = [(depth, scope[owner]) for depth, scope in enumerate(env) if owner in scope]
                    if not matches:
                        raise UnsupportedStructure('unresolved_qualified_column')
                    depth, target = matches[0]
                else:
                    if expand_output and name in output_aliases:
                        return canon(output_aliases[name], role, literal_values, False)
                    matches = []
                    for depth, scope in enumerate(env):
                        candidates = set(scope.values())
                        if schema:
                            candidates = {t for t in candidates if t[0] != 'derived' and name in schema.get(t[0], set())}
                        if len(candidates) == 1:
                            matches = [(depth, next(iter(candidates)))];break
                        if len(candidates) > 1:
                            raise UnsupportedStructure('ambiguous_unqualified_column')
                    if not matches:
                        raise UnsupportedStructure('unresolved_unqualified_column')
                    depth, target = matches[0]
                result = ('column', depth, target, name)
            elif isinstance(value, exp.Literal):
                result = ('literal', 'text' if value.is_string else 'number', value.this if literal_values else '?')
            elif isinstance(value, exp.Table):
                result = ('table', aliases[value.alias_or_name.lower()])
            elif isinstance(value, (exp.Subquery, exp.Query)):
                nested[0] += 1
                result = ('query', query(value, path + '/sub' + str(nested[0]), env))
            else:
                # 保留运算符、函数与有序参数；不做未经证明的语义等价化简。
                if isinstance(value, (exp.Binary, exp.Unary, exp.Func, exp.Ordered, exp.Distinct)):
                    # 错列会使完整比较子树不匹配；局部类型仍区分<=与>=、AVG与MAX。
                    local_kind = (value.key, value.name.lower() if isinstance(value, exp.Anonymous) else None)
                    if isinstance(value, exp.Ordered):
                        local_kind += (bool(value.args.get('desc')), value.args.get('nulls_first'))
                    record(role, path, ('operator_or_function', local_kind))
                result = (value.key, tuple((k, canon(v, role, literal_values, expand_output))
                    for k, v in sorted(value.args.items()) if v is not None and k not in {'alias', 'comments'}))
            record(role, path, result)
            return result

        signature = []
        if path != 'root':
            record('nesting', path, ('select_scope',))
        if node.args.get('distinct') is not None:
            signature.append(canon(node.args['distinct'], 'select'))
        for index, projection in enumerate(node.expressions):
            item = canon(projection, 'select')
            # 项目EX固定结果列顺序，因此显式保留投影位置。
            record('select', path, ('projection_position', index, item))
            signature.append(item)
        if sources:
            signature.append(canon(sources[0], 'from_join'))
        for join in node.args.get('joins', []):
            signature.append(canon(join, 'from_join'))
        for key, role in [('where', 'where'), ('group', 'group'), ('having', 'having'),
                          ('order', 'order'), ('limit', 'limit'), ('offset', 'limit')]:
            if node.args.get(key) is not None:
                signature.append(canon(node.args[key], role, role == 'limit', role in {'order', 'group', 'having'}))
        return tuple(signature)

    query(tree, 'root', [])
    return features


@lru_cache(maxsize=2048)
def _reference_features(sql, db_id):
    return _features(sql, db_id)


def structure_similarity(prediction_sql, reference_sql, db_id=None):
    """返回可审计组件F1；不支持/解析失败时score=0且明确记录状态。

    允许某些常量不同取得S=1，但这永远不代表EX正确。调用方应仅给小额部分奖励。
    不在此函数中执行数据库查询，也不修改参考SQL。
    """
    try:
        gold = _reference_features(reference_sql, db_id)
    except Exception as error:
        return {'score': 0.0, 'status': 'reference_structure_unavailable', 'reason': str(error)[:240], 'components': {}}
    try:
        prediction = _features(prediction_sql, db_id)
    except Exception as error:
        return {'score': 0.0, 'status': 'prediction_structure_unavailable', 'reason': str(error)[:240], 'components': {}}
    components, scores = {}, []
    for role in COMPONENTS:
        a, b = prediction[role], gold[role]
        count_a, count_b = sum(a.values()), sum(b.values())
        if not count_a and not count_b:
            continue
        overlap = sum((a & b).values())
        score = 2 * overlap / (count_a + count_b)
        scores.append(score)
        components[role] = {'score': score, 'matched': overlap, 'prediction_count': count_a,
            'reference_count': count_b, 'prediction_only': dict(a - b), 'reference_only': dict(b - a)}
    return {'score': sum(scores) / len(scores) if scores else 0.0,
            'status': 'ok', 'components': components}
