"""对固定前后预测做保守错误归类，不改SQL、参考答案或评价规则。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import sqlglot
from sqlglot import exp
from evaluate_sql import normalize_em_aliases


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def simple_tree(sql):
    sql, _ = normalize_em_aliases(sql)
    tree = sqlglot.parse_one(sql, read="sqlite")
    if not isinstance(tree, exp.Select) or len(list(tree.find_all(exp.Select))) != 1:
        return None
    tables = list(tree.find_all(exp.Table))
    # 仅单表查询移除表别名和列限定，避免误把JOIN不同来源的列当成相同。
    if len(tables) == 1 and not tree.args.get("with_"):
        tables[0].set("alias", None)
        for column in tree.find_all(exp.Column):
            column.set("table", None)
    for identifier in tree.find_all(exp.Identifier):
        identifier.set("this", identifier.this.lower())
    return tree


def executable_difference(gold, prediction):
    try:
        left, right = simple_tree(gold), simple_tree(prediction)
        if left is None or right is None:
            return "complex_query_requires_review"
        a, b = left.copy(), right.copy()
        da, db = bool(a.args.get("distinct")), bool(b.args.get("distinct"))
        a.set("distinct", None); b.set("distinct", None)
        if da != db and a.sql() == b.sql():
            return "dropped_distinct_only" if da else "added_distinct_only"
        a, b = left.copy(), right.copy()
        cols_a = [item.sql() for item in a.expressions]
        cols_b = [item.sql() for item in b.expressions]
        a.set("expressions", []); b.set("expressions", [])
        if cols_a != cols_b and Counter(cols_a) == Counter(cols_b) and a.sql() == b.sql():
            return "output_column_order_only"
    except Exception:
        pass
    return "other_executable_mismatch_requires_review"


def execution_error(error, schema):
    match = re.search(r"no such column: (.+)", error)
    if match:
        name = match.group(1).rsplit(".", 1)[-1].strip('"`[]').lower()
        columns = {column.lower() for owner, column in schema["column_names_original"] if owner >= 0}
        if name in columns:
            return "existing_column_wrong_qualifier_or_scope"
        simplify = lambda value: re.sub(r"[^a-z0-9]", "", value)
        if simplify(name) and any(simplify(name) == simplify(column) for column in columns):
            return "real_column_renamed"
        return "column_not_in_schema"
    if "no such table" in error:
        return "table_not_in_schema"
    if "ambiguous column" in error:
        return "ambiguous_column"
    return "other_execution_error"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--schemas", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    before = {row["id"]: row for row in read_jsonl(args.baseline)}
    after = {row["id"]: row for row in read_jsonl(args.candidate)}
    refs = {row["id"]: row for row in read_jsonl(args.references)}
    schemas = {row["db_id"]: row for row in json.loads(args.schemas.read_text())}
    if set(before) != set(after):
        raise ValueError("前后评价样本不一致")
    rows = []
    for sample_id, base in before.items():
        candidate = after[sample_id]
        eligible = base["reference_quality"]["execution_eligible"]
        regressed = base["execution_match"] == 1 and candidate["execution_match"] == 0
        new_error = base["prediction_execution"]["status"] == "ok" and candidate["prediction_execution"]["status"] != "ok"
        fixed_error = base["prediction_execution"]["status"] != "ok" and candidate["prediction_execution"]["status"] == "ok"
        if not (regressed or new_error or fixed_error):
            continue
        status = candidate["prediction_execution"]["status"]
        error = candidate["prediction_execution"].get("error", "")
        category = execution_error(error, schemas[base["db_id"]]) if status != "ok" else executable_difference(candidate["gold_sql"], candidate["prediction_sql"]) if regressed else "execution_error_fixed"
        rows.append({"id": sample_id, "db_id": base["db_id"], "execution_eligible": eligible,
                     "regressed": regressed, "new_execution_error": new_error, "execution_error_fixed": fixed_error,
                     "category": category, "question": refs[sample_id]["input"].split("问题：\n")[-1],
                     "gold_sql": candidate["gold_sql"], "baseline_sql": base["prediction_sql"],
                     "candidate_sql": candidate["prediction_sql"], "candidate_error": error,
                     "candidate_em_status": candidate["em_normalized"]["status"]})
    summary = {"method": "缺失字段按数据库Schema核对；DISTINCT/列顺序仅在其余规范化结构一致时自动确认；复杂语义原因留待人工复核。分类不修改预测或分数。", "groups": {}}
    for name, selected in [("full", rows), ("reference_checked", [r for r in rows if r["execution_eligible"]])]:
        regressions = [r for r in selected if r["regressed"]]
        errors = [r for r in selected if r["new_execution_error"]]
        summary["groups"][name] = {"regressions": len(regressions), "regression_categories": dict(Counter(r["category"] for r in regressions)),
             "regression_databases": dict(Counter(r["db_id"] for r in regressions)),
             "new_execution_errors": len(errors), "new_error_categories": dict(Counter(r["category"] for r in errors)),
             "execution_errors_fixed": sum(r["execution_error_fixed"] for r in selected)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "details.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
