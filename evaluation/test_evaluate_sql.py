"""验证评价规则的边界情况；使用临时数据库，不读取正式测试集。"""

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import nltk

import evaluate_sql as metrics


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nltk.data.path.insert(0, "/data/SchemaTune-Qwen/cache/nltk_data")
        nltk.word_tokenize("SELECT name FROM head")
        metrics.load_spider()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.database = Path(self.temporary.name) / "demo.sqlite"
        with sqlite3.connect(self.database) as connection:
            connection.execute("CREATE TABLE head (id INTEGER PRIMARY KEY, name TEXT, age INTEGER)")
            connection.executemany("INSERT INTO head VALUES (?, ?, ?)", [(1, "甲", 55), (2, "乙", 56), (3, "丙", 60), (4, "丁", 60), (5, None, None)])
        self.schema = {"db_id": "demo", "table_names_original": ["head"],
                       "column_names_original": [[-1, "*"], [0, "id"], [0, "name"], [0, "age"]],
                       "primary_keys": [1], "foreign_keys": []}

    def tearDown(self):
        self.temporary.cleanup()

    def pair(self, gold, prediction, **kwargs):
        return metrics.score_pair(self.database, gold, prediction, self.schema, **kwargs)

    def test_alias_is_equivalent(self):
        result = self.pair("SELECT count(*) FROM head WHERE age > 56", "SELECT COUNT(*) FROM head AS h WHERE h.age > 56;")
        self.assertEqual(result["execution_match"], 1)
        self.assertEqual(result["em"]["score"], 1)

    def test_wrong_boundary(self):
        result = self.pair("SELECT count(*) FROM head WHERE age > 56", "SELECT count(*) FROM head WHERE age >= 56")
        self.assertEqual(result["prediction_execution"]["status"], "ok")
        self.assertEqual(result["execution_match"], 0)

    def test_wrong_literal_can_pass_em(self):
        result = self.pair("SELECT count(*) FROM head WHERE age > 56", "SELECT count(*) FROM head WHERE age > 60")
        self.assertEqual(result["execution_match"], 0)
        self.assertEqual(result["em"]["score"], 1)

    def test_wrong_column(self):
        result = self.pair("SELECT age FROM head", "SELECT ages FROM head")
        self.assertEqual(result["prediction_execution"]["status"], "error")
        self.assertEqual(result["execution_match"], 0)

    def test_repeated_rows_are_preserved(self):
        result = self.pair("SELECT age FROM head", "SELECT DISTINCT age FROM head")
        self.assertEqual(result["execution_match"], 0)

    def test_unordered_rows_allow_different_order(self):
        result = self.pair("SELECT id FROM head", "SELECT id FROM head ORDER BY id DESC")
        self.assertEqual(result["execution_match"], 1)

    def test_ordered_rows_require_same_order(self):
        result = self.pair("SELECT id FROM head ORDER BY id ASC", "SELECT id FROM head ORDER BY id DESC")
        self.assertEqual(result["execution_match"], 0)

    def test_nested_order_does_not_force_outer_order(self):
        self.assertFalse(metrics.parse_query("SELECT * FROM (SELECT id FROM head ORDER BY id)"))
        self.assertTrue(metrics.parse_query("SELECT * FROM (SELECT id FROM head) ORDER BY id"))

    def test_column_order_is_strict(self):
        result = self.pair("SELECT id, name FROM head", "SELECT name, id FROM head")
        self.assertEqual(result["execution_match"], 0)

    def test_empty_result_still_checks_columns(self):
        result = self.pair("SELECT name FROM head WHERE id < 0", "SELECT name, age FROM head WHERE id < 0")
        self.assertEqual(result["execution_match"], 0)
        self.assertEqual(self.pair("SELECT name FROM head WHERE id < 0", "SELECT name FROM head WHERE id < -1")["execution_match"], 1)

    def test_null_results(self):
        self.assertEqual(self.pair("SELECT name FROM head WHERE id = 5", "SELECT name FROM head WHERE id = 5")["execution_match"], 1)

    def test_literal_semicolon_is_not_multiple_statements(self):
        self.assertEqual(metrics.execute_sql(self.database, "SELECT ';' AS value")["status"], "ok")

    def test_only_whole_answer_fence_is_removed(self):
        result = self.pair("SELECT age FROM head", "```sql\nSELECT age FROM head;\n```")
        self.assertEqual(result["execution_match"], 1)
        self.assertTrue(result["removed_code_fence"])
        self.assertEqual(self.pair("SELECT age FROM head", "答案如下：SELECT age FROM head")["prediction_execution"]["status"], "error")

    def test_write_and_multiple_statements_are_denied(self):
        before = metrics.file_hash(self.database)
        for sql in ["DROP TABLE head", "DELETE FROM head RETURNING id", "SELECT 1; DROP TABLE head", "ATTACH DATABASE ':memory:' AS another", "PRAGMA user_version=1", "SELECT load_extension('anything')"]:
            self.assertNotEqual(metrics.execute_sql(self.database, sql)["status"], "ok", sql)
        self.assertEqual(metrics.file_hash(self.database), before)
        result = self.pair("SELECT age FROM head", "SELECT age FROM head; DROP TABLE head")
        self.assertEqual(result["em"]["score"], 0)

    def test_timeout(self):
        sql = "WITH RECURSIVE n(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM n) SELECT sum(x) FROM n"
        self.assertEqual(metrics.execute_sql(self.database, sql, timeout=.05)["status"], "timeout")

    def test_row_limit(self):
        self.assertEqual(metrics.execute_sql(self.database, "SELECT * FROM head", max_rows=2)["status"], "resource_limit")

    def test_bad_utf8_and_blob_are_distinguished(self):
        with sqlite3.connect(self.database) as connection:
            connection.execute("INSERT INTO head VALUES (6, CAST(x'ff' AS TEXT), 40)")
        self.assertEqual(self.pair("SELECT name FROM head WHERE id = 6", "SELECT name FROM head WHERE id = 6")["execution_match"], 1)
        self.assertEqual(self.pair("SELECT name FROM head WHERE id = 6", "SELECT CAST(name AS BLOB) FROM head WHERE id = 6")["execution_match"], 0)

    def test_missing_prediction_keeps_denominator(self):
        gold = [{"id": "a", "db_id": "demo"}, {"id": "b", "db_id": "demo"}]
        aligned = metrics.align_predictions(gold, [{"id": "b", "prediction": "SELECT 1"}])
        self.assertEqual(len(aligned), 2)
        self.assertTrue(aligned[0][2])
        missing = self.pair("SELECT age FROM head", "")
        matched = self.pair("SELECT age FROM head", "SELECT age FROM head")
        summary = metrics.summarize([{**missing, "prediction_missing": True}, {**matched, "prediction_missing": False}])
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["execution_accuracy"], .5)
        self.assertEqual(summary["executable_rate"], .5)

    def test_invalid_alignment_is_rejected(self):
        gold = [{"id": "a", "db_id": "demo"}]
        for predictions in [[{"id": "a", "prediction": "SELECT 1"}] * 2,
                            [{"id": "unknown", "prediction": "SELECT 1"}],
                            [{"id": "a", "db_id": "wrong", "prediction": "SELECT 1"}]]:
            with self.assertRaises(ValueError):
                metrics.align_predictions(gold, predictions)

    def test_unexecutable_gold_is_not_excluded(self):
        result = self.pair("SELECT nonexistent FROM head", "SELECT age FROM head")
        summary = metrics.summarize([result])
        self.assertEqual(summary["total"], 1)
        self.assertEqual(summary["execution_accuracy"], 0)
        self.assertEqual(summary["gold_status_counts"], {"error": 1})

    def test_isolated_worker(self):
        result = metrics.score_isolated(self.database, "SELECT age FROM head", "SELECT age FROM head", self.schema, 1.0, 100000, 16777216)
        self.assertEqual(result["execution_match"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
