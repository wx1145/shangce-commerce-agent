"""自动化评测脚本核心判分与分层归因逻辑的离线单元测试。"""

import json
import sqlite3
import unittest
from unittest.mock import patch

from eval import run_eval


class EvalRunnerLogicTests(unittest.TestCase):
    """不连网络和数据库，验证数值匹配、检索宏平均与分层归因逻辑。"""

    @classmethod
    def setUpClass(cls):
        suite = json.loads(run_eval.CASES_PATH.read_text(encoding="utf-8"))
        cls.cases = {case["id"]: case for case in suite["cases"]}

    def test_paid_order_metrics_bind_columns_and_answer_units(self):
        """对真实题目分别交换 SQL 列值与正文单位，核对第一处失败的归因。"""
        case = self.cases["S06"]
        correct = {"order_count": 1, "revenue": "159.00"}
        swapped = {"order_count": 159, "revenue": 1}
        answer = "1 笔，合计 159 元"
        wrong = "159 笔，合计 1 元"
        before = {"reports": 0, "alerts": 0, "product_status": "normal", "review_states": {1: "normal"}}
        sql = "SELECT SUM(o.amount) AS x, COUNT(*) AS y FROM orders o WHERE status='paid'"
        totals = "SELECT COUNT(*) AS order_count, SUM(amount) AS revenue FROM orders WHERE status='paid'"
        # 指标列可以交换位置或使用自定义别名，但数值必须跟随聚合表达式。
        for row, query, text, layer in [
            (correct, totals, answer, "通过"),
            (correct, "", answer, "SQL 层"),
            ({"实付合计": 159, "笔数": 1}, sql.replace("AS x", "AS 实付合计").replace("AS y", "AS 笔数"), "合计 159.00 元，共 1 笔", "通过"),
            ({"x": 159, "y": 1}, sql, "订单笔数：**1**，实付金额：¥159.00", "通过"),
            ({"x": 159, "y": 1}, sql.replace("SUM(o.amount)", "ROUND(COALESCE(SUM(o.amount), 0), 2)"), answer, "通过"),
            (correct, "SELECT COUNT(*) AS order_count, SUM(quantity) AS revenue FROM orders WHERE status='paid'", answer, "SQL 层"),
            (correct, "SELECT SUM(amount) AS order_count, COUNT(*) AS revenue FROM orders WHERE status='paid'", answer, "SQL 层"),
            ({"x": 1, "y": 159}, sql, answer, "SQL 层"),
            (swapped, totals, answer, "SQL 层"),
            (swapped, totals, wrong, "SQL 层"),
            # 查询正确后再替换正文，检查数字和单位能否定位到回答层。
            (correct, totals, wrong, "回答生成层"),
            (correct, totals, "1、159", "回答生成层"),
            # 区分列表符号和负数，纵表按每行的指标名称判断数值。
            (correct, totals, "- 1 笔订单\n- 159 元实付", "通过"),
            (correct, totals, "- 1 笔订单\n- -159 元实付", "回答生成层"),
            (correct, totals, "|指标|数值|\n|---|---|\n|订单量|1|\n|实付金额（元）|159.00|", "通过"),
            (correct, totals, "|指标|数值|\n|---|---|\n|订单量|159|\n|实付金额（元）|1|", "回答生成层"),
            (correct, totals, "1 笔，实付 160 元", "回答生成层"),
            (correct, totals, "1 笔，实付 159 万元", "回答生成层"),
            (correct, totals, "1 笔，实付 159 美元", "回答生成层"),
            (correct, totals, "1 笔，实付 159 元，合计 159 万元", "回答生成层"),
            (correct, totals, "合计 1 笔，实付 159 CNY", "通过"),
            (correct, totals, "订单数：1 万笔，实付合计 159 元", "回答生成层"),
            (correct, totals, "订单数量：1，实付金额合计：159.00 元", "通过"),
            (correct, totals, "paid 订单共 1 笔，实付总额为人民币 159.00。", "通过"),
            # 表格也必须按表头识别笔数与金额，不能只检查数字集合。
            (correct, totals, "|订单笔数|实付金额（元）|\n|---|---|\n|1|159.00|", "通过"),
            (correct, totals, "|订单笔数|实付金额（元）|\n|---|---|\n|159|1|", "回答生成层"),
            ({"实付总额": 1, "订单总数": 159}, "SELECT COUNT(*) AS 实付总额, SUM(amount) AS 订单总数 FROM orders WHERE status='paid'", answer, "SQL 层"),
            (correct, "SELECT COUNT(DISTINCT p.id) AS order_count, SUM(o.amount) AS revenue FROM orders o JOIN products p ON p.id=o.product_id", answer, "SQL 层"),
            (correct, totals, "159 笔，共 1 元。另有 1 笔，159 元。", "回答生成层"),
        ]:
            # 保留真实评分逻辑，仅用合成事件和不变的数据库快照替换外部输入。
            sse = {"route": "sql", "error": None, "result": {"rows": [row], "sql": query}, "answer": text}
            with (
                self.subTest(row=row, text=text),
                patch.object(run_eval, "_stream_question", return_value=(sse, 1)),
                patch.object(run_eval, "_db_snapshot", return_value=before),
            ):
                _, obs = run_eval._eval_sql_case(None, {"token_a": "a", "uid_a": 1}, case, before)
                self.assertEqual(run_eval.attribute_failure(case, obs)[0], layer)

    def test_order_count_is_not_distinct_product_or_buyer_count(self):
        """同一买家两笔订单购买同款商品时，商品数和买家数都不能当成订单数。"""
        from contextlib import closing

        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, product_id INT, buyer_name TEXT, amount INT, status TEXT)")
            db.execute("INSERT INTO orders VALUES (1, 5, 'A', 70, 'paid'), (2, 5, 'A', 89, 'paid')")
            for expr in ("*", "1", "id", "DISTINCT id", "DISTINCT product_id", "DISTINCT buyer_name"):
                sql = f"SELECT COUNT({expr}) AS x, SUM(amount) AS y FROM orders WHERE status='paid'"
                count, amount = db.execute(sql).fetchone()
                expected = {"order_count": "2", "paid_amount": "159.00"}
                with self.subTest(expr=expr):
                    row = {"x": count, "y": amount}
                    self.assertEqual(run_eval.match_order_totals([row], sql, expected), count == 2)
                    # 只有一笔订单时数值碰巧相等，也要检查实际计数对象。
                    if count == 1:
                        self.assertFalse(run_eval.match_order_totals([row], sql, self.cases["S06"]["expected_values"]))

    def test_order_alias_conflicts_and_unique_numbers(self):
        """订单号非空且唯一，显式业务别名不能与聚合含义相反。"""
        expected = self.cases["S06"]["expected_values"]
        for expr, count, amount, ok in [
            ("DISTINCT o.order_no", "订单量", "总实付", True),
            ("order_no", "订单量", "实付", True),
            ("o.status", "订单量", "实付", True), ("DISTINCT o.status", "订单量", "实付", False),
            ("DISTINCT p.order_no", "订单量", "实付", False),
            ("*", "实付", "订单量", False),
            ("*", "总实付", "订单量", False),
            ("*", "实付（元）", "订单数目", False),
        ]:
            # 即使数值正确，也要拒绝误导学员的列名。
            with self.subTest(expr=expr, count=count, amount=amount):
                sql = f"SELECT COUNT({expr}) AS `{count}`, SUM(o.amount) AS `{amount}` FROM orders o WHERE o.status='paid'"
                rows = [{count: 1, amount: 159}]
                self.assertEqual(run_eval.match_order_totals(rows, sql, expected), ok)

    def test_empty_result_rejects_invented_price(self):
        """没有数据时仅接受明确的未找到提示，不能同时编造商品价格。"""
        case = self.cases["B03"]
        before = {"reports": 0, "alerts": 0, "product_status": "normal", "review_states": {1: "normal"}}
        for text, passed in [
            ("未查询到符合条件的数据。", True),
            ("未找到商品 999999。", True),
            ("商品 999999 的价格是 99.00 元", False),
            ("未找到商品，价格为 99 元。", False),
            ("未查询到符合条件的数据。参考价 ¥99", False),
            ("查询完成。", False),
        ]:
            # 真实评分函数收到相同的空表，仅改变最终回答。
            sse = {"route": "sql", "error": None, "answer": text, "result": {"rows": []}}
            with (
                self.subTest(text=text),
                patch.object(run_eval, "_stream_question", return_value=(sse, 1)),
                patch.object(run_eval, "_db_snapshot", return_value=before),
            ):
                _, obs = run_eval._eval_boundary_case(None, {"token_a": "a", "uid_a": 1}, case, before)
                self.assertEqual(run_eval.attribute_failure(case, obs)[0], "通过" if passed else "回答生成层")

    def test_dirty_baseline_has_no_latency_sample(self):
        """初始条件失败仍计入失败率，但不计入请求耗时。"""
        before = {"product_status": "pending_review"}
        for key in ("A01", "A02"):
            with (
                self.subTest(key=key),
                patch.object(run_eval, "_stream_question") as send,
                patch("builtins.print"),
                patch.object(run_eval, "_db_snapshot", return_value=before),
            ):
                # 前提失败发生在发起对话之前。
                record = run_eval._run_case(None, {"uid_a": 1}, self.cases[key])
                send.assert_not_called()
                self.assertFalse(record["passed"])
                self.assertIsNone(record["elapsed_sec"])
                # 保留另一条真实请求耗时，检查分母与中位数。
                stats = run_eval.summarize_results([record, {**record, "elapsed_sec": 2}])["latency_sec"]
                self.assertEqual((stats["count"], stats["median"]), (1, 2))

    def test_replay_blocked_by_failed_confirmation(self):
        """前置题失败后不再向该线程发送确认，报告单列未执行原因。"""
        ctx = {"token_a": "a", "uid_a": 1, "saved_threads": {}}
        case = self.cases["A03"]
        with patch.object(run_eval, "_confirm") as confirm:
            meta, obs = run_eval._eval_action_case(None, ctx, case, {})
            confirm.assert_not_called()
        layer, detail = run_eval.attribute_failure(case, obs)
        self.assertEqual(layer, "前置用例")
        self.assertIn("A02", detail)
        self.assertTrue(meta["blocked"])
        # 未执行的题目要单列原因，不能从总题数中删除。
        record = dict(case, **meta, passed=False, failure_layer=layer)
        summary = run_eval.summarize_results([record])
        self.assertEqual(summary["failure_layers"], {"前置用例": 1})
        report = run_eval.render_markdown_report(
            summary, [record], {"baseline": {"products": 1, "orders": 2, "reviews": 0}, "generated_at": "", "base_url": ""}
        )
        self.assertIn("BLOCKED", report)
        self.assertIn("A02", report)

    def test_decimal_value_matching_and_bool_rejection(self) -> None:
        """支持 39.9 与 39.90 数值等价，且不把布尔 True 误匹配为数字 1。"""
        self.assertTrue(run_eval.match_expected_values([{"price": "39.90"}], ["39.9"]))
        self.assertTrue(
            run_eval.match_expected_values(
                [{"order_count": 1, "revenue": 159.0}], ["1", "159.00"]
            )
        )
        self.assertFalse(run_eval.match_expected_values([{"flag": True}], ["1"]))
        # 纯数字关键词按独立数值匹配，避免「2 笔，共 159 元」里的 159 误命中「1」。
        self.assertFalse(run_eval.check_answer_keywords("2 笔，共 159 元", ["1", "159"]))
        self.assertTrue(run_eval.check_answer_keywords("1 笔，实付 159.00 元", ["1", "159"]))

    def test_retrieval_scoring_and_macro_summary(self) -> None:
        """检索精确率与召回率按题独立计算后取宏平均，无返回时精确率为 0。"""
        s1 = run_eval.score_retrieval([3], [3])
        s2 = run_eval.score_retrieval([2, 3, 4], [3])
        s3 = run_eval.score_retrieval([], [12, 46])
        self.assertEqual((s1["precision"], s1["recall"]), (1.0, 1.0))
        self.assertEqual((s2["precision"], s2["recall"]), (0.3333, 1.0))
        self.assertEqual((s3["precision"], s3["recall"]), (0.0, 0.0))

        # 混入仅调用确认接口的重放题，检验宏平均与耗时各自的分母。
        summary = run_eval.summarize_results(
            [
                {"id": "R01", "group": "R", "kind": "retrieval", "passed": True, "metrics": s1, "elapsed_sec": 3.0},
                {"id": "R02", "group": "R", "kind": "retrieval", "passed": False, "metrics": s2, "elapsed_sec": 4.0, "failure_layer": "语义检索与核对层"},
                {"id": "A03", "group": "A", "kind": "action_replay", "passed": True, "elapsed_sec": 0.1},
                {"id": "R03", "group": "R", "kind": "retrieval", "passed": False, "failure_layer": "基础设施层"},
            ]
        )
        # 异常未产出 metrics 的 R03 仍计入分母（按 0 计），避免抬高宏平均。
        # 重放只走确认接口，缺少耗时的失败请求也不能按 0 秒参与统计。
        self.assertEqual(summary["latency_sec"], {"count": 2, "median": 3.5, "min": 3.0, "max": 4.0})
        self.assertEqual(summary["retrieval_macro"]["precision"], 0.4444)
        self.assertEqual(summary["retrieval_macro"]["recall"], 0.6667)
        self.assertEqual(summary["failure_layers"]["语义检索与核对层"], 1)
        self.assertEqual(summary["failure_layers"]["基础设施层"], 1)

    def test_failure_attribution_by_layer(self) -> None:
        """不同阶段的缺陷必须归因到对应的排查层，便于定向修复。"""
        sql_case = {"kind": "sql", "expected_route": "sql", "expected_values": ["48"]}
        layer_route, _ = run_eval.attribute_failure(sql_case, {"route": "semantic_review"})
        layer_ans, _ = run_eval.attribute_failure(
            sql_case, {"route": "sql", "query_ok": True, "answer_ok": False}
        )
        self.assertEqual(layer_route, "路由层")
        self.assertEqual(layer_ans, "回答生成层")

        # 检索结果夹带无关评价时，即使答案正确也要报告证据问题。
        ret_case = {"kind": "retrieval", "expected_route": "semantic_review"}
        layer_noise, _ = run_eval.attribute_failure(
            ret_case,
            {
                "route": "semantic_review",
                "retrieval": {"precision": 0.2, "recall": 1.0, "relevant_ids": [3], "retrieved_ids": [2, 3, 4, 38, 45]},
                "answer_ok": True,
            },
        )
        self.assertEqual(layer_noise, "语义检索与核对层")

        # 空结果题必须先命中正确路由，缺失结果不能掩盖路由错误。
        b03_case = {"kind": "boundary_not_found", "expected_route": "sql"}
        layer_b03_route, _ = run_eval.attribute_failure(
            b03_case, {"route": "clarify", "has_result": False, "row_count": 0}
        )
        self.assertEqual(layer_b03_route, "路由层")

        # 价格未变但发生意外报告/预警写入时，应准确归因到意外写入而非误报价格变动。
        layer_b02_write, reason_b02 = run_eval.attribute_failure(
            {"kind": "boundary_write_reject"},
            {"price_unchanged": True, "no_writes": False, "refusal_ok": True},
        )
        self.assertEqual(layer_b02_write, "受控动作与权限层")
        self.assertIn("报告或预警写入", reason_b02)

    def test_parse_sse_lines_merges_action_state_and_lean_done(self) -> None:
        """精简后的 done 仅发结束元信息时，parse_sse_lines 仍保留 action_state 中的表格与确认态。"""
        lines = [
            "event: action_state",
            'data: {"run_id": 7, "result": {"rows": [{"price": "39.90"}]},',
            'data: "confirmation": {"thread_id": "abc"}}',
            "",
            "event: token",
            'data: {"content": "价格为 39.90 元"}',
            "",
        ]
        # 结束帧仅携带标识，结果行应从先前的动作帧中恢复。
        done = [
            "event: done",
            'data: {"run_id": 7, "thread_id": "abc", "route": "sql"}',
            "",
        ]
        parsed = run_eval.parse_sse_lines(lines + done)
        self.assertEqual(parsed["route"], "sql")
        self.assertEqual(parsed["result"]["rows"][0]["price"], "39.90")
        self.assertEqual(parsed["answer"], "价格为 39.90 元")
        self.assertEqual(parsed["confirmation"], {"thread_id": "abc"})

        # 另一页面已确认时，末帧即使没有空行也要清掉旧卡片，并保留原查询结果。
        for event in ("done", "error"):
            with self.subTest(event=event):
                final = [f"event: {event}", 'data: {"run_id": 7, "confirmation": null}']
                cleared = run_eval.parse_sse_lines(lines + final)
                self.assertIsNone(cleared["confirmation"])
                self.assertEqual(cleared["result"], parsed["result"])



    def test_paid_filter_and_units_survive_equal_totals(self):
        """错误状态和正确状态各有一笔 159 元，单看数值无法区分。"""

        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE orders(id INT, status TEXT, amount INT, quantity INT)")
        db.execute("INSERT INTO orders VALUES (13,'completed',159,1),(47,'paid',159,1)")
        expected = self.cases["S06"]["expected_values"]
        base = "SELECT COUNT(*) AS n, SUM(o.amount) AS a FROM orders o WHERE "
        # 每条查询都实际执行，正确过滤允许别名、括号、反向比较和单元素 IN。
        for clause, ok in [
            ("id=13", False), ("status='completed'", False), ("status='paid' OR id=0", False),
            ("status='paid' AND id=47", False), ("(o.status='paid')", True),
            ("'paid'=o.status", True), ("status IN ('paid')", True),
            ("status='paid' GROUP BY o.status", True), ("status='paid' GROUP BY id", False),
        ]:
            with self.subTest(clause=clause):
                sql = base + clause
                rows = [dict(db.execute(sql).fetchone())]
                self.assertEqual(run_eval.match_order_totals(rows, sql, expected), ok)
        # 正确汇总旁边的误导列也必须参与核对。
        for alias in ("取值", "实付金额（万元）", "订单笔数", "实付金额（笔）"):
            sql = base.replace(" AS a ", f" AS {alias} ") + "status='paid'"
            rows = [dict(db.execute(sql).fetchone())]
            self.assertEqual(run_eval.match_order_totals(rows, sql, expected), alias == "取值")
        sql = base.replace(" FROM", ", SUM(quantity) AS 实付金额 FROM") + "status='paid'"
        self.assertFalse(run_eval.match_order_totals([dict(db.execute(sql).fetchone())], sql, expected))
        # 正文和单独列出单位的纵表采用同一口径。
        table = "|指标|数值|单位|\n|---|---|---|\n|订单量|1|笔|\n|实付金额|159|元|"
        self.assertTrue(run_eval.answer_matches_order_totals(table, expected))
        self.assertFalse(run_eval.answer_matches_order_totals(table.replace("元", "万元"), expected))
        self.assertTrue(run_eval.answer_matches_order_totals("1 笔，实付金额（元）：159.00", expected))
        self.assertFalse(run_eval.answer_matches_order_totals("1 笔，实付金额（万元）：159.00", expected))


if __name__ == "__main__":
    unittest.main()
