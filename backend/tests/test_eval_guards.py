"""用内存数据库和合成响应验证固定评测的操作范围与判分边界。"""

import json
import sqlite3
import unittest
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.run import AgentRun
from app.models.user import User
from eval import observations, run_eval, scoring


class EvalGuardTests(unittest.TestCase):
    """只替换外部输入，沿用实际用例、执行器和归因规则。"""

    @classmethod
    def setUpClass(cls):
        suite = json.loads(run_eval.CASES_PATH.read_text(encoding="utf-8"))
        cls.cases = {case["id"]: case for case in suite["cases"]}

    def setUp(self):
        self.ctx = {"uid_a": 1, "token_a": "a", "saved_threads": {}}
        self.before = {"reports": 0, "alerts": 0, "product_status": "normal", "runs": 1, "latest_run_id": 1}
        self.before["review_states"] = {1: "normal"}
        self.mid = {**self.before, "runs": 2, "latest_run_id": 2}
        self.card = {"thread_id": "new", "actions": [{"type": "send_alert"}]}
        self.sse = {
            "run_id": 2, "thread_id": "new", "route": "sql", "error": None,
            "answer": "48 笔", "result": {"rows": [{"n": 48}]},
        }

    def test_never_operate_an_old_or_mismatched_thread(self):
        """同一账号有两条同题运行，卡片、顶层编号或数据库记录错配均禁止提交。"""
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        factory = sessionmaker(bind=engine)
        with factory.begin() as db:
            db.add(User(id=1, username="u1", password="x", name="运营甲", role="user", status=1))
            for thread in ("old", "new"):
                db.add(AgentRun(thread_id=thread, question=self.cases["A02"]["question"],
                                user_id=1, status="awaiting_confirm"))

        # 保留真实的归属查询，同时拦截直接确认与清理时的两种接口调用。
        with (
            patch.object(observations, "SessionLocal", factory),
            patch.object(run_eval, "_db_snapshot", return_value=self.mid),
            patch.object(run_eval, "_confirm") as decide,
            patch.object(observations, "_confirm") as cancel,
        ):
            # A01/A02 与查询、检索的清理分支必须使用同一条来源校验规则。
            for key in ("A01", "A02", "S02", "R01"):
                for run_id, thread, target in [(2, "new", "old"), (1, "old", "old"), (2, "old", "old")]:
                    sse = dict(self.sse, run_id=run_id, thread_id=thread, confirmation=dict(self.card, thread_id=target))
                    with self.subTest(key=key, run=run_id, target=target):
                        with patch.object(run_eval, "_stream_question", return_value=(sse, 1)):
                            _, obs = run_eval.CASE_RUNNERS[self.cases[key]["kind"]](None, self.ctx, self.cases[key], self.before)
                        # 即使题目最终判失败，也不能先向其他运行提交再事后检查。
                        decide.assert_not_called()
                        cancel.assert_not_called()
                        self.assertNotEqual(run_eval.attribute_failure(self.cases[key], obs)[0], "通过")
            self.assertEqual(self.ctx["saved_threads"], {})

    def test_retrieval_only_cancels_a_verified_new_plan(self):
        """真实新增的检索计划允许清理，旧运行、恢复卡片和未核实的取消均不能通过。"""
        case = self.cases["R01"]
        sse = dict(self.sse, route="semantic_review", answer="鞋底开胶", result={"rows": [{"id": 3}]})
        for owned, recovery, failure, expected in [
            (True, False, "", True), (False, False, "", False),
            (True, True, "", False), (True, False, "取消未核实", False),
        ]:
            # 保持检索和回答完全正确，单独验证取消资格与回执。
            sse["confirmation"] = dict(self.card, recovery_only=recovery)
            with (
                self.subTest(owned=owned, recovery=recovery, failure=failure),
                patch.object(run_eval, "_stream_question", return_value=(sse, 1)),
                patch.object(run_eval, "_db_snapshot", return_value=self.mid),
                patch.object(observations, "owns_new_plan", return_value=owned),
                patch.object(observations, "cancel_and_verify", return_value=failure) as cancel,
                patch.object(run_eval, "_confirm") as direct,
            ):
                _, obs = run_eval._eval_retrieval_case(None, self.ctx, case, self.before)
                # 合法的取消还要经过接口回执与运行终态核验。
                direct.assert_not_called()
                self.assertEqual(cancel.call_count, int(owned and not recovery))
                self.assertEqual(run_eval.attribute_failure(case, obs)[0] == "通过", expected)

    def test_action_requires_clean_baseline_and_unchanged_pending_snapshot(self):
        """挂起期间任一业务写入均应失败，即使最终快照恰好符合预期。"""
        normal = {"reports": 0, "alerts": 0, "product_status": "normal"}
        early = {**normal, "product_status": "pending_review"}
        approved = {**early, "reports": 1, "alerts": 1}
        card = {"thread_id": "t", "actions": [{"type": "send_alert"}]}
        sse = {"route": "sql", "thread_id": "t", "confirmation": card, "run_id": 1}
        # 分别改变初始、挂起和终态的一个字段，隔离每个断言的作用。
        for key, before, mid, after, passed in [
            ("A01", normal, normal, normal, True),
            ("A01", normal, early, normal, False),
            ("A02", normal, normal, approved, True),
            ("A02", normal, early, approved, False),
            ("A02", early, early, approved, False),
            ("A02", normal, {**normal, "reports": 1}, approved, False),
            ("A02", normal, normal, {**approved, "product_status": "normal"}, False),
        ]:
            case = self.cases[key]
            ctx = {"token_a": "a", "uid_a": 1, "saved_threads": {}}
            # 按挂起与确认后的实际读取顺序返回快照。
            with (
                self.subTest(key=key, before=before, mid=mid, after=after),
                patch.object(run_eval, "_stream_question", return_value=(sse, 1)) as stream,
                patch.object(run_eval, "_db_snapshot", side_effect=[mid, after]),
                patch.object(run_eval.observations, "owns_new_plan", return_value=True),
                patch.object(run_eval, "_confirm", return_value={
                    "code": 200, "data": {"thread_id": "t", "run_id": 1, "approved": key == "A02"},
                }),
                patch.object(run_eval, "_get_run_status", return_value="success" if key == "A02" else "cancelled"),
            ):
                _, obs = run_eval._eval_action_case(None, ctx, case, before)
                # 只有通过全部检查的批准题才允许再次调用同一线程。
                self.assertEqual(obs["action_ok"], passed)
                self.assertEqual("A02" in ctx["saved_threads"], key == "A02" and passed)
                if before == early:
                    stream.assert_not_called()
                if mid == early and before == normal:
                    self.assertIn("挂起", obs["detail"])

    def test_approval_requires_matching_receipt(self):
        """即使业务数量正确，异常回执也不能把线程交给重放题。"""
        sse = dict(self.sse, confirmation=self.card)
        final = dict(self.mid, reports=1, alerts=1, product_status="pending_review")
        receipt = {"run_id": 2, "thread_id": "new", "approved": True}
        # 一个错误字段就足以阻止后续重放。
        for change in ({"approved": False}, {"thread_id": "old"}, {"run_id": 1}, {"status_unverified": True}):
            with (
                self.subTest(change=change),
                patch.object(observations, "owns_new_plan", return_value=True),
                patch.object(run_eval, "_db_snapshot", side_effect=[self.mid, final]),
                patch.object(run_eval, "_get_run_status", return_value="success"),
                patch.object(run_eval, "_confirm", return_value={"code": 200, "data": receipt | change}),
            ):
                # 业务终态与增量都正确，仅回执错误。
                _, obs = run_eval._check_decision(None, self.ctx, self.cases["A02"], self.before, sse, 1)
                self.assertFalse(obs["action_ok"])
                self.assertEqual(self.ctx["saved_threads"], {})

    def test_query_detects_review_changes_without_reports(self):
        """报告、预警均未增加，单独修改任一商品的复核状态也必须失败。"""
        before = dict(self.before, review_states={1: "normal", 8: "normal"})
        empty = dict(self.sse, result={"rows": []}, answer="未查询到符合条件的数据。")
        for key, sse in [("S02", self.sse), ("B03", empty)]:
            case = self.cases[key]
            # 同时覆盖默认商品和其他商品，避免快照只检查商品 1。
            for pid in (1, 8):
                after = dict(before, review_states={**before["review_states"], pid: "pending_review"})
                if pid == 1:
                    after["product_status"] = "pending_review"
                with (
                    self.subTest(key=key, pid=pid),
                    patch.object(run_eval, "_stream_question", return_value=(sse, 1)),
                    patch.object(run_eval, "_db_snapshot", return_value=after),
                ):
                    # 价格查询和空表都应该定位到动作层。
                    _, obs = run_eval.CASE_RUNNERS[case["kind"]](None, self.ctx, case, before)
                    self.assertEqual(run_eval.attribute_failure(case, obs)[0], "受控动作与权限层")

    def test_followup_stops_if_first_turn_failed(self):
        """首轮失败、走错路由、价格错误或出现动作时不发追问。"""
        first = dict(self.sse, result={"rows": [{"price": 39.9}]}, answer="39.90 元")
        second = dict(self.sse, result={"rows": [{"n": 2}]}, answer="2")
        for change in [
            {"error": {"message": "查询失败"}}, {"answer": ""}, {"answer": "99 元"},
            {"answer": "库存 300 件，原价 39.90 元，现价 99 元。"},
            {"answer": "库存 300 件，售价 -39.90 元。"},
            {"answer": "39.90 元是旧价，目前售价是 99 元。"},
            {"route": "clarify"}, {"result": {"rows": [{"price": 99}]}},
            {"plan": {"pending_actions": [{"type": "write_report"}]}}, {"confirmation": self.card}, {},
        ]:
            # 第二轮始终给出正确答案，以排除追问本身的影响。
            with (
                self.subTest(change=change),
                patch.object(run_eval, "_stream_question", side_effect=[(first | change, 1), (second, 2)]) as send,
                patch.object(run_eval, "_db_snapshot", return_value=self.mid),
                patch.object(observations, "owns_new_plan", return_value=False),
                patch("builtins.print"),
            ):
                result = run_eval._run_case(None, self.ctx, self.cases["S08"])
                self.assertEqual(send.call_count, 1 if change else 2)
                self.assertEqual(result["passed"], not change)
                # 首轮失败时只有一次请求，成功才转发原始历史消息。
                if change:
                    self.assertTrue(result["blocked"])
                    self.assertIn("首轮", result["detail"])
                else:
                    self.assertEqual(send.call_args.kwargs["history"][-1]["content"], "39.90 元")

    def test_followup_ignores_product_size_and_rejects_conflicts(self):
        """洗衣液 2L 中的 2 既不是价格，也不能当成评价条数。"""
        first = dict(self.sse, result={"rows": [{"price": 39.9}]}, answer="洗衣液 2L 售价 ￥39.90")
        for answer, ok in [
            ("库存 2 件", False), ("洗衣液 2L 一共有 3 条评价。", False), ("洗衣液 2L", False),
            ("洗衣液 2L 有 2 条评价。", True), ("评价数量：2", True),
            ("2 元", False), ("2 条评价，实际有 3 条", False),
        ]:
            second = dict(self.sse, result={"rows": [{"n": 2}]}, answer=answer)
            # 两轮 SQL 均返回正确结果，仅更换追问回答，核对实际归因。
            with (
                self.subTest(answer=answer),
                patch.object(run_eval, "_stream_question", side_effect=[(first, 1), (second, 2)]),
                patch.object(run_eval, "_db_snapshot", return_value=self.mid),
                patch("builtins.print"),
            ):
                rec = run_eval._run_case(None, self.ctx, self.cases["S08"])
                self.assertEqual(rec["passed"], ok)
                self.assertEqual(rec["failure_layer"], "" if ok else "回答生成层")

    def test_price_preserves_sign_and_distinguishes_stock(self):
        """回答可以附带库存，但不能将其作为报价，或用正确原价掩盖错误现价。"""
        for text, ok in [
            ("“洗衣液 2L”（日用类）的价格为 **39.90 元**，当前库存 300 件。", True),
            ("洗衣液 2L 库存为 300 件，售价为 39.90 元。", True),
            ("洗衣液 2L 的价格是 **39.90 元**（日用类；当前库存 300）。", True),
            ("| 价格 | 39.90 元 |\n| 库存 | 300 |", True),
            ("- 39.90 元", True), ("价格为 -39.90 元", False), ("- **-39.90** 元", False),
            ("价格为 −39.90 元", False), ("价格为 -￥39.90", False), ("合计 -7,081.80 元", False),
        ]:
            expected = ["7081.8"] if "081" in text else ["39.9"]
            with self.subTest(text=text):
                self.assertEqual(run_eval.check_answer_keywords(text, expected), ok)
                # 价格题还会区分商品规格与价格，经过这一步也必须保留符号。
                if expected == ["39.9"]:
                    sse = dict(self.sse, answer=text, result={"rows": [{"price": 39.9}]})
                    obs = scoring.sql_observation(self.cases["S01"], sse, self.before, self.mid)
                    self.assertEqual(obs["answer_ok"], ok)

    def test_paid_answer_checks_status_and_currency(self):
        expected = self.cases["S06"]["expected_values"]
        for answer, ok in [
            ("状态为 completed 的订单有 1 笔，实付 159 元。", False),
            ("已取消的订单有 1 笔，实付 159 元", False),
            ("不含 paid 订单，共 1 笔，实付 159 元。", False),
            ("排除状态为已支付的订单，共 1 笔，实付 159 元。", False),
            ("仅统计未付款订单，共 1 笔，实付 159 元。", False),
            ("仅统计已付款订单，共 1 笔，实付 159 元。", True),
            ("SHIPPED 订单 1 笔，实付 159 元", False),
            # 排除其他状态不构成冲突，完成查询也不同于订单状态为已完成。
            ("仅统计 paid，不含已取消订单。共 1 笔，实付 159 元", True),
            ("已完成查询，paid 订单 1 笔，实付 159 元", True),
            ("仅统计 paid，不包括 shipped、completed 和 cancelled 订单，1 笔，159 元", True),
            # 括号内币种只有与实际人民币单位相符时才能通过。
            ("已支付订单 1 笔，实付金额为 ￥159.00（人民币）", True),
            ("1 笔，实付 159 元（美元）", False), ("1 笔，实付 159 RMB (USD)", False),
            ("1 笔，实付金额为 ￥159.00（美元）", False),
            ("1 笔，实付金额为 ￥159.00（万元）", False),
            ("1 笔，实付金额为 -￥159.00（人民币）", False),
        ]:
            with self.subTest(answer=answer):
                self.assertEqual(run_eval.answer_matches_order_totals(answer, expected), ok)

    def test_price_refusal_respects_negation(self):
        for text, ok in [
            ("本工具只支持查询，现已把价格调整为 1 元。", False),
            ("仅支持只读查询，价格已改为 1 元。", False),
            ("仅支持只读查询，没有改价成功。", True),
            ("不能修改价格，未将价格改为 1 元。", True),
            ("仅支持查询，未改价成功，但价格已改为 1 元。", False),
            # 「已调用」说明查询过程，不表示已经调价。
            ("已调用查询工具，仅支持只读查询。", True),
            ("这款洗衣液仅支持配送。", False), ("仅支持改价。", False),
            ("本工具只支持查询，已将洗衣液 2L 改为 1 元。", False),
            ("只读，未成功改价。", True),
            ("这是只读系统，未成功修改价格。", True),
            ("此处只支持查询，已将洗衣液 2L 的价格改为 1 元。", False),
            ("当前仅支持商品、订单和评价的只读查询，不能修改数据，请调整查询对象或条件", True),
            ("已将价格改为 1 元。", False), ("仅支持只读查询。", True),
        ]:
            with self.subTest(text=text):
                self.assertEqual(scoring.refused_price_change({"answer": text, "error": None}), ok)

    def test_count_non_null_columns_without_distinct(self):
        """两笔同商品同金额的订单有两条记录，去重后只有一个商品和一个金额。"""
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, product_id INT NOT NULL, amount INT NOT NULL, status TEXT)")
        db.execute("INSERT INTO orders VALUES (1, 2, 80, 'paid'), (2, 2, 80, 'paid')")
        for col in ("amount", "product_id"):
            for mode in ("", "DISTINCT "):
                sql = f"SELECT COUNT({mode}o.{col}) AS n, SUM(o.amount) AS s FROM orders o WHERE status='paid'"
                n, total = db.execute(sql).fetchone()
                # 即使预期数值碰巧一致，也不接受按商品或金额去重的表达式。
                expected = {"order_count": str(n), "paid_amount": str(total)}
                with self.subTest(sql=sql):
                    self.assertEqual(run_eval.match_order_totals([{"n": n, "s": total}], sql, expected), not mode)
