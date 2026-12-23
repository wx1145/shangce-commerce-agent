"""订单口径、评价来源和审批失效的离线边界测试。"""

import json
import unittest
from unittest.mock import patch

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.agent import nodes
from app.schemas.chat import SalesQuery
from app.common.exceptions import BusinessException
from app.models import order as order  # 注册评价的订单外键。
from app.models.review import Review
from app.services import action_service, chat_service, nl2sql_service
from eval import scoring


class DeliveryGuards(unittest.TestCase):
    scope = dict(metric="sales_amount", product_id=None, product_name=None,
                 start_date=None, end_date=None, order_status=None)

    def test_amount_intent(self):
        """同一追问的不同范围由模型指定，查询端只接收结构化参数。"""
        question = "那合起来呢？"
        for scope in (self.scope, self.scope | dict(product_id=32, order_status="all")):
            route = json.dumps(dict(action="sql", text=question, sales=scope))
            with patch.object(nl2sql_service.llm_service, "complete_text", return_value=route) as model:
                state = nodes.node_prepare_question(dict(question=question, history=[]))
                model.assert_called_once()
            # 图状态和 MCP 参数都要保留原范围。
            with patch.object(nodes, "get_stream_writer"), patch.object(
                nodes.mcp_client, "query_mysql", return_value=("sql", [], False, [])
            ) as query:
                nodes.node_structured_query(state)
                self.assertEqual(query.call_args.kwargs["sales"], scope | dict(include_order_count=False))

    def test_amount_ranges(self):
        """用独立金额、数量和相邻日期验证范围，且只统计单笔实付。"""
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        with Session(engine) as db:
            db.execute(text("CREATE TABLE products (id INTEGER, name TEXT)"))
            db.execute(text("INSERT INTO products VALUES (32, :name)"), {"name": "Y's"})
            db.execute(text("CREATE TABLE orders (product_id INTEGER, amount NUMERIC, quantity INTEGER, "
                            "status TEXT, create_time TEXT)"))
            # 商品、日期、状态交叉，排除把整笔金额再次乘件数的错误。
            db.execute(text("INSERT INTO orders VALUES (32, 20, 4, 'paid', '2026-04-01'),"
                            "(32, 5, 1, 'cancelled', '2026-04-01'),(17, 11.07, 3, 'completed', '2026-05-01'),"
                            "(44, 0, 1, 'shipped', '2026-05-01')"))
            cases = [({}, "31.07"), (dict(product_id=32), "20.00"),
                     (dict(product_name="Y's", order_status="all"), "25.00"),
                     (dict(product_name="Y's OR 1=1"), None), (dict(order_status="cancelled"), "5.00"),
                     (dict(order_status="all"), "36.07"), (dict(order_status="shipped"), "0.00"),
                     (dict(start_date="2026-04-01", end_date="2026-05-01"), "20.00"),
                     (dict(start_date="2026-05-01"), "11.07"), (dict(product_id=999), None)]
            # 正文必须沿用表格值，保留空集与零的区别。
            for filters, amount in cases:
                plan = SalesQuery(**(self.scope | filters))
                sql, row = nl2sql_service.execute_sales(db, plan)
                self.assertEqual(str(row["total_amount"]), str(amount), filters)
                state = dict(sql=sql, action="sql", sales=plan.model_dump(mode="json"), result={"rows": [row]})
                answer = "".join(chat_service._stream_answer(state, [row]))
                self.assertIn(amount + " 元" if amount else "为空", answer)
            plan = SalesQuery(**(self.scope | dict(order_status="paid", include_order_count=True)))
            sql, row = nl2sql_service.execute_sales(db, plan)
            self.assertEqual(row["order_count"], 1)
            self.assertIn("共 1 笔", nl2sql_service.amount_answer(plan, [row]))

    def test_invalid_scope(self):
        """非法字段、日期和不完整计划均不能自动放宽到全店。"""
        for change in (dict(metric="refund"), dict(product_id=True), dict(product_id=-2),
                       dict(product_name=" "), dict(product_id=7, product_name="A"), dict(order_status="other"),
                       dict(start_date=0), dict(end_date="1700000000"), dict(end_date="2026-02-29"), dict(extra="unknown"),
                       dict(start_date="2026-06-01", end_date="2026-06-01")):
            with self.assertRaises(ValueError):
                SalesQuery(**(self.scope | change))
        with self.assertRaises(ValueError):
            SalesQuery(metric="sales_amount")
        # 模型把筛选放错层级时，不能忽略它继续查询。
        route = dict(action="sql", text="合计", sales=self.scope, product_id=32)
        with patch.object(nl2sql_service.llm_service, "complete_text", return_value=json.dumps(route)):
            with self.assertRaises(ValueError):
                nodes.node_prepare_question(dict(question="合计", history=[]))

    def test_sql_fallback(self):
        """漏识别的金额合计拒绝执行，普通聚合和分组查询仍可用。"""
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        with Session(engine) as db:
            db.execute(text("CREATE TABLE orders (product_id INTEGER, amount NUMERIC, quantity INTEGER)"))
            for expr in ("SUM(amount)", "ROUND(SUM(o.amount),2)", "SUM(amount * quantity)", "COUNT(*), SUM(amount)"):
                with self.assertRaisesRegex(ValueError, "合计范围"):
                    nl2sql_service.execute_select(db, f"SELECT {expr} FROM orders o")
            # 列别名与多余分组都不能凭空授权合计，明确分组才可按商品汇总。
            grouped = "SELECT product_id, SUM(amount) FROM orders GROUP BY product_id"
            for sql in (grouped, "SELECT SUM(s.val) FROM (SELECT amount AS val FROM orders) s",
                        "SELECT SUM(s.x) FROM (SELECT amount*quantity AS x FROM orders) s"):
                with self.assertRaisesRegex(ValueError, "合计范围"):
                    nl2sql_service.execute_select(db, sql)
            nl2sql_service.execute_select(db, "SELECT SUM(quantity) FROM orders")
            nl2sql_service.execute_select(db, grouped, grouped_sales=True)
            with self.assertRaisesRegex(ValueError, "分组"):
                nl2sql_service.execute_select(db, "SELECT SUM(amount) FROM orders", grouped_sales=True)
            with self.assertRaisesRegex(ValueError, "分组"):
                nl2sql_service.execute_select(db, grouped.replace("amount", "quantity"), grouped_sales=True)
            # 分组正文保留表格实际数值和截断提示。
            rows = [{"product_id": 14, "total": "13.00"}]
            state = dict(action="sql", grouped_sales=True, result={"rows": rows}, truncated=True)
            with patch.object(chat_service.llm_service, "stream_text", return_value=iter(["223 元"])) as stream:
                answer = "".join(chat_service._stream_answer(state, rows))
                stream.assert_not_called()
                self.assertIn("13.00", answer)
                self.assertIn("上限", answer)

    def test_amount_scoring(self):
        """查询和回答分别判分，不能拿正确数字掩盖另一个相互矛盾的合计。"""
        sql = "SELECT SUM(amount) FROM orders WHERE status != 'cancelled'"
        before = dict(reports=0, alerts=0, review_states={})
        case = dict(expected_values=["31.07"], answer_metric="order_amount")
        # 明确包含取消单、单独筛选某个状态和中文负号都与本题冲突。
        for answer, expected in [("取消单未计入，合计31.07元", True), ("未排除取消单，合计31.07元", False), ("合计31.07元，取消单已计入", False),
                                 ("只统计已取消订单，实付31.07元", False), ("实付合计为负31.07元", False),
                                 ("共2笔，实付31.070元", True), ("不包含已取消订单，合计31.07元", True), ("合计31.07元，实际32元", False),
                                 ("全店包含 已取消订单，实付31.07元", False), ("已取消订单实付31.07元", False),
                                 ("全店仅已完成订单实付31.07元", False), ("全店未计入已取消订单，合计31.07元", True),
                                 ("已完成查询，合计31.07元（人民币）", True),
                                 # 单独状态、外币与英文状态名分别核对。
                                 ("全店已发货订单合计31.07元", False), ("已完成订单实付31.07元", False),
                                 ("仅统计已付款订单，实付31.07元", False), ("合计31.07泰铢", False),
                                 ("排除状态为 cancelled 的订单，实付31.07元", True), ("合计31.07美金", False),
                                 ("含已取消订单，实付31.07元", False), ("实付31.07千元", False),
                                 ("31.07元（美元）", False), ("订单数为31.07", False), ("31.07万元", False), ("-31.07元", False)]:
            event = dict(route="sql", error=None, answer=answer, result={"sql": sql, "rows": [{"sum": "31.07"}]})
            obs = scoring.sql_observation(case, event, before, before)
            self.assertEqual((obs["query_ok"], obs["answer_ok"]), (True, expected))
        # 有效状态枚举可以通过，漏条件、额外筛选和错误表达式不得因金额碰巧相同通过。
        for cond, ok in [("", False), (" WHERE status NOT IN ('cancelled')", True),
                         (" WHERE status IN ('completed','paid','shipped')", True),
                         (" WHERE status <> 'cancelled' AND product_id=2", False)]:
            event["result"]["sql"] = "SELECT SUM(amount) FROM orders"+cond
            self.assertEqual(scoring.sql_observation(case, event, before, before)["query_ok"], ok)
        for label in ("order_count", "订单笔数", "实付金额（万元）"):
            event["result"] = dict(sql=sql.replace("SUM(amount)", f"SUM(amount) AS {label}"), rows=[{label: 31.07}])
            self.assertFalse(scoring.sql_observation(case, event, before, before)["query_ok"])
        event.update(answer="31.07 元", result={"rows": [{"other": 31.07, "sum": 99}]})
        self.assertFalse(scoring.sql_observation(case, event, before, before)["query_ok"])

    def test_projection_origin(self):
        """来源与列名分别核对，只有直接投影的评价主键可信。"""
        count = "SELECT COUNT(*) AS n FROM reviews WHERE rating<=2"
        for q in ("逐条列出商品的评价", "列出评价ID和评分", "请列出低分评价，带上评价编号"):
            state = dict(question=q, review_detail=True, sql=count, action="sql", result={"rows": [{"n": 3}]})
            self.assertIn("未判断风险", "".join(chat_service._stream_answer(state, [{"n": 3}])))
        self.assertFalse(nl2sql_service.missing_review_detail(count, False))
        grouped = "SELECT product_id, COUNT(*) FROM reviews WHERE rating<=2 GROUP BY product_id"
        self.assertFalse(nl2sql_service.missing_review_detail(grouped, False))
        self.assertTrue(nl2sql_service.missing_review_detail(grouped, True))
        self.assertTrue(nl2sql_service.missing_review_detail("SELECT content FROM reviews", False))
        # 列别名大小写不改变可信来源。
        join = " FROM reviews q JOIN products p ON q.product_id=p.id"
        for sql, name in [("SELECT q.id"+join, "id"), ("SELECT id FROM reviews", "id"),
                          ("SELECT q.ID AS REVIEW_ID, p.id"+join, "REVIEW_ID"),
                          ("SELECT q.id AS comment_key, p.id"+join, "comment_key")]:
            rows = [{name: i} for i in (17, 6, 17)]
            self.assertEqual(nl2sql_service.collect_review_ids(sql, rows), [17, 6])
        # 聚合、表达式、同名覆盖、商品和订单都不能充当明细。
        for sql in ["SELECT p.id"+join, "SELECT p.id AS review_id,q.id"+join,
                    "SELECT q.id,p.id"+join, "SELECT id FROM orders", "SELECT DISTINCT id FROM reviews",
                    "SELECT id+1 AS review_id FROM reviews", "SELECT MAX(id) AS id FROM reviews",
                    "SELECT id FROM reviews GROUP BY id", "SELECT id FROM (SELECT id FROM reviews) r"]:
            self.assertFalse(nl2sql_service.collect_review_ids(sql, [{"id": 2, "review_id": 3}]), sql)
        for value in (False, 0, None, "2"):
            rows = [{"id": 17}, {"id": value}]
            self.assertFalse(nl2sql_service.collect_review_ids("SELECT id FROM reviews", rows))

    def test_changed_evidence(self):
        """阈值没变也要核对所审批的原始评分、归属、正文与晒图路径。"""
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        Review.__table__.create(engine)
        row = dict(id=11, product_id=7, rating=1, content="偏小", img="sample.jpg")
        with Session(engine) as db:
            db.add(Review(**row))
            db.commit()
            action_service._verify_evidence(db, [row])
            # 旧计划失效，不能批准时擅自替换动作或扩大范围。
            for change in (dict(rating=2), dict(product_id=9), dict(content="更正"), dict(img=None), dict(id=18)):
                with self.assertRaises(BusinessException) as exc:
                    action_service._verify_evidence(db, [row | change])
                self.assertEqual(exc.exception.code, 409)
