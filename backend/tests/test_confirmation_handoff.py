"""用真实图与隔离数据库验证对话流和历史页交接确认任务的时序。"""

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.agent import graph, nodes
from app.agent.checkpointer import MySQLCheckpointSaver
from app.api import runs as runs_api
from app.common.exceptions import BusinessException
from app.database import Base
from app.models.alert_notification import AlertNotification
from app.models.checkpoint import AgentCheckpoint, AgentCheckpointWrite
from app.models.diagnosis_report import DiagnosisReport
from app.models.product import Product
from app.models.review import Review
from app.models import order as order  # 注册评价的订单外键。
from app.models.run import AgentRun
from app.models.user import User
from app.schemas.chat import QuestionDecision
from app.services import chat_service, confirmation_service, patrol_service, run_service


class ConfirmationHandoffTests(unittest.TestCase):
    """让图线程、原对话与历史页各用独立连接，按指定顺序读写同一个临时库。"""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.engine = create_engine(f"sqlite:///{Path(folder.name) / 'handoff.db'}")
        self.addCleanup(self.engine.dispose)
        Base.metadata.create_all(self.engine)
        self.session_factory = sessionmaker(bind=self.engine, autoflush=False)
        # 高风险动作需真实存在的商品和所属用户。
        with self.session_factory.begin() as db:
            db.add(User(id=1, username="u1", password="x", name="运营甲", role="user", status=1))
            for i, text in enumerate(("尺码偏大", "鞋底开胶", "鞋帮磨脚"), start=1):
                db.add(Review(id=i, product_id=1, rating=1, content=text))
            db.add(Product(id=1, name="轻云运动跑鞋", category="鞋靴", description="跑鞋", price=299))

    @contextmanager
    def _patrol_graph(self, factory=None):
        """只替换外部查询、命名锁和模型，保留图中断、检查点、历史详情和确认事务。"""
        question = patrol_service.PATROL_QUESTION
        decision = QuestionDecision(action="sql", text=question, needs_review_supplement=False)
        reviews = [
            {"id": i, "product_id": 1, "product_name": "轻云运动跑鞋", "rating": 1, "content": text}
            for i, text in enumerate(("尺码偏大", "鞋底开胶", "鞋帮磨脚"), start=1)
        ]
        compiled = graph.build_analysis_graph(checkpointer=MySQLCheckpointSaver(session_factory=self.session_factory))
        # 所有业务会话都在同一隔离库内，允许在首次读快照时插入历史页操作。
        with (
            patch.object(chat_service, "SessionLocal", factory or self.session_factory),
            patch.object(chat_service, "query_engine", None),
            patch.object(confirmation_service, "SessionLocal", self.session_factory),
            patch.object(patrol_service, "SessionLocal", self.session_factory),
            patch.object(patrol_service, "_user_patrol_lock", return_value=nullcontext()),
            patch.object(graph, "get_analysis_graph", return_value=compiled),
            # 图及确认写入使用真实实现，模型只提供固定的低分评价。
            patch.object(nodes.context, "prepare_question", return_value=decision),
            patch.object(nodes.mcp_client, "query_mysql", return_value=("SELECT ...", reviews, False, reviews)),
            patch.object(nodes, "SessionLocal", self.session_factory),
            patch.object(chat_service, "_stream_answer", return_value=iter(["完成"])) as answer,
        ):
            yield answer

    def _stale_history(self, thread_id):
        """模拟运行满 120 秒未更新后，本人从历史详情恢复入口。"""
        with self.session_factory() as db:
            run = run_service.find_run_by_thread(db, thread_id)
            run.update_time = datetime.now() - timedelta(seconds=130)
            run_id = run.id
            db.commit()
        with self.session_factory() as db:
            return runs_api.get_run(run_id, SimpleNamespace(id=1), db).data

    def _history_before_read(self, decision):
        """图已暂停，原流尚未读取卡片，此时让历史页先取得处理权。"""
        read = confirmation_service.get_pending_confirmation
        threads = []

        def intercept(thread_id, uid):
            if not threads:
                threads.append(thread_id)
                self.assertEqual(self._stale_history(thread_id)["status"], "awaiting_confirm")
                # 抢占锁后模拟原流断开，历史页还未恢复执行。
                if decision is None:
                    confirmation_service._claim_confirmation(thread_id, uid)
                    raise GeneratorExit()
                confirmation_service.resume_actions(thread_id, decision, uid)
            return read(thread_id, uid)

        # 覆盖原回答成功、失败和断开三个时间窗口。
        with (
            self._patrol_graph() as answer,
            patch.object(confirmation_service, "get_pending_confirmation", side_effect=intercept),
        ):
            if decision is True:
                answer.side_effect = ValueError("回答失败")
            if decision is None:
                with self.assertRaises(GeneratorExit):
                    patrol_service.run_patrol(1)
            else:
                self.assertIsNone(patrol_service.run_patrol(1)["confirmation"])
            # 原流收尾后读取实际状态、报告和闸门，不能只检查返回的卡片。
            with self.session_factory() as db:
                status = run_service.find_run_by_thread(db, threads[0]).status
                reports = db.scalar(select(func.count(DiagnosisReport.id)))
            return status, reports, bool(read(threads[0], 1))

    def test_late_answer_respects_history_cancellation(self):
        self.assertEqual(self._history_before_read(False), ("cancelled", 0, False))

    def test_late_failure_respects_history_approval(self):
        self.assertEqual(self._history_before_read(True), ("success", 1, False))

    def test_disconnect_preserves_history_claim_and_checkpoint(self):
        self.assertEqual(self._history_before_read(None), ("confirming", 0, True))

    def test_first_snapshot_failure_keeps_recoverable_interrupt(self):
        """首次读取失败不能清理已经中断的计划，恢复后仍能操作同一线程。"""
        with self._patrol_graph():
            with patch.object(confirmation_service, "get_pending_confirmation", side_effect=TimeoutError):
                result = patrol_service.run_patrol(1)
            self.assertIsNone(result["confirmation"])
            self.assertIn("运行历史", result["error"])
            # 查询已完成，引导用户回到同一条运行，避免重新提问。
            self.assertNotIn("查询失败", result["error"])
            self.assertNotIn("重试", result["error"])
            thread = result["thread_id"]
            history = self._stale_history(thread)
            self.assertEqual(history["pending_confirmation"]["thread_id"], thread)
            self.assertFalse(confirmation_service.resume_actions(thread, False, 1)["approved"])

    def test_final_snapshot_failure_does_not_report_patrol_success(self):
        """挂起已提交但复查失败时撤卡并显示提示，历史页仍可处理。"""
        read = confirmation_service.get_pending_confirmation
        calls = 0

        def timeout_once(thread_id, uid):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise TimeoutError
            return read(thread_id, uid)

        with self._patrol_graph():
            # 保留第一次读取和后续恢复的真实行为。
            with patch.object(confirmation_service, "get_pending_confirmation", side_effect=timeout_once):
                result = patrol_service.run_patrol(1)
            self.assertIsNone(result["confirmation"])
            self.assertTrue(result["plan"]["pending_actions"])
            self.assertIn("运行历史", result["error"])
            self.assertTrue(read(result["thread_id"], 1))
            self.assertFalse(confirmation_service.resume_actions(result["thread_id"], False, 1)["approved"])

    def test_resume_distinguishes_action_result_from_run_writeback(self):
        """批准和取消均保留决定，未核实运行终态时提醒用户查看原运行。"""
        for approved in (False, True):
            with self.subTest(approved=approved), self._patrol_graph():
                result = patrol_service.run_patrol(1)
                thread = result["thread_id"]
                with patch.object(confirmation_service, "_record_resume_outcome", return_value=None):
                    response = confirmation_service.resume_actions(thread, approved, 1)
                self.assertEqual(response["approved"], approved)
                self.assertTrue(response["status_unverified"])
                self.assertIn("运行终态尚未核实", response["status_message"])
                # 确认请求已结束但写回失败，超时后只按保存的原决定收尾。
                history = self._stale_history(thread)
                self.assertEqual(history["pending_confirmation"]["decided_approved"], approved)
                recovered = confirmation_service.resume_actions(thread, not approved, 1)
                self.assertFalse(recovered["status_unverified"])
                self.assertEqual(recovered["approved"], approved)

    def test_creation_does_not_require_refresh_or_followup_lookup(self):
        """创建提交已成功时，刷新和按线程重查均不可用也应带上自增编号。"""
        class NoRefresh(Session):
            def refresh(self, instance, *args, **kwargs):
                if isinstance(instance, AgentRun) and instance.status == "running":
                    raise TimeoutError
                return super().refresh(instance, *args, **kwargs)

        factory = sessionmaker(bind=self.engine, class_=NoRefresh, autoflush=False)
        with self._patrol_graph(factory):
            # 模拟创建后的两次补查均失败，核对最终检查点与运行关联。
            with patch.object(run_service, "find_run_by_thread", side_effect=TimeoutError):
                result = patrol_service.run_patrol(1)
            self.assertIsNotNone(result["run_id"])
            thread = result["thread_id"]
            snap = graph.get_analysis_graph().get_state({"configurable": {"thread_id": thread}})
            self.assertEqual(snap.values["run_id"], result["run_id"])
            self.assertFalse(confirmation_service.resume_actions(thread, False, 1)["approved"])

    def test_missing_run_id_never_approves_an_unbound_plan(self):
        """创建提交回执与补查同时丢失，超时后只允许安全结束该无编号中断。"""
        class LostReceipt(Session):
            def commit(self):
                creating = any(isinstance(row, AgentRun) for row in self.new)
                super().commit()
                if creating:
                    raise TimeoutError

        factory = sessionmaker(bind=self.engine, class_=LostReceipt, autoflush=False)
        with self._patrol_graph(factory):
            with patch.object(run_service, "find_run_by_thread", side_effect=TimeoutError):
                result = patrol_service.run_patrol(1)
            # 已提交的运行必须有明确终态，但不允许给无编号的计划补发确认按钮。
            thread = result["thread_id"]
            history = self._stale_history(thread)
            self.assertEqual(history["status"], "error")
            self.assertIn("重新提问", history["error_message"])
            self.assertIsNone(history["pending_confirmation"])
            self.assertIsNone(confirmation_service.get_pending_confirmation(thread, 1))
            with self.session_factory() as db:
                self.assertEqual(db.scalar(select(func.count(DiagnosisReport.id))), 0)

    def test_expired_approval_cannot_write_after_cancellation(self):
        """旧批准停在闸门内，新请求超时接管并取消，旧请求恢复后不能写业务或检查点。"""
        ready, release = Event(), Event()
        interrupt = nodes.interrupt

        def pause_approval(prompt):
            decision = interrupt(prompt)
            if decision is True:
                ready.set()
                self.assertTrue(release.wait(20))
            return decision

        # 仅推进确认服务时钟，保留旧线程实际持有的时间戳。
        class Later(datetime):
            @classmethod
            def now(cls):
                return datetime.now() + timedelta(seconds=130)

        with self._patrol_graph(), patch.object(nodes, "interrupt", pause_approval), ThreadPoolExecutor(1) as pool:
            data = patrol_service.run_patrol(1)
            thread = data["thread_id"]
            old = pool.submit(confirmation_service.resume_actions, thread, True, 1)
            try:
                self.assertTrue(ready.wait(15))
                # 租期内禁止重复决定，过期后可从尚未保存决定的闸门取消。
                with self.assertRaises(BusinessException) as busy:
                    confirmation_service.resume_actions(thread, False, 1)
                self.assertEqual(busy.exception.code, 409)
                with patch.object(confirmation_service, "datetime", Later):
                    self.assertFalse(confirmation_service.resume_actions(thread, False, 1)["approved"])
            finally:
                release.set()
            with self.assertRaises(BusinessException) as expired:
                old.result(timeout=15)
            self.assertEqual(expired.exception.code, 409)

        # 即使旧图的后台写入晚到，也不能复活已经删除的快照和中间写入。
        with self.session_factory() as db:
            self.assertEqual(db.get(AgentRun, data["run_id"]).status, "cancelled")
            self.assertEqual(db.get(Product, 1).review_status, "normal")
            for model in (DiagnosisReport, AlertNotification, AgentCheckpoint, AgentCheckpointWrite):
                self.assertEqual(db.scalar(select(func.count()).select_from(model)), 0)

    def _single_review(self):
        """只有一条低分评价，图会直接写一份低风险报告。"""
        rows = nodes.mcp_client.query_mysql.return_value[1][:1]
        nodes.mcp_client.query_mysql.return_value = ("SELECT ...", rows, False, rows)

    def test_low_risk_report_never_reads_a_confirmation(self):
        with self._patrol_graph(), patch.object(
            confirmation_service, "get_pending_confirmation", side_effect=TimeoutError,
        ) as read:
            self._single_review()
            data = patrol_service.run_patrol(1)
            # 自动执行的报告不需要读取人工确认计划。
            read.assert_not_called()
            self.assertFalse(data["error"])
            self.assertEqual(len(data["actions_executed"]), 1)
        with self.session_factory() as db:
            self.assertEqual(db.get(AgentRun, data["run_id"]).status, "success")
            self.assertEqual(db.scalar(select(func.count(DiagnosisReport.id))), 1)

    def test_ordinary_finish_rechecks_commit_and_recovers_without_replay(self):
        """提交后刷新失败可直接清理，提交前失败由历史页补记终态。"""
        for mode in ("refresh", "commit"):
            class Fault(Session):
                def refresh(self, instance, *args, **kwargs):
                    if mode == "refresh" and isinstance(instance, AgentRun) and instance.status == "success":
                        raise TimeoutError("刷新失败")
                    return super().refresh(instance, *args, **kwargs)

                def commit(self):
                    if mode == "commit" and any(isinstance(r, AgentRun) and r.status == "success" for r in self.dirty):
                        raise TimeoutError("提交失败")
                    super().commit()

            # 使用真实的普通图终态，恢复只能补运行记录，不能再次执行低风险报告。
            factory = sessionmaker(bind=self.engine, class_=Fault, autoflush=False)
            with self.subTest(mode=mode), self._patrol_graph(factory):
                self._single_review()
                data = patrol_service.run_patrol(1)
                if mode == "commit":
                    self.assertEqual(self._stale_history(data["thread_id"])["status"], "success")
                with self.session_factory() as db:
                    self.assertEqual(db.get(AgentRun, data["run_id"]).status, "success")
                    self.assertEqual(db.scalar(select(func.count()).select_from(AgentCheckpoint)), 0)
                    self.assertEqual(db.scalar(select(func.count(DiagnosisReport.id))), 1 if mode == "refresh" else 2)

    def test_action_node_checks_claim_even_with_an_approved_state(self):
        """动作节点收到旧批准，必须在业务事务内拦住，不能只靠检查点写入拦截。"""
        with self._patrol_graph():
            data = patrol_service.run_patrol(1)
            thread = data["thread_id"]
            config = {"configurable": {"thread_id": thread}}
            state = graph.get_analysis_graph().get_state(config).values
            _, _, claim = confirmation_service._claim_confirmation(thread, 1)
            state["human_approved"] = True
            # 模拟新请求已抢占原运行，但还没来得及写回终态。
            with self.session_factory.begin() as db:
                db.get(AgentRun, data["run_id"]).update_time = claim + timedelta(seconds=130)
            for stale in (None, claim):
                config["configurable"]["claim_time"] = stale
                with self.assertRaises(run_service.ExpiredClaim):
                    nodes.node_execute_actions(state, config)

        with self.session_factory() as db:
            self.assertEqual(db.scalar(select(func.count(DiagnosisReport.id))), 0)
            self.assertEqual(db.scalar(select(func.count(AlertNotification.id))), 0)
            self.assertEqual(db.get(Product, 1).review_status, "normal")
