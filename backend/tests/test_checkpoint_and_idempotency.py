"""MySQL 持久化检查点、跨重启恢复、多实例状态锁与动作幂等键离线隔离测试。"""

import tempfile
import unittest
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langgraph.types import Command
from sqlalchemy import create_engine, func, inspect, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from app.agent import graph, nodes
from app.agent.checkpointer import MySQLCheckpointSaver
from app.api import runs as runs_api
from app.common.exceptions import BusinessException
from app.database import Base, ensure_action_idempotency_schema
from app.models.alert_notification import AlertNotification
from app.models.checkpoint import AgentCheckpoint, AgentCheckpointWrite
from app.models.diagnosis_report import DiagnosisReport
from app.models.product import Product
from app.models.order import Order
from app.models.review import Review
from app.models.run import AgentFeedback, AgentRun, AgentRunStep, AgentRunUsage
from app.models.user import User
from app.schemas.chat import ChatMessage, QuestionDecision
from app.services import (
    action_service,
    chat_service,
    confirmation_service,
    patrol_service,
    run_service,
)


def _sample_high_risk_reviews() -> list[dict]:
    """构造单商品 3 条低分评价，稳定触发报告 + 严重预警 + 待复核高风险计划。"""
    return [
        {"id": 2, "product_id": 1, "product_name": "轻云运动跑鞋", "rating": 2, "content": "尺码偏大"},
        {"id": 3, "product_id": 1, "product_name": "轻云运动跑鞋", "rating": 1, "content": "鞋底开胶"},
        {"id": 45, "product_id": 1, "product_name": "轻云运动跑鞋", "rating": 2, "content": "鞋帮磨脚"},
    ]


class CheckpointAndIdempotencyTests(unittest.TestCase):
    """使用临时文件 SQLite 隔离验证检查点跨重启恢复、状态锁抢占、崩溃重放幂等与存量表升级。"""

    def setUp(self) -> None:
        # LangGraph 后台线程会并发调用 put / put_writes，使用独立临时库文件为每会话提供独立连接。
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_checkpoint.db"
        self.engine = create_engine(
            f"sqlite:///{self.db_path}",
            connect_args={"check_same_thread": False, "timeout": 15},
        )
        Base.metadata.create_all(
            bind=self.engine,
            tables=[
                User.__table__,
                Product.__table__,
                Order.__table__,
                Review.__table__,
                DiagnosisReport.__table__,
                AlertNotification.__table__,
                AgentRun.__table__,
                AgentRunStep.__table__,
                AgentRunUsage.__table__,
                AgentFeedback.__table__,
                AgentCheckpoint.__table__,
                AgentCheckpointWrite.__table__,
            ],
        )
        self.session_factory = sessionmaker(bind=self.engine, autoflush=False)
        with self.session_factory() as db:
            db.add_all(
                [
                    User(id=1, username="u1", password="x", name="运营甲", role="user", status=1),
                    User(id=2, username="u2", password="x", name="运营乙", role="user", status=1),
                    Product(
                        id=1,
                        name="轻云运动跑鞋",
                        category="鞋靴",
                        description="透气减震跑鞋",
                        price=Decimal("299.00"),
                        stock=50,
                        shelf_status="on_sale",
                        review_status="normal",
                    ),
                ]
            )
            # 查询替身和确认时读到的评价使用同一份基准数据。
            for row in _sample_high_risk_reviews():
                db.add(Review(**{k: v for k, v in row.items() if k != "product_name"}))
            db.commit()

    def tearDown(self) -> None:
        self.engine.dispose()
        self.temp_dir.cleanup()

    def _build_isolated_graph(self):
        """使用独立 SQLAlchemy 检查点实例重新编译图，模拟新进程或另一实例启动。"""
        saver = MySQLCheckpointSaver(session_factory=self.session_factory)
        return graph.build_analysis_graph(checkpointer=saver)

    def _pause_high_risk_run(
        self, *, thread_id: str, question: str = "列出轻云运动跑鞋低分评价", user_id: int = 1
    ) -> int:
        """运行真实分析图到 confirm_gate 挂起，并写入对应的 AgentRun 记录。"""
        with self.session_factory() as db:
            run = run_service.create_run(
                db, thread_id=thread_id, question=question, user_id=user_id
            )
            run_id = run.id

        reviews = _sample_high_risk_reviews()
        decision = QuestionDecision(
            action="sql",
            text=question,
            needs_review_supplement=False,
        )
        compiled = self._build_isolated_graph()
        config = {"configurable": {"thread_id": thread_id}}
        initial_state = {
            "question": question,
            "history": [ChatMessage(role="user", content="之前查过跑鞋")],
            "user_id": user_id,
            "thread_id": thread_id,
            "run_id": run_id,
        }
        with (
            patch.object(nodes.context, "prepare_question", return_value=decision),
            patch.object(
                nodes.mcp_client,
                "query_mysql",
                return_value=("SELECT * FROM reviews", reviews, False, reviews),
            ),
            patch.object(nodes, "SessionLocal", self.session_factory),
        ):
            list(compiled.stream(initial_state, config=config, stream_mode="updates"))

        with self.session_factory() as db:
            run_service.finish_run(
                db,
                run_id,
                status="awaiting_confirm",
                expected_status="running",
                route="sql",
                elapsed_ms=300,
                answer_preview="检测到轻云运动跑鞋 3 条低分评价",
            )
        return run_id

    def _mark_stale_confirming(self, run_id: int) -> None:
        with self.session_factory() as db:
            run = db.scalar(select(AgentRun).where(AgentRun.id == run_id))
            run.status = "confirming"
            run.update_time = (
                datetime.now().replace(microsecond=0)
                - timedelta(seconds=confirmation_service.CONFIRM_LOCK_TIMEOUT_SECONDS + 10)
            )
            db.commit()

    def test_checkpoint_survives_graph_rebuild_and_executes_once(self) -> None:
        """挂起后销毁原图实例重建新图，待确认卡片仍可恢复；确认执行后清理检查点且重放返 409。"""
        thread_id = "1" * 32
        run_id = self._pause_high_risk_run(thread_id=thread_id, user_id=1)

        # 验证 list(..., filter=..., limit=0) 严格返回空列表。
        saver_probe = MySQLCheckpointSaver(session_factory=self.session_factory)
        self.assertEqual(
            list(
                saver_probe.list(
                    {"configurable": {"thread_id": thread_id}},
                    filter={"source": "loop"},
                    limit=0,
                )
            ),
            [],
        )

        with self.session_factory() as db:
            self.assertGreater(db.scalar(select(func.count()).select_from(AgentCheckpoint)), 0)
            self.assertGreater(db.scalar(select(func.count()).select_from(AgentCheckpointWrite)), 0)
            self.assertEqual(db.scalar(select(func.count()).select_from(DiagnosisReport)), 0)
            self.assertEqual(db.scalar(select(func.count()).select_from(AlertNotification)), 0)
            self.assertEqual(db.get(Product, 1).review_status, "normal")

        restarted_graph = self._build_isolated_graph()
        with (
            patch.object(confirmation_service, "SessionLocal", self.session_factory),
            patch.object(confirmation_service.graph, "get_analysis_graph", return_value=restarted_graph),
            patch.object(nodes, "SessionLocal", self.session_factory),
        ):
            pending = confirmation_service.get_pending_confirmation(thread_id, user_id=1)
            self.assertIsNotNone(pending)
            self.assertEqual(len(pending["actions"]), 3)
            self.assertIsNone(confirmation_service.get_pending_confirmation(thread_id, user_id=2))
            with self.assertRaises(BusinessException) as ctx_403:
                confirmation_service.resume_actions(thread_id, approved=True, user_id=2)
            self.assertEqual(ctx_403.exception.code, 403)

            res = confirmation_service.resume_actions(thread_id, approved=True, user_id=1)
            self.assertEqual(res["run_id"], run_id)
            self.assertTrue(res["approved"])
            self.assertEqual(len(res["actions_executed"]), 3)

            with self.assertRaises(BusinessException) as ctx_409:
                confirmation_service.resume_actions(thread_id, approved=True, user_id=1)
            self.assertEqual(ctx_409.exception.code, 409)

        with self.session_factory() as db:
            report = db.scalar(select(DiagnosisReport))
            alert = db.scalar(select(AlertNotification))
            product = db.scalar(select(Product).where(Product.id == 1))
            run = db.scalar(select(AgentRun).where(AgentRun.id == run_id))
            self.assertIsNotNone(report)
            self.assertEqual(report.run_id, run_id)
            self.assertTrue(report.action_key.startswith(f"{thread_id}:"))
            self.assertIsNotNone(alert)
            self.assertEqual(alert.run_id, run_id)
            self.assertTrue(alert.action_key.startswith(f"{thread_id}:"))
            self.assertEqual(product.review_status, "pending_review")
            self.assertEqual(run.status, "success")
            self.assertEqual(db.scalar(select(func.count()).select_from(AgentCheckpoint)), 0)
            self.assertEqual(db.scalar(select(func.count()).select_from(AgentCheckpointWrite)), 0)

    def test_card_requires_persisted_awaiting_confirm(self):
        """在实际挂起事务中分别注入回滚、回执丢失和核查故障，检查卡片和恢复能力。"""
        class FaultSession(Session):
            def commit(self):
                creating = any(isinstance(row, AgentRun) for row in self.new)
                parking = any(
                    isinstance(row, AgentRun) and row.status == "awaiting_confirm"
                    and inspect(row).attrs.status.history.has_changes() for row in self.dirty
                )
                if parking:
                    # 开放审批与挂起步骤必须在同一个提交里，不能先发卡再补写步骤。
                    gate_steps = [s for s in self.new if isinstance(s, AgentRunStep) and s.step_name == "confirm_gate"]
                    atomic.append(len(gate_steps))
                if (creating and fault == "create") or (parking and fault in ("rollback", "rollback-unknown")):
                    self.flush()
                    raise RuntimeError("提交前失败")
                super().commit()
                if parking and fault in ("lost", "unknown"):
                    raise RuntimeError("已提交但回执丢失")

            def refresh(self, instance, *args, **kwargs):
                if isinstance(instance, AgentRun) and (instance.status, fault) in (
                    ("awaiting_confirm", "refresh"), ("running", "create-refresh")
                ):
                    raise RuntimeError("提交后刷新失败")
                return super().refresh(instance, *args, **kwargs)

        factory = sessionmaker(bind=self.engine, class_=FaultSession, autoflush=False)
        reviews = _sample_high_risk_reviews()
        question = patrol_service.PATROL_QUESTION
        decision = QuestionDecision(action="sql", text=question, needs_review_supplement=False)
        compiled = self._build_isolated_graph()
        lookup = run_service.find_run_by_thread
        for fault in ("rollback", "create", "lost", "refresh", "create-refresh", "unknown", "rollback-unknown"):
            atomic = []
            with (
                self.subTest(fault=fault),
                patch.object(chat_service, "SessionLocal", factory),
                patch.object(chat_service, "query_engine", None),
                patch.object(confirmation_service, "SessionLocal", self.session_factory),
                patch.object(graph, "get_analysis_graph", return_value=compiled),
                patch.object(nodes.context, "prepare_question", return_value=decision),
                patch.object(nodes.mcp_client, "query_mysql", return_value=("SELECT ...", reviews, False, reviews)),
                patch.object(nodes, "SessionLocal", self.session_factory),
                patch.object(chat_service, "_stream_answer", return_value=iter(["分析完成"])),
                patch.object(run_service, "find_run_by_thread", side_effect=RuntimeError("无法核查") if fault.endswith("unknown") else lookup),
            ):
                events = list(chat_service.iter_chat_events(question, [], 1))
                event, end = events[-1]
                thread_id = end["thread_id"]
                with self.session_factory() as db:
                    run = lookup(db, thread_id)
                    status = run.status if run else None
                card = dict(events).get("action_state", {}).get("confirmation")
                if fault in ("lost", "refresh", "create-refresh"):
                    self.assertEqual(event, "done")
                    self.assertEqual(card["thread_id"], thread_id)
                    self.assertEqual(status, "awaiting_confirm")
                    snapshot = compiled.get_state({"configurable": {"thread_id": thread_id}})
                    self.assertEqual(snapshot.values["run_id"], run.id)
                else:
                    self.assertIsNone(card)
                    self.assertEqual(event, "error")
                    self.assertFalse(end["awaiting_confirmation"])
                    self.assertNotIn("仍可继续确认", end["message"])
                if fault == "rollback-unknown":
                    self.assertEqual(status, "running")
                    self._check_stalled_patrol(run.id, thread_id)
                elif fault in ("rollback", "create"):
                    self.assertEqual(status, "error" if fault == "rollback" else None)
                    self.assertIsNone(confirmation_service.get_pending_confirmation(thread_id, 1))
                else:
                    # 核查暂时失败也必须保留已提交的挂起记录，恢复连接后可通过历史入口取消。
                    self.assertEqual(status, "awaiting_confirm")
                    self.assertIsNotNone(confirmation_service.get_pending_confirmation(thread_id, 1))
                    self.assertFalse(confirmation_service.resume_actions(thread_id, False, 1)["approved"])
                self.assertEqual(atomic, [] if fault == "create" else [1])
                if run:
                    with self.session_factory() as db:
                        steps = db.scalars(select(AgentRunStep).where(
                            AgentRunStep.run_id == run.id, AgentRunStep.step_name == "confirm_gate"
                        ).order_by(AgentRunStep.step_order)).all()
                        self.assertEqual(len(steps), 0 if fault == "rollback" else 2)
                        if steps:
                            self.assertIn("等待人工确认", steps[0].summary)

    def _check_stalled_patrol(self, run_id, thread_id):
        """数据库恢复后，历史页仅修复超时且属于本人的确认中断。"""
        with (
            patch.object(patrol_service, "SessionLocal", self.session_factory),
            patch.object(chat_service, "iter_chat_events") as stream,
            self.assertRaises(BusinessException) as busy,
        ):
            patrol_service.run_patrol(1)
        self.assertEqual(busy.exception.code, 409)
        stream.assert_not_called()
        with self.session_factory() as db:
            fresh = runs_api.get_run(run_id, SimpleNamespace(id=1), db).data
            self.assertEqual(fresh["status"], "running")
            self.assertIsNone(fresh["pending_confirmation"])
            db.get(AgentRun, run_id).update_time = datetime.now() - timedelta(seconds=130)
            db.commit()

        with self.session_factory() as db, self.assertRaises(BusinessException):
            runs_api.get_run(run_id, SimpleNamespace(id=2), db)
        with self.session_factory() as db:
            self.assertEqual(db.get(AgentRun, run_id).status, "running")
            repaired = runs_api.get_run(run_id, SimpleNamespace(id=1), db).data
            self.assertEqual(repaired["status"], "awaiting_confirm")
            self.assertEqual(repaired["pending_confirmation"]["thread_id"], thread_id)
            self.assertEqual(db.get(Product, 1).review_status, "normal")
        self.assertFalse(confirmation_service.resume_actions(thread_id, False, 1)["approved"])

    def test_patrol_recovers_interrupted_running_once(self):
        """巡检入口也能修复孤立的挂起现场，不能把普通 running 或他人的快照开放给用户。"""
        thread_id = "7" * 32
        run_id = self._pause_high_risk_run(thread_id=thread_id, question=patrol_service.PATROL_QUESTION)
        with self.session_factory() as db:
            run = db.get(AgentRun, run_id)
            run.status = "running"
            run.update_time = datetime.now() - timedelta(seconds=130)
            db.commit()
        compiled = self._build_isolated_graph()
        snap = compiled.get_state({"configurable": {"thread_id": thread_id}})
        with (
            patch.object(patrol_service, "SessionLocal", self.session_factory),
            patch.object(graph, "get_analysis_graph", return_value=compiled),
            patch.object(chat_service, "iter_chat_events") as stream,
        ):
            for invalid in [
                snap._replace(interrupts=()),
                snap._replace(values={**snap.values, "user_id": 2}),
                snap._replace(values={**snap.values, "run_id": run_id + 1}),
                snap._replace(values={**snap.values, "thread_id": "other"}),
            ]:
                with patch.object(compiled, "get_state", return_value=invalid), self.session_factory() as db:
                    data = runs_api.get_run(run_id, SimpleNamespace(id=1), db).data
                    self.assertEqual(data["status"], "running")
                    self.assertIsNone(data["pending_confirmation"])
            for _ in range(2):
                result = patrol_service.run_patrol(1)
                self.assertEqual(result["run_id"], run_id)
                self.assertTrue(result["reused"])
            stream.assert_not_called()
        with self.session_factory() as db:
            self.assertEqual(db.scalar(select(func.count(AgentRunStep.id))), 1)
            self.assertEqual(db.scalar(select(func.count(DiagnosisReport.id))), 0)

    def test_stream_handles_concurrent_history_confirmation(self):
        """模拟提交后刷新前完成确认、回答过程中被抢占，核对步序和卡片。"""
        class EarlyApproval(Session):
            def commit(self):
                thread_id = next((
                    row.thread_id for row in self.dirty
                    if isinstance(row, AgentRun) and row.status == "awaiting_confirm"
                ), None)
                super().commit()
                if thread_id:
                    confirmation_service.resume_actions(thread_id, True, 1)

        reviews = _sample_high_risk_reviews()
        question = patrol_service.PATROL_QUESTION
        decision = QuestionDecision(action="sql", text=question, needs_review_supplement=False)
        for timing in ("before_refresh", "answer_error", "answer_done"):
            failed = timing == "answer_error"
            factory = self.session_factory
            if timing == "before_refresh":
                factory = sessionmaker(bind=self.engine, class_=EarlyApproval, autoflush=False)
            with (
                self.subTest(timing=timing),
                patch.object(chat_service, "SessionLocal", factory),
                patch.object(chat_service, "query_engine", None),
                patch.object(confirmation_service, "SessionLocal", self.session_factory),
                patch.object(graph, "get_analysis_graph", return_value=self._build_isolated_graph()),
                patch.object(nodes.context, "prepare_question", return_value=decision),
                patch.object(nodes.mcp_client, "query_mysql", return_value=("SELECT ...", reviews, False, reviews)),
                patch.object(nodes, "SessionLocal", self.session_factory),
                patch.object(chat_service, "_stream_answer", return_value=iter(["回答"]), side_effect=ValueError("失败") if failed else None),
            ):
                events = chat_service.iter_chat_events(question, [], 1)
                card = next(payload for event, payload in events if event == "action_state")
                if timing == "before_refresh":
                    self.assertIsNone(card["confirmation"])
                    self.assertEqual(list(events)[-1][0], "done")
                    with self.session_factory() as db:
                        run_id = card["run_id"]
                        self.assertEqual(db.get(AgentRun, run_id).status, "success")
                        steps = db.scalars(select(AgentRunStep).where(
                            AgentRunStep.run_id == run_id,
                            AgentRunStep.step_name.in_(("confirm_gate", "execute_actions")),
                        ).order_by(AgentRunStep.step_order)).all()
                        self.assertEqual([s.step_name for s in steps], ["confirm_gate", "confirm_gate", "execute_actions"])
                        self.assertIn("等待人工确认", steps[0].summary)
                    continue
                confirmation_service._claim_confirmation(card["thread_id"], 1)
                self.assertIsNotNone(confirmation_service.get_pending_confirmation(card["thread_id"], 1))
                event, end = list(events)[-1]
                self.assertEqual(event, "error" if failed else "done")
                self.assertIn("confirmation", end)
                self.assertIsNone(end["confirmation"])
                self.assertFalse(end.get("awaiting_confirmation"))
                self.assertNotIn("仍可继续确认", end.get("message", ""))

    def test_rollback_with_failed_error_writeback_warns_before_replay(self):
        """动作回滚且失败终态写回失败时，恢复可能真正写入业务，必须事先说明。"""
        thread_id = "e" * 32
        run_id = self._pause_high_risk_run(thread_id=thread_id, question=patrol_service.PATROL_QUESTION)

        class FailCommit(Session):
            def commit(self):
                if self.new or any(isinstance(r, AgentRun) and r.status == "error" for r in self.dirty):
                    raise RuntimeError("写回事务失败")
                super().commit()

        class FailAction(Session):
            def commit(self):
                self.flush()
                raise RuntimeError("业务提交失败")

        with (
            patch.object(graph, "get_analysis_graph", return_value=self._build_isolated_graph()),
            patch.object(patrol_service, "SessionLocal", self.session_factory),
            patch.object(confirmation_service, "SessionLocal", self.session_factory),
        ):
            with (
                patch.object(confirmation_service, "SessionLocal", sessionmaker(bind=self.engine, class_=FailCommit)),
                patch.object(nodes, "SessionLocal", sessionmaker(bind=self.engine, class_=FailAction)),
                self.assertRaises(BusinessException) as caught,
            ):
                confirmation_service.resume_actions(thread_id, True, 1)
            self.assertIn("可能重新执行", caught.exception.message)
            with self.session_factory() as db:
                self.assertEqual(db.get(AgentRun, run_id).status, "confirming")
                self.assertEqual(db.scalar(select(func.count(DiagnosisReport.id))), 0)
            self._mark_stale_confirming(run_id)
            patrol = patrol_service.run_patrol(1)
            self.assertIn("可能重新执行", patrol["action_message"])
            self.assertIn("可能重新执行", patrol["confirmation"]["reason"])
            with patch.object(nodes, "SessionLocal", self.session_factory):
                confirmation_service.resume_actions(thread_id, True, 1)
            with self.session_factory() as db:
                self.assertEqual(db.get(AgentRun, run_id).status, "success")
                self.assertEqual(db.scalar(select(func.count(DiagnosisReport.id))), 1)

    def test_confirming_lock_blocks_concurrent_and_fences_stale_worker(self) -> None:
        """同秒抢锁写入精确秒级围栏；活跃 confirming 返 409 防双击；超时接管后旧恢复者迟到收尾被围栏拦截。"""
        thread_id = "2" * 32
        run_id = self._pause_high_risk_run(thread_id=thread_id, user_id=1)

        # 复现同秒边界：当 run.update_time 已等于当前整秒时，_claim_confirmation 必须显式写库，
        # 不能因 ORM 判字段未变化而触发 onupdate=datetime.now 写进微秒或 MySQL 进位导致围栏失配。
        same_second = datetime.now().replace(microsecond=0)
        with self.session_factory() as db:
            db.execute(
                update(AgentRun).where(AgentRun.id == run_id).values(update_time=same_second)
            )
            db.commit()
        with patch.object(confirmation_service, "SessionLocal", self.session_factory):
            _, _, same_sec_claim = confirmation_service._claim_confirmation(thread_id, user_id=1)
        with self.session_factory() as db:
            locked = run_service.lock_confirmation(db, thread_id, same_sec_claim)
            self.assertEqual(locked.id, run_id)
            self.assertEqual(locked.update_time, same_sec_claim)

        with self.session_factory() as db:
            run = db.scalar(select(AgentRun).where(AgentRun.id == run_id))
            stale_claim = datetime.now().replace(microsecond=0) - timedelta(seconds=300)
            new_claim = datetime.now().replace(microsecond=0)
            run.status = "confirming"
            run.update_time = new_claim
            db.commit()
            self.assertFalse(confirmation_service.is_stale_confirming_run(db, thread_id))

        restarted_graph = self._build_isolated_graph()
        with (
            patch.object(confirmation_service, "SessionLocal", self.session_factory),
            patch.object(confirmation_service.graph, "get_analysis_graph", return_value=restarted_graph),
            patch.object(nodes, "SessionLocal", self.session_factory),
        ):
            with self.assertRaises(BusinessException) as ctx_busy:
                confirmation_service.resume_actions(thread_id, approved=True, user_id=1)
            self.assertEqual(ctx_busy.exception.code, 409)

            with self.assertRaises(BusinessException) as ctx_other:
                confirmation_service.resume_actions(thread_id, approved=True, user_id=2)
            self.assertEqual(ctx_other.exception.code, 403)

            # 旧恢复者持过期 claim_time 试图写回终态，必须被围栏拦截返回 None。
            fenced = confirmation_service._record_resume_outcome(
                thread_id,
                claim_time=stale_claim,
                approved=False,
                elapsed_ms=10,
                status="cancelled",
                step_summary="旧实例迟到取消",
            )
            self.assertIsNone(fenced)

        with self.session_factory() as db:
            run = db.scalar(select(AgentRun).where(AgentRun.id == run_id))
            self.assertEqual(run.status, "confirming")
            self.assertEqual(db.scalar(select(func.count()).select_from(AgentRunStep)), 0)
            self.assertGreater(db.scalar(select(func.count()).select_from(AgentCheckpoint)), 0)

    def test_crash_after_confirm_gate_write_before_next_checkpoint_executes_actions(self) -> None:
        """崩溃窗口 1：confirm_gate 写入已存但未建新检查点（next=(), 无 actions_executed），绝不误报成功跳过写库。"""
        thread_id = "3" * 32
        run_id = self._pause_high_risk_run(thread_id=thread_id, user_id=1)

        saver1 = MySQLCheckpointSaver(session_factory=self.session_factory)
        g1 = graph.build_analysis_graph(checkpointer=saver1)
        config = {"configurable": {"thread_id": thread_id}}
        with (
            patch.object(nodes, "SessionLocal", self.session_factory),
            patch.object(saver1, "put", side_effect=RuntimeError("crash before next checkpoint")),
            patch.object(nodes.action_service, "execute_actions", side_effect=RuntimeError("not reached")),
            self.assertRaises(RuntimeError),
        ):
            g1.invoke(Command(resume=True), config=config, durability="sync")

        snap = g1.get_state(config)
        self.assertEqual(snap.next, ())
        self.assertTrue(snap.values.get("human_approved"))
        self.assertNotIn("actions_executed", snap.values)

        self._mark_stale_confirming(run_id)
        restarted_graph = self._build_isolated_graph()
        with (
            patch.object(confirmation_service, "SessionLocal", self.session_factory),
            patch.object(confirmation_service.graph, "get_analysis_graph", return_value=restarted_graph),
            patch.object(nodes, "SessionLocal", self.session_factory),
        ):
            # 历史页超时恢复入口仅提供恢复按钮并回显已保存的原决定。
            card = confirmation_service.get_pending_confirmation(
                thread_id, user_id=1, include_in_progress=True
            )
            self.assertIsNotNone(card)
            self.assertTrue(card["recovery_only"])
            self.assertTrue(card["decided_approved"])
            res = confirmation_service.resume_actions(thread_id, approved=True, user_id=1)

        self.assertTrue(res["approved"])
        self.assertEqual(len(res["actions_executed"]), 3)
        with self.session_factory() as db:
            self.assertEqual(db.scalar(select(func.count()).select_from(DiagnosisReport)), 1)
            self.assertEqual(db.scalar(select(func.count()).select_from(AlertNotification)), 1)
            self.assertEqual(db.scalar(select(Product).where(Product.id == 1)).review_status, "pending_review")
            self.assertEqual(db.scalar(select(AgentRun).where(AgentRun.id == run_id)).status, "success")
            self.assertEqual(db.scalar(select(func.count()).select_from(AgentCheckpoint)), 0)

    def test_crash_at_execute_actions_after_business_commit_is_idempotent(self) -> None:
        """崩溃窗口 2：图已推进到 next=('execute_actions',) 且业务事务已提交后崩溃，重放幂等复用绝不写双份。"""
        thread_id = "4" * 32
        run_id = self._pause_high_risk_run(thread_id=thread_id, user_id=1)

        g1 = self._build_isolated_graph()
        # 直接驱动图模拟业务提交后崩溃，也要先取得真实的执行资格。
        with patch.object(confirmation_service, "SessionLocal", self.session_factory):
            _, _, claim = confirmation_service._claim_confirmation(thread_id, 1)
        config = {"configurable": {"thread_id": thread_id, "claim_time": claim}}
        orig_execute = action_service.execute_actions
        first_results: list[dict] = []

        def commit_then_crash(db, actions, context):
            res = orig_execute(db, actions, context)
            first_results.extend(res)
            raise RuntimeError("simulated crash right after business commit")

        with (
            patch.object(nodes, "SessionLocal", self.session_factory),
            patch.object(nodes.action_service, "execute_actions", side_effect=commit_then_crash),
            self.assertRaises(RuntimeError),
        ):
            g1.invoke(Command(resume=True), config=config)

        # 验证检查点停在真实的 ("execute_actions",)，且业务表已落库各 1 条。
        snap = g1.get_state(config)
        self.assertEqual(snap.next, ("execute_actions",))
        with self.session_factory() as db:
            self.assertEqual(db.scalar(select(func.count()).select_from(DiagnosisReport)), 1)
            self.assertEqual(db.scalar(select(func.count()).select_from(AlertNotification)), 1)

        # 提交后运营已处理商品，恢复只能读回历史结果。
        with self.session_factory() as db:
            db.get(Review, 2).rating = 5
            db.get(Product, 1).review_status = "normal"
            db.commit()
        self._mark_stale_confirming(run_id)
        restarted_graph = self._build_isolated_graph()
        with (
            patch.object(confirmation_service, "SessionLocal", self.session_factory),
            patch.object(confirmation_service.graph, "get_analysis_graph", return_value=restarted_graph),
            patch.object(nodes, "SessionLocal", self.session_factory),
        ):
            card = confirmation_service.get_pending_confirmation(
                thread_id, user_id=1, include_in_progress=True
            )
            self.assertIsNotNone(card)
            replayed = confirmation_service.resume_actions(thread_id, approved=True, user_id=1)

        with self.session_factory() as db:
            self.assertEqual(db.get(Product, 1).review_status, "normal")
        self.assertEqual(replayed["actions_executed"][0]["report_id"], first_results[0]["report_id"])
        self.assertTrue(replayed["actions_executed"][0].get("deduplicated"))
        self.assertEqual(replayed["actions_executed"][1]["alert_id"], first_results[1]["alert_id"])
        self.assertTrue(replayed["actions_executed"][1].get("deduplicated"))

        with self.session_factory() as db:
            self.assertEqual(db.scalar(select(func.count()).select_from(DiagnosisReport)), 1)
            self.assertEqual(db.scalar(select(func.count()).select_from(AlertNotification)), 1)
            self.assertEqual(db.scalar(select(AgentRun).where(AgentRun.id == run_id)).status, "success")
            self.assertEqual(db.scalar(select(func.count()).select_from(AgentCheckpoint)), 0)

    def test_crash_after_graph_invoke_and_writeback_failure_preserves_checkpoint(self) -> None:
        """崩溃窗口 3：终态写回事务失败整组回滚且保留检查点，重试恢复后步骤不重复且业务零双写。"""
        thread_id = "5" * 32
        run_id = self._pause_high_risk_run(thread_id=thread_id, question=patrol_service.PATROL_QUESTION)

        # 构造写回事务 commit 时失败的会话，验证步骤与终态同事务回滚，不残留半截步骤。
        fail_once = {"triggered": False}
        orig_factory = self.session_factory

        class FailingCommitSession:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return self._inner.__exit__(*args)

            def commit(self):
                if not fail_once["triggered"]:
                    fail_once["triggered"] = True
                    raise RuntimeError("simulated db commit failure on run writeback")
                return self._inner.commit()

            def __getattr__(self, name):
                return getattr(self._inner, name)

        restarted_graph = self._build_isolated_graph()
        call_count = {"n": 0}

        def session_factory_fail_second():
            call_count["n"] += 1
            s = orig_factory()
            # 第 1 次为 _claim_confirmation，第 2 次为 _record_resume_outcome。
            return FailingCommitSession(s) if call_count["n"] == 2 else s

        with (
            patch.object(confirmation_service, "SessionLocal", side_effect=session_factory_fail_second),
            patch.object(confirmation_service.graph, "get_analysis_graph", return_value=restarted_graph),
            patch.object(nodes, "SessionLocal", self.session_factory),
        ):
            res1 = confirmation_service.resume_actions(thread_id, approved=True, user_id=1)
        self.assertTrue(res1["approved"])

        # 终态写回失败后：业务已提交、检查点保留、步骤整组回滚为 0、运行仍在 confirming。
        with self.session_factory() as db:
            self.assertEqual(db.scalar(select(func.count()).select_from(DiagnosisReport)), 1)
            self.assertGreater(db.scalar(select(func.count()).select_from(AgentCheckpoint)), 0)
            self.assertEqual(db.scalar(select(func.count()).select_from(AgentRunStep)), 0)
            self.assertEqual(db.scalar(select(AgentRun).where(AgentRun.id == run_id)).status, "confirming")

        # 超时后二次恢复：直接按检查点终态收尾并清理检查点，仅写 2 条步骤且业务表保持各 1 条。
        self._mark_stale_confirming(run_id)
        second_graph = self._build_isolated_graph()
        with (
            patch.object(confirmation_service, "SessionLocal", self.session_factory),
            patch.object(confirmation_service.graph, "get_analysis_graph", return_value=second_graph),
            patch.object(patrol_service, "SessionLocal", self.session_factory),
        ):
            card = confirmation_service.get_pending_confirmation(
                thread_id, user_id=1, include_in_progress=True
            )
            self.assertIsNotNone(card)
            self.assertTrue(card["recovery_only"])
            self.assertTrue(card["decided_approved"])
            patrol = patrol_service.run_patrol(1)
            self.assertEqual(patrol["actions_executed"], res1["actions_executed"])
            self.assertIn("已执行 3 个动作", patrol["action_message"])
            self.assertNotIn("尚未写入", patrol["action_message"])
            res2 = confirmation_service.resume_actions(thread_id, approved=False, user_id=1)

        self.assertTrue(res2["approved"])
        with self.session_factory() as db:
            self.assertEqual(db.scalar(select(func.count()).select_from(DiagnosisReport)), 1)
            self.assertEqual(db.scalar(select(func.count()).select_from(AlertNotification)), 1)
            self.assertEqual(db.scalar(select(func.count()).select_from(AgentRunStep)), 2)
            self.assertEqual(db.scalar(select(AgentRun).where(AgentRun.id == run_id)).status, "success")
            self.assertEqual(db.scalar(select(func.count()).select_from(AgentCheckpoint)), 0)

    def test_committed_probe_error_fails_closed_and_preserves_checkpoint(self) -> None:
        """业务异常分支核查已提交动作若遇数据库抖动，按保守策略保留检查点不误报回滚。"""
        thread_id = "9" * 32
        run_id = self._pause_high_risk_run(thread_id=thread_id, user_id=1)
        restarted_graph = self._build_isolated_graph()

        call_count = {"n": 0}
        orig_factory = self.session_factory

        def factory_fail_probe():
            call_count["n"] += 1
            # 第 1 次为 _claim_confirmation，第 2 次为 _has_committed_actions 核查。
            if call_count["n"] == 2:
                raise RuntimeError("transient db outage during probe")
            return orig_factory()

        with (
            patch.object(confirmation_service, "SessionLocal", side_effect=factory_fail_probe),
            patch.object(confirmation_service.graph, "get_analysis_graph", return_value=restarted_graph),
            patch.object(restarted_graph, "invoke", side_effect=RuntimeError("checkpoint write failed")),
        ):
            with self.assertRaises(BusinessException) as ctx:
                confirmation_service.resume_actions(thread_id, approved=True, user_id=1)
            self.assertEqual(ctx.exception.code, 500)
            self.assertIn("无法确认", ctx.exception.message)
            self.assertNotIn("动作已提交", ctx.exception.message)
            self.assertNotIn("已整组回滚", ctx.exception.message)

        with self.session_factory() as db:
            self.assertEqual(db.scalar(select(AgentRun).where(AgentRun.id == run_id)).status, "confirming")
            self.assertGreater(db.scalar(select(func.count()).select_from(AgentCheckpoint)), 0)

    def test_invoke_error_distinguishes_committed_and_rolled_back(self):
        """同一个图执行异常按实际提交证据分流，已写入时恢复不能再次新增。"""
        execute = action_service.execute_actions
        for committed in (False, True):
            thread_id = ("a" if committed else "b") * 32
            run_id = self._pause_high_risk_run(thread_id=thread_id)
            compiled = self._build_isolated_graph()

            def interrupt_execution(db, actions, context, *, commit=committed):
                if commit:
                    execute(db, actions, context)
                raise RuntimeError("模拟图执行异常")

            with (
                self.subTest(committed=committed),
                patch.object(confirmation_service, "SessionLocal", self.session_factory),
                patch.object(graph, "get_analysis_graph", return_value=compiled),
                patch.object(nodes, "SessionLocal", self.session_factory),
            ):
                with (
                    patch.object(action_service, "execute_actions", side_effect=interrupt_execution),
                    self.assertRaises(BusinessException) as caught,
                ):
                    confirmation_service.resume_actions(thread_id, True, 1)
                with self.session_factory() as db:
                    run = db.get(AgentRun, run_id)
                    self.assertEqual(run.status, "confirming" if committed else "error")
                    if not committed:
                        self.assertIn("回滚", run.error_message)
                        self.assertEqual(caught.exception.message, run.error_message)
                        self.assertEqual(db.scalar(select(func.count(DiagnosisReport.id))), 0)
                        self.assertFalse(compiled.get_state({"configurable": {"thread_id": thread_id}}).values)
                        continue
                self.assertIn("动作已提交", str(caught.exception))
                self._mark_stale_confirming(run_id)
                confirmation_service.resume_actions(thread_id, True, 1)
                with self.session_factory() as db:
                    self.assertEqual(db.scalar(select(func.count(DiagnosisReport.id))), 1)
                    self.assertEqual(db.scalar(select(func.count(AlertNotification.id))), 1)

    def test_idempotent_batch_still_rolls_back_on_subsequent_error(self) -> None:
        """带幂等键的同组动作中后一步失败时，外层事务整组回滚不留半成品报告。"""
        bad_batch = [
            {"type": "write_report", "summary": "应回滚的报告", "product_id": 1},
            {"type": "mark_pending_review", "product_id": 999999},
        ]
        with self.session_factory() as db:
            with self.assertRaises(BusinessException) as ctx:
                action_service.execute_actions(
                    db,
                    bad_batch,
                    {"question": "回滚测试", "user_id": 1, "thread_id": "6" * 32, "run_id": 99},
                )
            self.assertEqual(ctx.exception.code, 404)
            self.assertEqual(db.scalar(select(func.count()).select_from(DiagnosisReport)), 0)

    def test_legacy_awaiting_confirm_without_checkpoint_restores_status(self) -> None:
        """升级前遗留的 awaiting_confirm 记录若无检查点，确认返回 409 且不卡死在 confirming。"""
        thread_id = "7" * 32
        with self.session_factory() as db:
            run = run_service.create_run(db, thread_id=thread_id, question="旧记录", user_id=1)
            run_service.finish_run(db, run.id, status="awaiting_confirm", route="sql")
            run_id = run.id

        restarted_graph = self._build_isolated_graph()
        with (
            patch.object(confirmation_service, "SessionLocal", self.session_factory),
            patch.object(confirmation_service.graph, "get_analysis_graph", return_value=restarted_graph),
        ):
            with self.assertRaises(BusinessException) as ctx:
                confirmation_service.resume_actions(thread_id, approved=True, user_id=1)
            self.assertEqual(ctx.exception.code, 409)

        with self.session_factory() as db:
            run = db.scalar(select(AgentRun).where(AgentRun.id == run_id))
            self.assertEqual(run.status, "awaiting_confirm")

    def test_patrol_reuses_pending_run_across_graph_restart(self) -> None:
        """挂起的一键巡检（含超时 confirming）在重建图实例后再次触发时，仍复用原 run_id 而不重跑对话流。"""
        thread_id = "8" * 32
        run_id = self._pause_high_risk_run(
            thread_id=thread_id, question=patrol_service.PATROL_QUESTION, user_id=1
        )
        self._mark_stale_confirming(run_id)
        restarted_graph = self._build_isolated_graph()
        with (
            patch.object(patrol_service, "SessionLocal", self.session_factory),
            patch.object(patrol_service.graph, "get_analysis_graph", return_value=restarted_graph),
            patch.object(patrol_service.chat_service, "iter_chat_events") as events_mock,
        ):
            result = patrol_service.run_patrol(user_id=1)

        events_mock.assert_not_called()
        self.assertTrue(result["reused"])
        self.assertEqual(result["run_id"], run_id)
        self.assertEqual(result["thread_id"], thread_id)

    def test_ensure_action_idempotency_schema_upgrades_legacy_tables_idempotently(self) -> None:
        """既有老表缺少 run_id/action_key 时自动补齐且可重复执行，历史 NULL 行保持兼容。"""
        legacy_engine = create_engine("sqlite://")
        try:
            with legacy_engine.begin() as conn:
                conn.execute(
                    text(
                        "CREATE TABLE diagnosis_reports ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, question VARCHAR(1000) NOT NULL, "
                        "summary TEXT NOT NULL)"
                    )
                )
                conn.execute(
                    text(
                        "CREATE TABLE alert_notifications ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, title VARCHAR(100) NOT NULL, "
                        "content TEXT NOT NULL)"
                    )
                )
                conn.execute(
                    text("INSERT INTO diagnosis_reports (question, summary) VALUES ('老问题1', '老摘要1')")
                )
                conn.execute(
                    text("INSERT INTO diagnosis_reports (question, summary) VALUES ('老问题2', '老摘要2')")
                )

            ensure_action_idempotency_schema(legacy_engine)
            ensure_action_idempotency_schema(legacy_engine)

            insp = inspect(legacy_engine)
            for table in ("diagnosis_reports", "alert_notifications"):
                cols = {c["name"] for c in insp.get_columns(table)}
                self.assertIn("run_id", cols)
                self.assertIn("action_key", cols)
                uq_cols = {
                    tuple(idx["column_names"])
                    for idx in insp.get_indexes(table)
                    if idx.get("unique")
                }
                self.assertIn(("action_key",), uq_cols)

            with legacy_engine.connect() as conn:
                cnt = conn.execute(text("SELECT COUNT(*) FROM diagnosis_reports")).scalar()
                self.assertEqual(cnt, 2)
        finally:
            legacy_engine.dispose()


if __name__ == "__main__":
    unittest.main()
