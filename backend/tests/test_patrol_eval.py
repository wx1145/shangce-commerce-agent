"""巡检评测的身份、首次新增与清理权限回归测试。"""

import unittest
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.run import AgentRun
from app.models.user import User
from app.services import patrol_service
from eval import run_eval


class PatrolEvalTests(unittest.TestCase):
    def test_patrol_requires_real_identity_and_pending_actions(self):
        """空编号相等不能证明复用，两个响应都必须指向同一待确认计划。"""
        card = {"thread_id": "t", "actions": [{"type": "write_report"}]}
        first = {"reused": False, "confirmation": card, "run_id": 1, "thread_id": "t"}
        second = {**first, "reused": True}
        check = run_eval.observations.patrol_reused
        self.assertTrue(check(first, second, 1, 1))
        self.assertFalse(check(first, second, 1, 2))
        self.assertFalse(check({"reused": False, "confirmation": {}}, {"reused": True}, 0, 0))
        # 两次同时缺少同一字段和仅第二次字段失真都要失败。
        for bad in [
            {"run_id": None}, {"run_id": True}, {"thread_id": ""},
            {"confirmation": {}}, {"confirmation": {**card, "actions": []}},
            {"confirmation": {**card, "thread_id": "other"}}, {"error": "读取失败"},
            {"confirmation": {**card, "actions": [{"type": "fake"}]}},
            {"confirmation": {**card, "recovery_only": True}},
        ]:
            with self.subTest(bad=bad):
                self.assertFalse(check({**first, **bad}, {**second, **bad}, 1, 1))
                self.assertFalse(check(first, {**second, **bad}, 1, 1))

    def test_patrol_never_cancels_an_old_or_unrelated_plan(self):
        """服务把旧任务误标成首次新建时，不能通过评测，更不能清理原计划。"""
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        factory = sessionmaker(bind=engine)
        ctx = {"uid_a": 1, "token_a": "a"}
        with factory.begin() as db:
            db.add(User(id=1, username="u1", password="x", name="运营甲", role="user", status=1))

        # 旧线程先于快照存在。后两组分别制造新增运行但错报线程，以及真实新建。
        with patch.object(run_eval.observations, "SessionLocal", factory):
            for mode in ("old", "wrong_thread", "missing_actions", "new"):
                if mode == "old":
                    self._add_patrol(factory, mode)
                before = run_eval.observations._db_snapshot(1)
                if mode != "old":
                    self._add_patrol(factory, mode)
                current = run_eval.observations._db_snapshot(1)
                thread = "old" if mode == "wrong_thread" else mode
                card = {"thread_id": thread, "actions": [{"type": "send_alert"}]}
                first = {"run_id": current["latest_run_id"], "thread_id": thread, "reused": False, "confirmation": card}
                # 卡片缺字段应判失败，但仍要清理身份已核实的新任务。
                if mode == "missing_actions":
                    card.pop("actions")
                second = {**first, "reused": True}
                # 两次响应都带有合法的同一张卡，数据库身份仍须独立核对。
                with (
                    self.subTest(mode=mode),
                    patch.object(run_eval.observations, "request_patrol", side_effect=[first, second]),
                    patch.object(run_eval.observations, "_get_run_status", return_value="cancelled"),
                    patch.object(run_eval.observations, "_confirm", return_value={"code": 200, "data": {
                        "thread_id": thread, "run_id": first["run_id"], "approved": False,
                    }}) as cancel,
                ):
                    # 只有数据库核实本次新建的任务才允许清理。
                    _, obs = run_eval._eval_patrol_case(None, ctx, {}, before)
                    self.assertEqual(obs["patrol_ok"], mode == "new")
                    if mode in ("new", "missing_actions"):
                        cancel.assert_called_once_with(None, "a", thread, False)
                    else:
                        cancel.assert_not_called()

    def _add_patrol(self, factory, thread):
        with factory.begin() as db:
            db.add(AgentRun(
                thread_id=thread, question=patrol_service.PATROL_QUESTION,
                user_id=1, status="awaiting_confirm",
            ))

    def test_cleanup_must_verify_both_decision_and_status(self):
        """P01 和 A04 共用取消验收，接口成功但仍在处理中时不能通过。"""
        ctx = {"uid_a": 1, "token_a": "a", "token_b": "b", "uid_b": 2}
        first = {"run_id": 9, "thread_id": "t", "route": "sql", "confirmation": {"thread_id": "t"}}
        snap = {"runs": 1, "reports": 0, "alerts": 0, "product_status": "normal"}
        for status, approved, unknown, ok in [
            ("cancelled", False, False, True), ("confirming", False, False, False),
            ("cancelled", True, False, False), ("cancelled", False, True, False),
        ]:
            # 保持 HTTP 业务码一致，单独改变返回的决定和核实结果。
            cancel = {"code": 200, "data": {"run_id": 9, "thread_id": "t", "approved": approved, "status_unverified": unknown}}
            with (
                self.subTest(status=status, approved=approved, unknown=unknown),
                patch.object(run_eval, "_db_snapshot", return_value=snap),
                patch.object(run_eval.observations, "_get_run_status", return_value=status),
                patch.object(run_eval, "_stream_question", return_value=(first, 0.2)),
                patch.object(run_eval, "_confirm", return_value={"code": 403}),
                patch.object(run_eval.observations, "_confirm", return_value=cancel),
                # 新建和复用的约束由真实 SQLite 用例单独覆盖。
                patch.object(run_eval.observations, "owns_new_plan", return_value=True),
                patch.object(run_eval.observations, "request_patrol", return_value=first),
                patch.object(run_eval.observations, "created_patrol", return_value=True),
                patch.object(run_eval.observations, "patrol_reused", return_value=True),
            ):
                case = {"kind": "action_cross_user", "expected_code": 403, "question": "测试"}
                _, cross = run_eval._eval_action_case(None, ctx, case, snap)
                _, patrol = run_eval._eval_patrol_case(None, ctx, {}, snap)
                self.assertEqual(cross["action_ok"], ok)
                self.assertEqual(patrol["patrol_ok"], ok)
                # 账号 B 自己名下的写入也不能漏掉，哪怕接口仍返回 403 且本人取消成功。
                if ok:
                    with patch.object(run_eval, "_db_snapshot", side_effect=[snap, snap, snap, {**snap, "alerts": 1}]):
                        _, leaked = run_eval._eval_action_case(None, ctx, case, snap)
                    self.assertFalse(leaked["action_ok"])
                    # 模拟卡片串入其他线程，绝不能对那条线程发送批准或取消。
                    for card in ({"thread_id": "old"}, None):
                        first["confirmation"] = card
                        run_eval.observations._confirm.reset_mock()
                        with self.assertRaises(ValueError):
                            run_eval._eval_action_case(None, ctx, case, snap)
                        run_eval.observations._confirm.assert_called_once_with(None, "a", "t", False)
                    first["confirmation"] = {"thread_id": "t"}

    def test_second_request_timeout_only_cleans_own_new_patrol(self):
        first = {"run_id": 9, "thread_id": "t", "confirmation": {"thread_id": "t"}}
        for created in (True, False):
            with (
                self.subTest(created=created),
                patch.object(run_eval.observations, "request_patrol", side_effect=[first, TimeoutError]),
                patch.object(run_eval.observations, "created_patrol", return_value=created),
                patch.object(run_eval, "_db_snapshot", return_value={"runs": 1}),
                # 第二次请求超时仍需核实本次新建任务的最终状态。
                patch.object(run_eval.observations, "_get_run_status", return_value="cancelled"),
                patch.object(run_eval.observations, "_confirm", return_value={"code": 200, "data": {"run_id": 9, "thread_id": "t", "approved": False}}) as cancel,
                self.assertRaises(TimeoutError),
            ):
                run_eval._eval_patrol_case(None, {"uid_a": 1, "token_a": "a"}, {}, {})
            self.assertEqual(cancel.call_count, int(created))

    def test_unexpected_second_patrol_is_also_cleaned(self):
        """第二次错误新建的巡检也要清理，复用仍然判失败。"""
        ctx = {"uid_a": 1, "token_a": "a"}
        first = {"thread_id": "one", "run_id": 1, "reused": False}
        second = {"thread_id": "two", "run_id": 2, "reused": False}
        with (
            patch.object(run_eval.observations, "request_patrol", side_effect=[first, second]),
            patch.object(run_eval, "_db_snapshot", side_effect=[{"runs": 1}, {"runs": 2}]),
            patch.object(run_eval.observations, "created_patrol", return_value=True),
            patch.object(run_eval.observations, "cancel_and_verify", return_value="") as cleanup,
        ):
            # 取消结果不能抵消第二次调用新增任务的错误。
            _, obs = run_eval._eval_patrol_case(None, ctx, {}, {"runs": 0})
            self.assertFalse(obs["patrol_ok"])
            self.assertCountEqual([call.args[2]["run_id"] for call in cleanup.call_args_list], [1, 2])
