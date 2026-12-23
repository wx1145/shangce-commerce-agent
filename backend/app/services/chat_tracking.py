"""用独立短会话记录一次对话的执行步骤，并管理挂起与收尾状态。"""

import logging
import time
from collections.abc import Callable
from typing import Any

from sqlalchemy import inspect
from sqlalchemy.orm import Session

from app.agent.state import AgentState
from app.services import confirmation_service, run_service, usage_service

logger = logging.getLogger(__name__)

# 用独立哨兵区分迭代结束与合法的空值。
ITER_END = object()

# 暂时无法读回确认状态时撤下操作按钮，保留原线程供历史页核对。
VERIFY_LATER = "暂时无法核实待确认状态，请稍后刷新运行历史"
HANDLED_ELSEWHERE = "该计划已在其他页面处理，请查看运行历史。"


class RunTracker:
    """同一轮只保存标识和会话工厂，流式输出期间不持有数据库连接。"""

    def __init__(self, session_factory: Callable[[], Session], thread_id: str, user_id: int, question: str):
        self.session_factory = session_factory
        self.thread_id = thread_id
        self.user_id = user_id
        self.run_id = self._create_run_id(question)
        self.parked = False
        self.closed = False
        self.finish_unverified = False
        self.collector = usage_service.UsageCollector()

    def _create_run_id(self, question: str) -> int | None:
        """创建运行记录。观测库不可用时仍允许继续查询。"""
        # 运行标识会贯穿整条事件流，不能拿其他用户的运行代替。
        thread_id, user_id = self.thread_id, self.user_id
        run_id: int | None = None
        try:
            with self.session_factory() as db:
                run = run_service.create_run(
                    db, thread_id=thread_id, question=question, user_id=user_id
                )
                # 主键保存在 SQLAlchemy 对象标识里，读取它不会触发过期属性的自动刷新。
                run_id = inspect(run).identity[0]
        except Exception:
            logger.exception("创建运行记录失败 thread_id=%s", thread_id)
            # 创建事务可能已提交但回执丢失。恢复原编号，让检查点与业务写入引用同一条运行。
            try:
                with self.session_factory() as db:
                    existing = run_service.find_run_by_thread(db, thread_id)
                    if existing is not None and existing.user_id == user_id and existing.status == "running":
                        run_id = existing.id
            except Exception:
                logger.exception("无法核实运行编号 thread_id=%s", thread_id)
        return run_id

    def record_step(
        self,
        *,
        step_name: str,
        summary: str,
        success: bool = True,
        elapsed_ms: int | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """用独立短会话记录单步观测数据；写库失败仅打日志，不中断主对话流。"""
        # 创建运行失败时没有可关联的主键，不能写孤立步骤。
        run_id = self.run_id
        if run_id is None:
            return
        try:
            with self.session_factory() as db:
                # 每步单独提交，下一次流式迭代可能在另一个线程执行。
                run_service.add_step(
                    db,
                    run_id,
                    step_name=step_name,
                    summary=summary,
                    success=success,
                    elapsed_ms=elapsed_ms,
                    detail=detail,
                )
        except Exception:
            logger.exception("写入运行步骤失败 run_id=%s step=%s", run_id, step_name)

    def finish(self, **kwargs: Any) -> None:
        """用独立短会话更新运行总览字段；写库失败仅打日志，不覆盖主对话结果。"""
        # 标记本轮已收尾，防止断连清理把成功或失败覆盖成取消。仅回填摘要时不改标记。
        target = kwargs.get("status")
        if target is not None:
            self.closed = True
            kwargs["expected_status"] = "running"
        run_id = self.run_id
        if run_id is None:
            return
        try:
            with self.session_factory() as db:
                run = run_service.finish_run(db, run_id, **kwargs)
                # 别的请求接管后，原流也失去清理检查点的权限。
                if target is not None and run.status != target:
                    self.finish_unverified = True
        except Exception:
            # 回执丢失不等于事务回滚，补查时保留已完成的对话结果。
            logger.exception("更新运行记录失败 run_id=%s", run_id)
            if target is not None:
                self.finish_unverified = not self._verify_finish(kwargs)

    def _verify_finish(self, updates: dict[str, Any]) -> bool:
        """原会话可能在提交后刷新失败，用独立事务核实终态或保存待补记的结果。"""
        try:
            with self.session_factory() as db:
                run = run_service.find_run_by_thread(db, self.thread_id, for_update=True)
                if run is None or (run.id, run.user_id) != (self.run_id, self.user_id):
                    return False
                if run.status != "running":
                    return run.status == updates["status"]
                # 未提交时只记录一次收尾意图。历史页恢复不再调用图，也不重放业务。
                run_service.add_step(
                    db, run.id, step_name="finish_pending", summary="运行结果待同步",
                    success=False, detail={
                        **updates, "answer_preview": (updates.get("answer_preview") or "")[:run_service.ANSWER_PREVIEW_MAX_LEN],
                    },
                )
        except Exception:
            logger.exception("暂时无法核实运行终态 run_id=%s", self.run_id)
        return False

    def _park_run(self, route: str | None, elapsed_ms: int) -> str | None:
        """确认挂起事务的实际结果。返回 None 表示暂时无法核实，必须保留检查点。"""
        run_id, thread_id, user_id = self.run_id, self.thread_id, self.user_id
        # 先尝试原子提交挂起步骤和待确认状态，再决定是否能发出卡片。
        if run_id is not None:
            try:
                with self.session_factory() as db:
                    return run_service.park_for_confirmation(
                        db, run_id, thread_id, user_id, route=route, elapsed_ms=elapsed_ms,
                    )
            except Exception:
                logger.exception("挂起提交或刷新失败，重新核实运行状态 run_id=%s", run_id)

        # 提交回执可能丢失。用独立会话重读，只有仍为 running 时才允许按失败收尾。
        try:
            with self.session_factory() as db:
                run = run_service.find_run_by_thread(db, thread_id, for_update=True)
                if run is None:
                    return "missing"
                if run.user_id != user_id or (run_id is not None and run.id != run_id):
                    return None
                # 锁内仍为运行中才可判定挂起未成功，不能覆盖其他页面已处理的状态。
                if run.status == "running":
                    run = run_service.finish_run(
                        db, run.id, status="error", expected_status="running",
                        error_message="无法保存待确认计划，动作未执行", elapsed_ms=elapsed_ms, route=route,
                    )
                return run.status
        except Exception:
            logger.exception("无法核实待确认状态，保留检查点 thread_id=%s", thread_id)
            return None

    def active_confirmation(self) -> tuple[dict[str, Any] | None, str]:
        """分别返回可操作的卡片、其他页面已处理的提示或暂时无法核实的提示。"""
        try:
            pending = confirmation_service.get_pending_confirmation(self.thread_id, self.user_id)
            # 确认锁可能已被抢占，此时图还停在原闸门，必须再核实运行状态。
            with self.session_factory() as db:
                run = run_service.find_run_by_thread(db, self.thread_id)
                if run is None or run.user_id != self.user_id or run.id != self.run_id:
                    return None, VERIFY_LATER
                if run.status in ("confirming", "success", "cancelled", "error"):
                    return None, HANDLED_ELSEWHERE
                if run.status == "awaiting_confirm" and pending is not None:
                    return pending, ""
        except Exception:
            logger.exception("无法核实对话确认入口 thread_id=%s", self.thread_id)
        return None, VERIFY_LATER

    def flush_usages(self) -> None:
        """用独立会话保存已收集的用量，不能让统计失败中断对话。"""
        records = self.collector.drain()
        if self.run_id is None or not records:
            return
        try:
            with self.session_factory() as db:
                usage_service.add_usages(db, self.run_id, records)
        except Exception:
            logger.exception("写入模型用量明细失败 run_id=%s", self.run_id)

    def next_with_usage(self, iterator: Any, step_name: str) -> Any:
        """只在当前线程推进迭代器时绑定收集器，不跨越 SSE 的 yield。"""
        with usage_service.bind_collector(self.collector, step_name):
            try:
                return next(iterator, ITER_END)
            finally:
                # 节点即使抛错，也要记录本次调用已经产生的用量。
                self.flush_usages()

    def action_event(
        self, final_state: AgentState, confirmation: dict[str, Any] | None, started: float,
    ) -> tuple[str, dict[str, Any]]:
        """核对人工确认闸门，返回动作状态或无法挂起的错误。"""
        run_id, thread_id = self.run_id, self.thread_id
        if confirmation is not None:
            # 挂起状态决定确认接口能否接单，不能当作允许丢失的观测日志。
            status = self._park_run(
                final_state.get("action"),
                int((time.perf_counter() - started) * 1000),
            )
            # 提交与刷新之间，历史页可能已经抢占甚至完成审批，继续回答但不再发卡。
            if status in ("confirming", "success", "cancelled"):
                confirmation = None
                action_message = HANDLED_ELSEWHERE
            elif status == "awaiting_confirm" and run_id is not None:
                action_message = "计划等待人工确认，尚未写入数据库"
            else:
                # 已确认缺失或失败的现场可清理；结果未知或已被接管时不能删检查点、覆盖状态。
                self.closed = True
                self.parked = status not in ("missing", "error")
                message = VERIFY_LATER if self.parked else "无法保存待确认计划，动作未执行，请重新提问"
                # 保留已查出的表格，但不能在挂起未核实时开放操作。
                return "error", {
                    "message": message, "run_id": run_id, "thread_id": thread_id,
                    "route": final_state.get("action"), "result": final_state.get("result"),
                    "confirmation": None, "awaiting_confirmation": False,
                }

            self.parked = True
        elif self.parked:
            # 图已经中断，但历史页可能在首次读取快照之前就处理了计划。
            confirmation, action_message = self.active_confirmation()
            # 查不到可操作入口时明确提示，不把未核实的计划当成执行成功。
            if action_message == VERIFY_LATER:
                return "error", {
                    "message": VERIFY_LATER, "run_id": run_id, "thread_id": thread_id,
                    "result": final_state.get("result"), "plan": final_state.get("plan"),
                    "confirmation": None, "awaiting_confirmation": False,
                }
        else:
            action_message = final_state.get("status_message", "")

        # 一次性下发查询表格与动作状态；done 事件不再重复传输大表格。
        return "action_state", {
            "run_id": run_id,
            "thread_id": thread_id,
            "route": final_state.get("action"),
            "result": final_state.get("result"),
            "plan": final_state.get("plan"),
            "confirmation": confirmation,
            "actions_executed": final_state.get("actions_executed", []),
            "action_message": action_message,
        }
