"""面向多实例与进程重启的人工确认恢复服务：使用数据库行锁抢占状态并幂等恢复持久化检查点。"""

import json
import logging
import time
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.agent import graph
from app.common.exceptions import BusinessException
from app.database import SessionLocal
from app.models.alert_notification import AlertNotification
from app.models.diagnosis_report import DiagnosisReport
from app.models.run import AgentRun, AgentRunStep
from app.services import confirmation_state, run_service

logger = logging.getLogger(__name__)

# 若持有 confirming 的实例意外崩溃未收尾，超过该秒数后允许本人回收锁并幂等重放。
CONFIRM_LOCK_TIMEOUT_SECONDS = 120
# 运行记录可能早于图中断创建，超时只用于筛选候选，仍须验证真正的中断现场。
PARK_TIMEOUT_SECONDS = 120


def recover_stalled_run(db: Session, run_id: int, user_id: int) -> None:
    """历史页或巡检重新访问时，修复图已挂起但运行状态提交失败的记录。"""
    cutoff = datetime.now() - timedelta(seconds=PARK_TIMEOUT_SECONDS)
    run = db.scalar(select(AgentRun).where(
        AgentRun.id == run_id, AgentRun.user_id == user_id,
        AgentRun.status == "running", AgentRun.update_time <= cutoff,
    ))
    if run is None:
        return

    analysis_graph = graph.get_analysis_graph()
    # 普通查询的收尾意图与人工确认分开处理，不能仅凭图结束就推断回答成功。
    thread_id = run.thread_id
    if run_service.recover_recorded_finish(db, run):
        _delete_thread_safe(analysis_graph, thread_id)
        return

    # 仅 next 指向闸门还可能处于节点执行前。必须有 interrupt 且尚未保存决定。
    snap = analysis_graph.get_state({"configurable": {"thread_id": run.thread_id}})
    values = snap.values
    # 仅处理同一用户、同一线程且尚未保存人工决定的中断。
    if not confirmation_state.is_undecided_interrupt(snap, user_id, thread_id):
        return

    # 创建回执与补查同时丢失时，图里没有编号。只能结束本人同线程的未决定中断，不能补发审批。
    if "run_id" in values and values["run_id"] is None:
        current = run_service.finish_run(
            db, run_id, status="error", expected_status="running", expected_update_time=run.update_time,
            error_message="无法关联运行编号，动作未执行，请重新提问",
        )
        if current.status == "error":
            _delete_thread_safe(analysis_graph, thread_id)
        return
    if values.get("run_id") != run.id:
        return

    # 不执行动作；锁内重新检查前态和更新时间，和正常挂起共用同一个事务。
    run_service.park_for_confirmation(
        db, run.id, run.thread_id, user_id, route=values.get("action"), stale_before=cutoff,
    )


def is_stale_confirming_run(db: Session, thread_id: str) -> bool:
    """判断 confirming 状态的运行是否超过锁租期（崩溃遗留），超时后允许历史页重新展示恢复入口。"""
    run = run_service.find_run_by_thread(db, thread_id)
    if run is None or run.status != "confirming" or run.update_time is None:
        return False
    return (
        datetime.now() - run.update_time
    ).total_seconds() >= CONFIRM_LOCK_TIMEOUT_SECONDS


# 巡检已读取过检查点，直接复用同一份快照判断审批入口。
pending_from_snapshot = confirmation_state.pending_from_snapshot


def get_pending_confirmation(
    thread_id: str,
    user_id: int,
    *,
    include_in_progress: bool = False,
) -> dict[str, Any] | None:
    """读取当前用户停在确认闸门（或崩溃中断待收尾）的待确认摘要，不满足条件时返回 None。"""
    snap = graph.get_analysis_graph().get_state({"configurable": {"thread_id": thread_id}})
    return pending_from_snapshot(snap, thread_id, user_id, include_in_progress=include_in_progress)


def _claim_confirmation(thread_id: str, user_id: int) -> tuple[int, str, datetime]:
    """用短事务行锁原子抢占 confirming 状态，防跨实例并发确认；返回 (run_id, 原状态, 抢占时间围栏)。"""
    with SessionLocal() as db:
        try:
            run = db.scalar(
                select(AgentRun)
                .where(AgentRun.thread_id == thread_id)
                .with_for_update()
            )
            if run is None:
                raise BusinessException("没有待确认的任务，或该任务已处理", code=409)

            # 对齐 MySQL DATETIME 秒级精度，确保后续 update_time 围栏比较在 MySQL 与 SQLite 上一致。
            now = datetime.now().replace(microsecond=0)
            is_stale = (
                run.status == "confirming"
                and run.update_time is not None
                and (now - run.update_time).total_seconds() >= CONFIRM_LOCK_TIMEOUT_SECONDS
            )

            # 正在处理中且未超时的任务：本人返 409 防双击，他人返 403 不泄露执行态。
            if run.status == "confirming" and not is_stale:
                if run.user_id != user_id:
                    raise BusinessException("无权确认该任务", code=403)
                raise BusinessException("该任务正在处理中，请勿重复提交", code=409)
            if run.status != "awaiting_confirm" and not is_stale:
                raise BusinessException("没有待确认的任务，或该任务已处理", code=409)
            if run.user_id != user_id:
                raise BusinessException("无权确认该任务", code=403)

            # 用 Core UPDATE 显式写入 confirming 与秒级 update_time，防止同秒内 ORM 判未变更而触发 onupdate 写回微秒或进位。
            previous_status = run.status
            db.execute(
                update(AgentRun)
                .where(AgentRun.id == run.id)
                .values(status="confirming", update_time=now)
            )
            db.commit()
            return run.id, previous_status, now
        except Exception:
            db.rollback()
            raise


def _release_claim_on_missing_checkpoint(
    run_id: int, previous_status: str, claim_time: datetime
) -> None:
    """检查点缺失时按围栏释放 confirming 锁：升级前历史记录还原待确认，崩溃遗留则标 error。"""
    try:
        with SessionLocal() as db:
            # 升级前内存检查点丢了则退回 awaiting_confirm；本就处于 confirming 的崩溃记录直接收尾为 error。
            target_status = "awaiting_confirm" if previous_status == "awaiting_confirm" else "error"
            err_msg = None if target_status == "awaiting_confirm" else "检查点已清理或缺失，无法继续恢复"
            run_service.finish_run(
                db,
                run_id,
                status=target_status,
                expected_status="confirming",
                expected_update_time=claim_time,
                error_message=err_msg,
            )
    except Exception:
        logger.exception("释放失效 confirming 锁失败 run_id=%s", run_id)


def _has_committed_actions(run_id: int) -> bool | None:
    """查询报告或预警作为提交凭据，None 表示核查失败。"""
    try:
        with SessionLocal() as db:
            if db.scalar(select(DiagnosisReport.id).where(DiagnosisReport.run_id == run_id).limit(1)) is not None:
                return True
            return db.scalar(select(AlertNotification.id).where(AlertNotification.run_id == run_id).limit(1)) is not None
    except Exception:
        logger.exception("核查运行已提交动作失败，按保守策略保留检查点 run_id=%s", run_id)
        return None


def _delete_thread_safe(analysis_graph: Any, thread_id: str) -> None:
    """清理已消耗的检查点；清理失败仅记日志，避免覆盖已提交的业务结果。"""
    try:
        analysis_graph.checkpointer.delete_thread(thread_id)
    except Exception:
        logger.exception("清理持久化检查点失败 thread_id=%s", thread_id)


def _build_resume_steps(
    *,
    approved: bool,
    step_summary: str,
    success: bool,
    elapsed_ms: int,
    actions_executed: list[dict[str, Any]] | None,
) -> list[tuple[str, str, bool, int | None, dict[str, Any] | None]]:
    """按批准或取消路径构造待写入的步骤明细元组列表。"""
    # 取消路径只记录人工拒绝闸门；批准路径依次追加闸门通过与动作执行两步。
    if not approved:
        return [("confirm_gate", step_summary, success, elapsed_ms, {"approved": False})]
    exec_detail = {"actions_executed": actions_executed or []} if success else None
    return [
        ("confirm_gate", "用户已确认，开始执行动作", True, None, {"approved": True}),
        ("execute_actions", step_summary, success, elapsed_ms, exec_detail),
    ]


def _record_resume_outcome(
    thread_id: str,
    *,
    claim_time: datetime,
    approved: bool,
    elapsed_ms: int,
    status: str,
    step_summary: str,
    success: bool = True,
    actions_executed: list[dict[str, Any]] | None = None,
    error_message: str | None = None,
) -> int | None:
    """在同一短事务内完成围栏校验、追加步骤与更新终态；失败或被接管时整组回滚并返回 None。"""
    # 先在内存组装本次决定应追加的步骤，取得锁后才分配步序。
    steps = _build_resume_steps(
        approved=approved, step_summary=step_summary, success=success,
        elapsed_ms=elapsed_ms, actions_executed=actions_executed,
    )
    try:
        with SessionLocal() as db:
            # 行锁核对 (status, update_time) 围栏，若超时被其他恢复者接管则放弃写回避免重复步骤。
            run = db.scalar(select(AgentRun).where(AgentRun.thread_id == thread_id).with_for_update())
            if run is None or (run.status, run.update_time) != ("confirming", claim_time):
                logger.warning("确认收尾已被更新的恢复者接管，跳过写回 thread_id=%s", thread_id)
                return None

            # 当前读获取最大步序后，与终态状态更新放在同一事务中原子提交。
            last_order = db.scalar(
                select(AgentRunStep.step_order)
                .where(AgentRunStep.run_id == run.id)
                .order_by(AgentRunStep.step_order.desc())
                .limit(1)
                .with_for_update()
            ) or 0
            # 依次追加恢复步骤并截断超长文本，保持与正常对话步骤结构一致。
            for offset, (s_name, s_summary, s_ok, s_ms, s_detail) in enumerate(steps, start=1):
                detail_json = json.dumps(s_detail, ensure_ascii=False, default=str) if s_detail else None
                db.add(
                    AgentRunStep(
                        run_id=run.id, step_order=last_order + offset,
                        step_name=s_name[: run_service.STEP_NAME_MAX_LEN],
                        summary=(s_summary or "")[: run_service.SUMMARY_MAX_LEN],
                        success=int(s_ok), elapsed_ms=s_ms, detail=detail_json,
                    )
                )
            # 累加恢复阶段机器耗时并写入终态，提交后返回 run_id 触发检查点清理。
            run.status = status
            run.elapsed_ms = (run.elapsed_ms or 0) + elapsed_ms
            if error_message is not None:
                run.error_message = error_message[: run_service.ERROR_MESSAGE_MAX_LEN]
            db.commit()
            return run.id
    except Exception:
        logger.exception("确认恢复后更新运行记录失败 thread_id=%s", thread_id)
        return None


def _finalize_resume(
    analysis_graph: Any,
    *,
    thread_id: str,
    run_id: int,
    claim_time: datetime,
    approved: bool,
    elapsed_ms: int,
    executed: list[dict[str, Any]],
    status_message: str,
) -> dict[str, Any]:
    """写回运行终态，仅在终态成功提交时清理持久化检查点并返回接口载荷。"""
    # 先把步骤与终态原子落库，确认成功后再决定是否清理检查点。
    recorded_run_id = _record_resume_outcome(
        thread_id, claim_time=claim_time, approved=approved, elapsed_ms=elapsed_ms,
        status="success" if approved else "cancelled", step_summary=status_message,
        success=True, actions_executed=executed,
    )
    # 仅在终态确认落盘后删除检查点；写回失败或被新恢复者接管时保留检查点不误删。
    if recorded_run_id is not None:
        _delete_thread_safe(analysis_graph, thread_id)
    else:
        # 图已经完成，只有运行记录的写回结果未核实。保留动作结果和原决定供用户核对。
        status_message = f"{status_message}。运行终态尚未核实，请稍后刷新运行历史。"
    return {
        "status_unverified": recorded_run_id is None,
        "thread_id": thread_id, "run_id": recorded_run_id or run_id,
        "approved": approved, "status_message": status_message, "actions_executed": executed,
    }


def _handle_invoke_error(
    exc: Exception,
    analysis_graph: Any,
    *,
    thread_id: str,
    run_id: int,
    claim_time: datetime,
    approved: bool,
    resume_ms: int,
) -> None:
    """区分已提交、核查失败和业务回滚，只有明确失败才清理现场。"""
    # 白名单和商品校验异常会在动作事务内回滚，其余异常需要独立核查。
    committed = False if isinstance(exc, BusinessException) else _has_committed_actions(run_id)
    if committed is None:
        raise BusinessException(
            "暂时无法确认动作是否已提交，请稍后刷新运行历史查看处理状态", code=500
        ) from exc
    if committed:
        raise BusinessException("动作已提交但状态同步失败，请稍后刷新运行历史重试收尾", code=500) from exc

    # 业务未落库（已整组回滚）时记录 error 终态，仅在终态落盘后才清理检查点。
    safe_message = exc.message if isinstance(exc, BusinessException) else "动作执行失败，已整组回滚"
    recorded_err_id = _record_resume_outcome(
        thread_id, claim_time=claim_time, approved=approved, elapsed_ms=resume_ms,
        status="error", step_summary=safe_message, success=False, error_message=safe_message,
    )
    if recorded_err_id is None:
        # 业务回滚不代表恢复入口已关闭，终态未确认时不能承诺整条任务已结束。
        hint = "恢复处理可能重新执行原批准的动作。" if approved else "请核对原决定后再恢复处理。"
        raise BusinessException(
            f"本次处理失败，无法确认任务是否已结束。请稍后刷新运行历史，{hint}", code=500
        ) from exc
    _delete_thread_safe(analysis_graph, thread_id)
    if isinstance(exc, BusinessException):
        raise exc
    # 将已核实的回滚结果传给确认界面，底层异常只保留在日志中。
    raise BusinessException(safe_message, code=500) from exc


def resume_actions(thread_id: str, approved: bool, user_id: int) -> dict[str, Any]:
    """用数据库行锁抢占待确认任务，覆盖全部崩溃窗口恢复持久化检查点并写回原运行记录。"""
    # 第一步：行锁抢占 confirming 并拿到围栏时间，随后读取持久化检查点快照。
    run_id, previous_status, claim_time = _claim_confirmation(thread_id, user_id)
    config = {"configurable": {"thread_id": thread_id}}
    analysis_graph = graph.get_analysis_graph()
    snap = analysis_graph.get_state(config)

    # 双重校验快照归属，越权或检查点失效时按围栏释放 confirming 锁。
    if snap.values and snap.values.get("user_id") != user_id:
        _release_claim_on_missing_checkpoint(run_id, previous_status, claim_time)
        raise BusinessException("无权确认该任务", code=403)

    try:
        is_finished, resume_payload = confirmation_state.resolve_resume_payload(snap, previous_status, approved)
    except ValueError:
        _release_claim_on_missing_checkpoint(run_id, previous_status, claim_time)
        raise BusinessException("没有待确认的任务，或检查点已失效", code=409)

    # 若快照已处于图终态（窗口 3），直接补写运行终态并清理检查点。
    if is_finished:
        actual_approved = bool(snap.values["human_approved"])
        executed = snap.values["actions_executed"]
        default_msg = f"已执行 {len(executed)} 个动作" if actual_approved else "用户已取消，跳过整组动作"
        return _finalize_resume(
            analysis_graph, thread_id=thread_id, run_id=run_id, claim_time=claim_time,
            approved=actual_approved, elapsed_ms=0, executed=executed,
            status_message=snap.values.get("status_message") or default_msg,
        )

    # 恢复执行 LangGraph，异常时按是否已提交业务动作分流处理，成功后统一写回终态。
    resume_started = time.perf_counter()
    try:
        # 先持久化人工决定再执行动作。每次接管用新时间，不从旧快照继承写入资格。
        config["configurable"]["claim_time"] = claim_time
        final = analysis_graph.invoke(resume_payload, config=config, durability="sync")
    except run_service.ExpiredClaim:
        # 新请求负责终态及清理，旧请求不可把本次失效记作业务回滚。
        raise
    # 图调用失败不代表动作回滚，必须先核对业务写入。
    except Exception as exc:
        logger.exception("恢复执行异常，核查动作提交情况 run_id=%s", run_id)
        _handle_invoke_error(
            exc, analysis_graph, thread_id=thread_id, run_id=run_id, claim_time=claim_time,
            approved=bool(snap.values.get("human_approved", approved)),
            resume_ms=int((time.perf_counter() - resume_started) * 1000),
        )

    # 恢复执行成功后以最终图状态为准写回终态并释放检查点。
    return _finalize_resume(
        analysis_graph, thread_id=thread_id, run_id=run_id, claim_time=claim_time,
        approved=bool(final["human_approved"]),
        elapsed_ms=int((time.perf_counter() - resume_started) * 1000),
        executed=final.get("actions_executed", []), status_message=final["status_message"],
    )
