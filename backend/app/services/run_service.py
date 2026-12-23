"""写入运行状态和步骤，并保留历史查询、反馈与看板的服务入口。"""

import json
from datetime import datetime
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.common.exceptions import BusinessException
from app.models.run import AgentRun, AgentRunStep
from app.services import run_history, run_stats

# 对话、历史页和 MCP 工具共用这些入口，调用方无需了解查询的实现位置。
list_runs = run_history.list_runs
get_run_detail = run_history.get_run_detail
submit_feedback = run_history.submit_feedback
search_runs = run_history.search_runs
get_stats = run_stats.get_stats
ROUTE_LABELS = run_stats.ROUTE_LABELS

# 业务字段入库截断上限；answer_preview 列为 Text，截 500 字仅保留摘要预览。
QUESTION_MAX_LEN = 1000
STEP_NAME_MAX_LEN = 50
SUMMARY_MAX_LEN = 500
ANSWER_PREVIEW_MAX_LEN = 500
ERROR_MESSAGE_MAX_LEN = 500


def create_run(
    db: Session,
    *,
    thread_id: str,
    question: str,
    user_id: int,
) -> AgentRun:
    """创建一条状态为 running 的运行总览记录。"""
    # 入库前按表字段上限截断问题文本，初始状态固定为 running。
    run = AgentRun(
        thread_id=thread_id,
        question=question[:QUESTION_MAX_LEN],
        user_id=user_id,
        status="running",
    )
    # INSERT 已取得自增主键。避免提交后为读取编号再发一次可能超时的查询。
    try:
        db.add(run)
        db.commit()
        return run
    except Exception:
        db.rollback()
        raise


def _next_step_order(db: Session, run_id: int) -> int:
    """调用方已锁定父运行，当前读取得该运行下一步序号。"""
    last = db.scalar(
        select(AgentRunStep.step_order)
        .where(AgentRunStep.run_id == run_id)
        .order_by(AgentRunStep.step_order.desc())
        .limit(1)
        .with_for_update()
    )
    return (last or 0) + 1


def park_for_confirmation(
    db: Session, run_id: int, thread_id: str, user_id: int, *,
    route: str | None, elapsed_ms: int | None = None, stale_before: datetime | None = None,
) -> str:
    """锁定本人运行，将挂起步骤和可审批状态一次提交；重复调用不追加步骤。"""
    try:
        # 恢复前可能已有别的请求收尾，锁定读同时刷新会话内已加载的记录。
        run = db.scalar(
            select(AgentRun)
            .where(AgentRun.id == run_id, AgentRun.thread_id == thread_id, AgentRun.user_id == user_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if run is None:
            raise BusinessException("运行记录不存在或无权访问", code=404)
        too_recent = stale_before is not None and (not run.update_time or run.update_time > stale_before)
        if run.status != "running" or too_recent:
            # 并发请求已接管运行，释放锁并结束旧的可重复读快照。
            status = run.status
            db.rollback()
            return status

        # 持锁期间先分配步序，审批端取得锁时必定能看到已提交的挂起步骤。
        db.add(AgentRunStep(
            run_id=run.id, step_order=_next_step_order(db, run.id), step_name="confirm_gate",
            summary="高风险动作已暂停，等待人工确认", success=1,
        ))
        # 挂起步骤和可审批状态共同提交，不能只让其中一项生效。
        run.status = "awaiting_confirm"
        run.route = route
        if elapsed_ms is not None:
            run.elapsed_ms = elapsed_ms
        db.commit()
        db.refresh(run)
        return run.status
    except Exception:
        db.rollback()
        raise


def add_step(
    db: Session,
    run_id: int,
    *,
    step_name: str,
    summary: str,
    success: bool = True,
    elapsed_ms: int | None = None,
    detail: dict[str, Any] | None = None,
) -> AgentRunStep:
    """锁住所属运行行并以当前读获取最新步序后追加步骤，防止并发写步序冲突。"""
    try:
        # 新步骤尚未插入子表，先锁父表 agent_runs 对应行串行化同一 run_id 的步骤写入。
        owner_run_id = db.scalar(
            select(AgentRun.id).where(AgentRun.id == run_id).with_for_update()
        )
        if owner_run_id is None:
            raise BusinessException("运行记录不存在", code=404)

        # 截断超长摘要并序列化结构化 detail，在同一行锁事务内落库。
        step = AgentRunStep(
            run_id=run_id,
            step_order=_next_step_order(db, run_id),
            step_name=step_name[:STEP_NAME_MAX_LEN],
            summary=(summary or "")[:SUMMARY_MAX_LEN],
            success=1 if success else 0,
            elapsed_ms=elapsed_ms,
            detail=json.dumps(detail, ensure_ascii=False, default=str) if detail else None,
        )
        # 提交步骤并刷新自增主键，异常时整条回滚释放行锁。
        db.add(step)
        db.commit()
        db.refresh(step)
        return step
    except Exception:
        db.rollback()
        raise


def _apply_run_updates(
    run: AgentRun, *, status: str | None,
    route: str | None, elapsed_ms: int | None, add_elapsed_ms: int | None,
    error_message: str | None, answer_preview: str | None,
) -> None:
    """前态核对通过后写入终态，挂起后的回答只回填耗时和摘要。"""
    if status is not None:
        run.status = status
    # 挂起后的流式回答与确认恢复均以增量累加机器耗时，不计入人工等待时间。
    if add_elapsed_ms is not None:
        run.elapsed_ms = (run.elapsed_ms or 0) + add_elapsed_ms
    elif elapsed_ms is not None:
        run.elapsed_ms = elapsed_ms
    # 按调用方实际传入的非空字段增量回填，避免覆盖此前已写入的字段。
    if route is not None:
        run.route = route
    if error_message is not None:
        run.error_message = error_message[:ERROR_MESSAGE_MAX_LEN]
    if answer_preview is not None:
        run.answer_preview = answer_preview[:ANSWER_PREVIEW_MAX_LEN]


def finish_run(
    db: Session,
    run_id: int,
    *,
    status: str | None = None,
    # 指定原状态后，只允许从该状态切换到目标状态。
    expected_status: str | None = None,
    expected_update_time: datetime | None = None,
    elapsed_ms: int | None = None,
    add_elapsed_ms: int | None = None,
    route: str | None = None,
    error_message: str | None = None,
    answer_preview: str | None = None,
) -> AgentRun:
    """按需更新运行状态、路由、耗时或回答预览；传 status=None 时仅回填字段不改状态。"""
    try:
        # 加行锁确保流式收尾回填与确认恢复更新状态不会互相覆盖。
        run = db.scalar(
            select(AgentRun).where(AgentRun.id == run_id).with_for_update().execution_options(populate_existing=True)
        )
        if run is None:
            raise BusinessException("运行记录不存在", code=404)

        # 历史页可能已接管，前态或租期不匹配时连错误说明和耗时也不能覆盖。
        if expected_status is not None and run.status != expected_status:
            return run
        if expected_update_time is not None and run.update_time != expected_update_time:
            return run

        # 仅回填耗时/摘要且运行正处于 confirming 锁期间时，显式保持 update_time 不变以保护锁租期围栏。
        preserve_confirm_lock_time = status is None and run.status == "confirming"
        preserved_update_time = run.update_time

        _apply_run_updates(
            run, status=status, route=route,
            elapsed_ms=elapsed_ms, add_elapsed_ms=add_elapsed_ms,
            error_message=error_message, answer_preview=answer_preview,
        )

        if preserve_confirm_lock_time and preserved_update_time is not None:
            # 显式写回原 update_time，抑制 SQLAlchemy onupdate 与 MySQL ON UPDATE CURRENT_TIMESTAMP。
            db.flush()
            db.execute(
                update(AgentRun)
                .where(AgentRun.id == run.id)
                .values(update_time=preserved_update_time)
            )

        db.commit()
        db.refresh(run)
        return run
    except Exception:
        db.rollback()
        raise


def find_run_by_thread(db: Session, thread_id: str, *, for_update: bool = False) -> AgentRun | None:
    """按线程查找运行记录。挂起异常后需要根据最新状态收尾时使用锁定读。"""
    query = select(AgentRun).where(AgentRun.thread_id == thread_id)
    return db.scalar(query.with_for_update() if for_update else query)


class ExpiredClaim(BusinessException):
    """当前确认请求已失去写入资格，不能再按普通业务失败收尾。"""


def lock_confirmation(db: Session, thread_id: str, claim_time: datetime | None) -> AgentRun:
    """在写入事务内锁住原运行，直到业务动作或检查点提交才允许其他请求接管。"""
    run = db.scalar(select(AgentRun).where(
        AgentRun.thread_id == thread_id, AgentRun.status == "confirming", AgentRun.update_time == claim_time,
    ).with_for_update())
    if not claim_time or run is None:
        raise ExpiredClaim("该请求已被其他处理接管，请刷新运行历史", code=409)
    return run


def recover_recorded_finish(db: Session, run: AgentRun) -> bool:
    """恢复已明确记录的普通终态，只补写总览，不重新执行图。"""
    step = db.scalar(select(AgentRunStep).where(
        AgentRunStep.run_id == run.id, AgentRunStep.step_name == "finish_pending",
    ).order_by(AgentRunStep.step_order.desc()).limit(1))
    if step is None:
        return False

    # 从本轮收尾记录取回明确的目标，仍由行锁核对运行前态与更新时间。
    result = json.loads(step.detail)
    target = result["status"]
    current = finish_run(
        db, run.id, status=target, expected_status="running", expected_update_time=run.update_time,
        route=result.get("route"), elapsed_ms=result.get("elapsed_ms"),
        answer_preview=result.get("answer_preview"), error_message=result.get("error_message"),
    )
    return current.status == target
