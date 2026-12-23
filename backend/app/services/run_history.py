"""按用户查询运行历史和步骤，并保存本人对单次运行的反馈。"""

import json
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.common.exceptions import BusinessException
from app.common.response import PageResponse
from app.models.run import AgentFeedback, AgentRun, AgentRunStep
from app.services import usage_service

# 反馈文本留在历史详情中，限制单条长度。
COMMENT_MAX_LEN = 500


def list_runs(
    db: Session,
    user_id: int,
    page: int = 1,
    page_size: int = 10,
) -> PageResponse:
    """分页查询当前登录用户本人的运行历史列表。"""
    # 强制按当前用户归属过滤，先查分页列表再一次批量聚合本页 Token 与估算费用。
    owner_filter = AgentRun.user_id == user_id
    total = db.scalar(select(func.count(AgentRun.id)).where(owner_filter)) or 0
    rows = db.scalars(
        select(AgentRun)
        .where(owner_filter)
        .order_by(AgentRun.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    # 一次批量聚合当前页所有运行的 Token 与估算费用，避免列表页 N+1 查询。
    usage_map = usage_service.summarize_runs(db, [row.id for row in rows])
    return PageResponse(
        list=[_run_brief(row, usage_map.get(row.id)) for row in rows],
        total=total,
    )


def search_runs(
    db: Session,
    user_id: int,
    keyword: str = "",
    limit: int = 5,
) -> list[dict[str, Any]]:
    """按调用方传入的用户 ID 筛选最近的运行记录，可选按问题关键词字面过滤。"""
    safe_limit = max(1, min(limit, 20))
    query = select(AgentRun).where(AgentRun.user_id == user_id)
    cleaned_keyword = keyword.strip()
    if cleaned_keyword:
        # autoescape=True 将 % 和 _ 视为普通字符，防止通配符放宽筛选范围。
        query = query.where(
            AgentRun.question.contains(cleaned_keyword, autoescape=True)
        )
    rows = db.scalars(query.order_by(AgentRun.id.desc()).limit(safe_limit)).all()
    return [_run_brief(row) for row in rows]


def get_run_detail(db: Session, run_id: int, user_id: int) -> dict[str, Any]:
    """查询本人单次运行的完整步骤明细与反馈；不存在或非本人统一返回 404。"""
    # 合并过滤主键与归属用户，避免按顺序枚举他人 run_id。
    run = db.scalar(
        select(AgentRun).where(AgentRun.id == run_id, AgentRun.user_id == user_id)
    )
    if run is None:
        raise BusinessException("运行记录不存在或无权访问", code=404)

    # 依次查询执行步骤时间线、本人反馈以及模型调用 Token 明细。
    steps = db.scalars(
        select(AgentRunStep)
        .where(AgentRunStep.run_id == run_id)
        .order_by(AgentRunStep.step_order.asc())
    ).all()
    feedback = db.scalar(
        select(AgentFeedback).where(
            AgentFeedback.run_id == run_id,
            AgentFeedback.user_id == user_id,
        )
    )
    # 先校验运行归属，再读取该运行的用量与明细。
    usage_summary = usage_service.summarize_runs(db, [run_id]).get(run_id)
    usages = usage_service.list_run_usages(db, run_id)
    # 合并主运行摘要与明细列表返回给前端抽屉，步骤 detail 按 JSON 还原。
    return {
        **_run_brief(run, usage_summary),
        "prompt_tokens": (usage_summary or {}).get("prompt_tokens", 0),
        "completion_tokens": (usage_summary or {}).get("completion_tokens", 0),
        "missing_usage_calls": (usage_summary or {}).get("missing_usage_calls", 0),
        "answer_preview": run.answer_preview,
        "error_message": run.error_message,
        # 步骤 detail 存库为 JSON 字符串，输出前还原为结构化对象供前端展开。
        "steps": [
            {
                "id": step.id,
                "step_order": step.step_order,
                "step_name": step.step_name,
                "summary": step.summary,
                "success": bool(step.success),
                "elapsed_ms": step.elapsed_ms,
                "detail": json.loads(step.detail) if step.detail else None,
            }
            for step in steps
        ],
        # 模型调用明细单独展示，不能与图节点步骤混排。
        "usages": usages,
        "feedback": _feedback_dict(feedback) if feedback else None,
    }


def submit_feedback(
    db: Session,
    *,
    run_id: int,
    user_id: int,
    rating: int,
    comment: str | None = None,
) -> dict[str, Any]:
    """提交或修改本人某次运行的有用/没用反馈，同一运行只保留最新一条。"""
    if rating not in (1, -1):
        raise BusinessException("rating 只能是 1（有用）或 -1（没用）", code=400)

    clean_comment = (comment or "").strip()[:COMMENT_MAX_LEN] or None
    try:
        # 先锁住对应的运行记录并校验归属，不存在或他人记录统一返回 404。
        run = db.scalar(
            select(AgentRun)
            .where(AgentRun.id == run_id, AgentRun.user_id == user_id)
            .with_for_update()
        )
        if run is None:
            raise BusinessException("运行记录不存在或无权访问", code=404)

        # 锁定已有反馈行，避免并发双击重复插入。
        existing = db.scalar(
            select(AgentFeedback)
            .where(
                AgentFeedback.run_id == run_id,
                AgentFeedback.user_id == user_id,
            )
            .with_for_update()
        )
        # 已有反馈时原位覆写，否则新增一条，保证同一运行仅保留最新评价。
        if existing is not None:
            existing.rating = rating
            existing.comment = clean_comment
            target = existing
        else:
            target = AgentFeedback(
                run_id=run_id,
                user_id=user_id,
                rating=rating,
                comment=clean_comment,
            )
            db.add(target)

        # 提交反馈并刷新时间字段，失败时回滚释放运行与反馈行锁。
        db.commit()
        db.refresh(target)
        return _feedback_dict(target)
    except Exception:
        db.rollback()
        raise


def _run_brief(
    run: AgentRun, usage_summary: dict[str, Any] | None = None
) -> dict[str, Any]:
    """将 AgentRun 转为列表与详情共用的精简字典，附带聚合后的 Token 与成本摘要。"""
    # 历史旧运行未入账 agent_run_usages 时 usage_summary 为 None，对应用量字段补零。
    return {
        "id": run.id,
        "thread_id": run.thread_id,
        "question": run.question,
        "user_id": run.user_id,
        "route": run.route,
        "status": run.status,
        "elapsed_ms": run.elapsed_ms,
        # 汇总单次运行的总 Token、估算费用与模型调用次数。
        "total_tokens": (usage_summary or {}).get("total_tokens", 0),
        "estimated_cost": (usage_summary or {}).get("estimated_cost", 0.0),
        "model_calls": (usage_summary or {}).get("model_calls", 0),
        "create_time": (
            run.create_time.isoformat(sep=" ", timespec="seconds")
            if run.create_time
            else None
        ),
    }


def _feedback_dict(feedback: AgentFeedback) -> dict[str, Any]:
    """将用户反馈记录转为响应字典。"""
    return {
        "id": feedback.id,
        "run_id": feedback.run_id,
        "user_id": feedback.user_id,
        "rating": feedback.rating,
        "comment": feedback.comment,
    }
