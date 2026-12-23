"""按同一用户范围汇总看板卡片、路由分布、步骤耗时和每日趋势。"""

from datetime import date, datetime, timedelta
from datetime import time as dt_time
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.run import AgentFeedback, AgentRun, AgentRunStep
from app.services import usage_service

# 只展示平均耗时最高的阶段。
STEP_STATS_LIMIT = 8

# 与分析图 action 枚举对齐，将路由键值映射为中文分桶名称。
ROUTE_LABELS = {
    "sql": "SQL 查询",
    "semantic_product": "商品语义检索",
    "semantic_review": "评价语义检索",
    "clarify": "问题澄清",
}


def _run_cards(db: Session, owner_filters: list[Any]) -> dict[str, Any]:
    """汇总运行状态、成功耗时和反馈。没有样本时比率保留为空。"""
    # 先按状态汇总运行数，缺少的状态按零处理。
    status_rows = db.execute(
        select(AgentRun.status, func.count(AgentRun.id))
        .where(*owner_filters)
        .group_by(AgentRun.status)
    ).all()
    by_status = {status: int(count) for status, count in status_rows}
    total = sum(by_status.values())
    success = by_status.get("success", 0)
    failed = by_status.get("error", 0)
    cancelled = by_status.get("cancelled", 0)
    # 等待人工决定的运行尚无终态，单独计入未完成。
    unfinished = (
        by_status.get("running", 0)
        + by_status.get("awaiting_confirm", 0)
        + by_status.get("confirming", 0)
    )
    # 成功率只在成功和失败的运行中计算，排除人工取消与未完成。
    decided = success + failed
    success_rate = round(success / decided * 100, 1) if decided else None

    # 平均耗时只统计成功且有耗时记录的运行，排除早退失败和人工等待干扰。
    avg_raw = db.scalar(
        select(func.avg(AgentRun.elapsed_ms)).where(
            AgentRun.status == "success",
            AgentRun.elapsed_ms.is_not(None),
            *owner_filters,
        )
    )
    avg_elapsed_ms = round(avg_raw) if avg_raw is not None else None

    # 统计点赞/点踩数量，没有反馈时返回 None 以区分真实 0%。
    rating_rows = db.execute(
        select(AgentFeedback.rating, func.count(AgentFeedback.id))
        .join(AgentRun, AgentFeedback.run_id == AgentRun.id)
        .where(*owner_filters)
        .group_by(AgentFeedback.rating)
    ).all()
    by_rating = {int(rating): int(count) for rating, count in rating_rows}
    up_count = by_rating.get(1, 0)
    down_count = by_rating.get(-1, 0)
    rated = up_count + down_count
    up_rate = round(up_count / rated * 100, 1) if rated else None
    # 卡片保留原始计数，前端可同时解释两个比率的分母。
    return {
        "total_runs": total,
        "success_runs": success,
        "failed_runs": failed,
        "cancelled_runs": cancelled,
        "unfinished_runs": unfinished,
        "success_rate": success_rate,
        "avg_elapsed_ms": avg_elapsed_ms,
        "up_count": up_count,
        "down_count": down_count,
        "up_rate": up_rate,
    }


def _route_distribution(db: Session, owner_filters: list[Any]) -> list[dict[str, Any]]:
    """按路由展示名汇总次数，按使用频率降序返回。"""
    # 路由分布：先按中文展示名聚合，避免 NULL 与未知值出现重复的「未判定」。
    route_rows = db.execute(
        select(AgentRun.route, func.count(AgentRun.id))
        .where(*owner_filters)
        .group_by(AgentRun.route)
    ).all()
    # 多个原始路由可能映射为同一个中文标签，合并后再排序。
    counts_by_label: dict[str, int] = {}
    for route, count in route_rows:
        label = ROUTE_LABELS.get(route, "未判定")
        counts_by_label[label] = counts_by_label.get(label, 0) + int(count)
    return sorted(
        [{"name": name, "count": count} for name, count in counts_by_label.items()],
        key=lambda item: item["count"],
        reverse=True,
    )


def _step_stats(db: Session, owner_filters: list[Any]) -> list[dict[str, Any]]:
    """按阶段统计有耗时记录的步骤，仅返回平均耗时最高的几项。"""
    # 各阶段平均/最大耗时 Top 8。
    step_rows = db.execute(
        select(
            AgentRunStep.step_name,
            func.count(AgentRunStep.id),
            func.avg(AgentRunStep.elapsed_ms),
            func.max(AgentRunStep.elapsed_ms),
        )
        # 步骤表没有用户字段，必须关联所属运行后再按用户筛选。
        .join(AgentRun, AgentRunStep.run_id == AgentRun.id)
        .where(AgentRunStep.elapsed_ms.is_not(None), *owner_filters)
        .group_by(AgentRunStep.step_name)
        .order_by(func.avg(AgentRunStep.elapsed_ms).desc())
        .limit(STEP_STATS_LIMIT)
    ).all()
    # 整理为按平均耗时降序的 Top 8 列表，便于前端直接渲染横向条形图。
    return [
        {
            "step_name": step_name,
            "count": int(count),
            "avg_ms": round(avg_ms),
            "max_ms": int(max_ms),
        }
        for step_name, count, avg_ms, max_ms in step_rows
    ]


def _daily_counts(
    db: Session, owner_filters: list[Any], start_dt: datetime, end_dt: datetime, trend_days: int,
) -> list[dict[str, Any]]:
    """统计窗口内每个自然日的运行量，缺失日期补零。"""
    start_day = start_dt.date()
    day_col = func.date(AgentRun.create_time)
    # 按创建时间筛选，分组时才将时间转换为日期。
    trend_rows = db.execute(
        select(day_col.label("day"), func.count(AgentRun.id))
        .where(
            AgentRun.create_time >= start_dt,
            AgentRun.create_time < end_dt,
            *owner_filters,
        )
        .group_by(day_col)
    ).all()
    # 按完整自然日序列补零，确保前端折线/柱状图 X 轴连续不缺失空白日。
    by_day = {str(day): int(count) for day, count in trend_rows}
    return [
        {
            "date": (start_day + timedelta(days=offset)).isoformat(),
            "count": by_day.get((start_day + timedelta(days=offset)).isoformat(), 0),
        }
        for offset in range(trend_days)
    ]


def get_stats(
    db: Session,
    *,
    user_id: int,
    only_mine: bool = True,
    trend_days: int = 14,
) -> dict[str, Any]:
    """汇总观测看板指标卡片、路由分布、Top 8 阶段耗时与近 N 天运行趋势。"""
    owner_filters = [AgentRun.user_id == user_id] if only_mine else []

    # 所有看板查询共用同一组归属条件，避免分项统计扩大可见范围。
    cards = _run_cards(db, owner_filters)
    route_distribution = _route_distribution(db, owner_filters)
    step_stats = _step_stats(db, owner_filters)

    # 近 N 天运行量趋势：用左闭右开范围过滤保留索引可用，并对无运行日期补 0。
    today = date.today()
    start_day = today - timedelta(days=trend_days - 1)
    start_dt = datetime.combine(start_day, dt_time.min)
    end_dt = datetime.combine(today + timedelta(days=1), dt_time.min)
    run_trend = _daily_counts(db, owner_filters, start_dt, end_dt, trend_days)

    # 按同一权限口径与时间窗口汇总 Token 成本卡片、分模型统计与近 N 天趋势。
    usage_stats = usage_service.get_usage_stats(
        db,
        owner_filters=owner_filters,
        start_day=start_day,
        start_dt=start_dt,
        end_dt=end_dt,
        trend_days=trend_days,
    )

    # 拼装前端 Metrics.vue 所需的全部卡片与图表数据。
    return {
        "cards": {**cards, **usage_stats["cards"]},
        "route_distribution": route_distribution,
        "step_stats": step_stats,
        "run_trend": run_trend,
        "model_cost_stats": usage_stats["model_cost_stats"],
        "token_trend": usage_stats["token_trend"],
        "trend_days": trend_days,
    }
