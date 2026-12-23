"""根据检查点判断可展示的审批入口以及恢复时应传给图的决定。"""

from typing import Any

from langgraph.types import Command


def pending_from_snapshot(
    snap: Any, thread_id: str, user_id: int, *, include_in_progress: bool
) -> dict[str, Any] | None:
    """从同一份快照判断归属、待审批或恢复原决定，避免巡检重复读取时状态变化。"""
    # 仅允许本人查看处于确认闸门的待确认任务，防止越权窥探他人执行计划。
    if snap.values.get("user_id") != user_id or "plan" not in snap.values:
        return None

    plan = snap.values["plan"]
    # 旧检查点没有计划时间，不能用恢复时间冒充取证时间。
    rows = snap.values.get("evidence") or snap.values.get("rows", [])
    details = "、".join(
        f"商品 ID {row['product_id']} / 评价 ID {row.get('review_id') or row.get('id')}（{row['rating']} 分）"
        for row in rows if "rating" in row and "product_id" in row
    )
    basis = ""
    if details:
        planned = plan.get("planned_at", "旧计划未记录时间")
        basis = f"。计划快照（{planned}）含{details}。首次写入前会核对这些评价，变化后须重新查询并确认。"
    # 尚未记录人工决定时才允许在批准和取消之间选择。
    if snap.next == ("confirm_gate",):
        return {
            "thread_id": thread_id,
            "actions": plan["pending_actions"],
            "risk_level": plan["risk_level"],
            "reason": plan["decide_reason"] + basis,
        }

    # 超时崩溃遗留的 confirming 记录若已保存人工决定，仅暴露恢复入口并明确展示原决定。
    if include_in_progress and (
        snap.next == ("execute_actions",)
        or (snap.next == () and "human_approved" in snap.values)
    ):
        decided_approved = bool(snap.values.get("human_approved"))
        if not decided_approved:
            reason = "原决定为取消动作，恢复处理将按原决定取消，不执行计划。"
        elif snap.next == () and "actions_executed" in snap.values:
            count = len(snap.values["actions_executed"])
            reason = f"原决定为批准执行，已执行 {count} 个动作，恢复处理只同步运行状态。"
        else:
            reason = "原决定为批准执行，恢复处理可能重新执行原计划，已提交的报告和预警会自动去重。"
        # 返回 recovery_only=True 指示前端隐藏批准/取消双按钮，只展示按原决定恢复的按钮。
        return {
            "thread_id": thread_id,
            "actions": plan["pending_actions"],
            "risk_level": plan["risk_level"],
            "reason": reason + basis.lstrip("。"),
            "recovery_only": True,
            "decided_approved": decided_approved,
        }
    return None


def resolve_resume_payload(
    snap: Any, previous_status: str, approved: bool
) -> tuple[bool, Any]:
    """解析检查点位置，返回 (是否已结束快照, 传给 invoke 的载荷)；非法检查点抛 ValueError。"""
    vals = snap.values or {}
    # 窗口 3：动作与图都已跑完，仅差终态写回，直接按快照结果收尾无需再次 invoke。
    if previous_status == "confirming" and snap.next == () and {"human_approved", "actions_executed"} <= vals.keys():
        return True, None
    # 正常挂起于确认闸门，传入本次人工决定 Command(resume=approved)。
    if snap.next == ("confirm_gate",):
        return False, Command(resume=approved)
    # 窗口 1/2：已保存人工决定但中途崩溃，传 None 从断点按原决定继续执行。
    if previous_status == "confirming" and (
        snap.next == ("execute_actions",) or (snap.next == () and "human_approved" in vals)
    ):
        return False, None
    raise ValueError("missing_or_invalid_checkpoint")


def is_undecided_interrupt(snap: Any, user_id: int, thread_id: str) -> bool:
    """只有本人的高风险闸门已实际中断且没有保存决定时，才允许恢复审批。"""
    values = snap.values
    return (
        snap.next == ("confirm_gate",) and bool(snap.interrupts)
        and (values.get("user_id"), values.get("thread_id")) == (user_id, thread_id)
        and "human_approved" not in values
        and bool(values.get("plan", {}).get("need_human_confirm"))
    )
