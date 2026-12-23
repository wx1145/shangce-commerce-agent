"""把图节点更新转换为运行历史摘要和前端进度提示。"""

from typing import Any

from app.agent.state import AgentState
from app.services import run_service

# 按已有图节点划分职责角色，页面进度栏据此展示「查询分析」到「报告决策」的交接。
NODE_ROLES = {
    "prepare_question": "查询分析",
    "structured_query": "查询分析",
    "semantic_query": "查询分析",
    "supplement_semantic": "查询分析",
    "build_evidence": "查询分析",
    "prepare_result": "查询分析",
    "decide_actions": "报告决策",
    "confirm_gate": "报告决策",
    "execute_actions": "报告决策",
}


def step_summary_and_detail(
    node_name: str, node_update: dict[str, Any], state: AgentState
) -> tuple[str, dict[str, Any] | None]:
    """生成适合运行历史展示的步骤摘要；仅 SQL 节点附加 sql 明细供历史抽屉核对。"""
    if node_name == "prepare_question":
        action = node_update["action"]
        if action == "clarify":
            return "信息不足，提示用户补充查询范围", None
        return f"问题理解与路由：{run_service.ROUTE_LABELS[action]}", None
    # 只有 SQL 节点附带可展开的查询原文，行数按实际返回值记录。
    if node_name == "structured_query":
        rows = node_update.get("rows", [])
        suffix = "（已达到上限，可能被截断）" if node_update.get("truncated") else ""
        return f"执行只读 SQL 查询，返回 {len(rows)} 行{suffix}", {
            "sql": node_update.get("sql", "")
        }
    if node_name == "semantic_query":
        label = run_service.ROUTE_LABELS.get(state.get("action", ""), "语义检索")
        return f"{label}并核对相关性，保留 {len(node_update.get('rows', []))} 条", None
    if node_name == "supplement_semantic":
        return f"按同款商品补充语义检索，保留 {len(node_update.get('semantic_rows', []))} 条", None
    # 补查可能命中已有评价，合并后再报告最终证据数。
    if node_name == "build_evidence":
        return f"按评价 ID 去重合并证据，共 {len(node_update.get('evidence', []))} 条", None
    if node_name == "decide_actions":
        return node_update["plan"]["decide_reason"], None
    return (
        node_update.get("status_message")
        or node_update.get("summary")
        or f"完成节点：{node_name}",
        None,
    )


def node_status_events(
    node_name: str, node_update: dict[str, Any], original_question: str
) -> list[dict[str, Any]]:
    """将节点更新转换为需要推送给前端的进度提示事件列表。"""
    role = NODE_ROLES.get(node_name, "")
    # 澄清直接展示回答，其余路由先解释问题改写再展示查询方式。
    if node_name == "prepare_question":
        action = node_update["action"]
        if action == "clarify":
            return []
        events: list[dict[str, Any]] = []
        if node_update["question"] != original_question:
            events.append(
                {"role": role, "message": f"结合上下文整理问题：{node_update['question']}"}
            )
        events.append({"role": role, "message": f"查询方式：{run_service.ROUTE_LABELS[action]}"})
        return events
    # 结果就绪后才切换进度栏角色，后续消息来自决策节点。
    if node_name == "prepare_result":
        return [{"role": "报告决策", "message": "查询分析完成，交由报告决策规划动作..."}]
    if node_name in ("decide_actions", "confirm_gate", "execute_actions"):
        message = node_update.get("status_message")
        return [{"role": role, "message": message}] if message else []
    return []
