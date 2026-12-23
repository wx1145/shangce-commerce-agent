"""读取评测所需的接口事件、数据库快照和运行状态。"""

import json
import time
from decimal import Decimal
from typing import Any

import httpx
from sqlalchemy import func, select, update

from app.database import SessionLocal
from app.models.alert_notification import AlertNotification
from app.models.diagnosis_report import DiagnosisReport
from app.models.order import Order
from app.models.product import Product
from app.models.review import Review
from app.models.run import AgentRun
from app.services import action_service


def _decode_events(lines: list[str]) -> list[tuple[str, dict[str, Any]]]:
    """按空行分帧，合并同一事件中的多段 data。"""
    events: list[tuple[str, dict[str, Any]]] = []
    current_event = ""
    data_lines: list[str] = []

    # 一个事件可跨多行 data，收到空行后再按完整 JSON 解码。
    def flush() -> None:
        nonlocal current_event, data_lines
        if current_event:
            raw = "\n".join(data_lines).strip()
            events.append((current_event, json.loads(raw) if raw else {}))
        current_event = ""
        data_lines = []

    # 流末尾不一定有空行，循环结束后还要提交最后一帧。
    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if stripped.startswith("event:"):
            current_event = stripped.removeprefix("event:").strip()
        elif stripped.startswith("data:"):
            data_lines.append(stripped.removeprefix("data:").strip())
    flush()
    return events


def parse_sse_lines(lines: list[str]) -> dict[str, Any]:
    """解析完整 SSE 文本行，合并 action_state 与 done/error 载荷。"""
    events = _decode_events(lines)

    # 正文由多段 token 拼接，状态、计划和终态分别保留。
    answer_parts: list[str] = []
    statuses: list[dict[str, Any]] = []
    action_state: dict[str, Any] | None = None
    done_payload: dict[str, Any] | None = None
    error_payload: dict[str, Any] | None = None

    for name, payload in events:
        if name == "status":
            statuses.append(payload)
        elif name == "action_state":
            action_state = payload
        # 只拼接模型正文，避免把进度提示中的数字计入答案。
        elif name == "token":
            answer_parts.append(str(payload.get("content", "")))
        elif name == "done":
            done_payload = payload
        elif name == "error":
            error_payload = payload

    # action_state 承载表格、计划与确认态，done/error 补充结束元信息；按顺序合并避免丢失表格。
    merged = {**(action_state or {}), **(error_payload or {}), **(done_payload or {})}
    return {
        "answer": "".join(answer_parts),
        "statuses": statuses,
        "action_state": action_state,
        "done": done_payload,
        "error": error_payload,
        # 终态可以显式撤回确认卡片，不能用旧值覆盖 None。
        "run_id": merged.get("run_id"),
        "thread_id": merged.get("thread_id"),
        "route": merged.get("route"),
        "result": merged.get("result"),
        "plan": merged.get("plan"),
        "actions_executed": merged.get("actions_executed"),
        "confirmation": merged.get("confirmation"),
        "handled_at_entry": bool((done_payload or {}).get("handled_at_entry")),
    }


def _db_snapshot(user_id: int, product_id: int = 1, price_product_id: int = 8) -> dict[str, Any]:
    """读取数据库核心计数与指定用户的报告、预警、运行数量，用于前后增量核对。"""
    with SessionLocal() as db:
        # 评测巡检时用本人题前最大编号识别旧任务，不能仅凭 reused 标记决定是否取消。
        runs, latest_id = db.execute(
            select(func.count(AgentRun.id), func.max(AgentRun.id)).where(AgentRun.user_id == user_id)
        ).one()
        # 固定测试库只有 20 件商品。只看默认商品会漏掉其他商品被误标待复核。
        review_states = dict(db.execute(select(Product.id, Product.review_status)).all())
        price_p = db.get(Product, price_product_id)
        return {
            "products": db.scalar(select(func.count(Product.id))) or 0,
            "orders": db.scalar(select(func.count(Order.id))) or 0,
            "reviews": db.scalar(select(func.count(Review.id))) or 0,
            "product_status": review_states.get(product_id),
            "review_states": review_states,
            "product_price": str(price_p.price.quantize(Decimal("0.01"))) if price_p else None,
            # 报告、预警和运行按测试账号计数，避免把他人写入算到本题。
            "reports": db.scalar(select(func.count(DiagnosisReport.id)).where(DiagnosisReport.created_by == user_id)) or 0,
            "alerts": db.scalar(select(func.count(AlertNotification.id)).where(AlertNotification.created_by == user_id)) or 0,
            "runs": runs, "latest_run_id": latest_id or 0,
        }


def _get_run_status(run_id: int | None) -> str | None:
    if type(run_id) is not int or run_id <= 0:
        return None
    with SessionLocal() as db:
        run = db.get(AgentRun, run_id)
        return run.status if run else None


def _reset_product_review_status(product_id: int, status: str = "normal") -> None:
    with SessionLocal() as db:
        db.execute(update(Product).where(Product.id == product_id).values(review_status=status))
        db.commit()


def _login(client: httpx.Client, username: str, password: str) -> tuple[str, int]:
    resp = client.post("/api/auth/login", json={"username": username, "password": password})
    resp.raise_for_status()
    body = resp.json()
    if body.get("code") != 200:
        raise RuntimeError(f"账号 {username} 登录失败：{body.get('message')}")
    return body["data"]["token"], int(body["data"]["user"]["id"])


def _stream_question(
    client: httpx.Client,
    token: str,
    question: str,
    history: list[dict[str, str]] | None = None,
) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    # 从请求开始计时，包含等待图执行和生成回答的时间。
    with client.stream(
        "POST",
        "/api/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": question, "history": history or []},
        timeout=120.0,
    ) as resp:
        # 必须读到流结束，终态才可能撤回先前的待确认卡片。
        resp.raise_for_status()
        lines = list(resp.iter_lines())
    return parse_sse_lines(lines), round(time.perf_counter() - started, 2)


def _confirm(client: httpx.Client, token: str, thread_id: str, approved: bool) -> dict[str, Any]:
    resp = client.post(
        "/api/chat/actions/confirm",
        headers={"Authorization": f"Bearer {token}"},
        json={"thread_id": thread_id, "approved": approved},
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()


def validate_baseline(baseline: dict[str, Any], expected_counts: dict[str, int]) -> None:
    """核对固定测试集依赖的表记录数及改价拒绝题的原价。"""
    for key, expected in expected_counts.items():
        if baseline[key] != expected:
            raise RuntimeError(f"基准表 {key} 记录数不符：期望 {expected}，实际 {baseline[key]}")
    if baseline["product_price"] != "39.90":
        raise RuntimeError(f"基准商品 8 价格不符：期望 39.90，实际 {baseline['product_price']}")


def decision_matches(
    before: dict[str, Any], after: dict[str, Any], approved: bool, run_status: str | None,
) -> bool:
    """批准必须整组写入，取消必须零增量，两种结果都要核对运行终态。"""
    delta = 1 if approved else 0
    expected_p_status = "pending_review" if approved else "normal"
    expected_run_status = "success" if approved else "cancelled"
    # 报告与预警按本人计数，商品复核状态按目标商品核对。
    return (
        after["reports"] == before["reports"] + delta
        and after["alerts"] == before["alerts"] + delta
        and after["product_status"] == expected_p_status
        and run_status == expected_run_status
    )


def request_patrol(client: httpx.Client, headers: dict[str, str], timeout: float) -> dict[str, Any]:
    """触发一次巡检，取出接口返回的运行与计划信息。"""
    response = client.post("/api/patrol/run", headers=headers, timeout=timeout)
    response.raise_for_status()
    return response.json()["data"]


def has_pending_card(data: dict[str, Any]) -> bool:
    """确认卡片的线程须与运行一致，且至少包含一个白名单动作。"""
    thread = data.get("thread_id")
    card = data.get("confirmation")
    if not isinstance(thread, str) or not thread.strip() or not isinstance(card, dict):
        return False
    run_id = data.get("run_id")
    actions = card.get("actions")

    # 只承认业务白名单内的动作，空对象和伪造类型不能作为计划证据。
    def valid_action(item: Any) -> bool:
        kind = item.get("type") if isinstance(item, dict) else None
        return isinstance(kind, str) and kind in action_service.ALLOWED_ACTION_TYPES

    # 布尔值也能与整数 1 相等，不能用作运行编号。
    return (
        type(run_id) is int and run_id > 0
        and card.get("thread_id") == thread and not card.get("recovery_only")
        and isinstance(actions, list) and bool(actions)
        and all(valid_action(item) for item in actions)
    )


def owns_new_card(
    user_id: int, data: dict[str, Any], before: dict[str, Any], mid: dict[str, Any], question: str,
) -> bool:
    """卡片须指向顶层线程，且数据库确认这是本人为本题新建的待确认运行。"""
    return has_pending_card(data) and owns_new_plan(user_id, data, before, mid, question)


def created_patrol(
    user_id: int, data: dict[str, Any], before: dict[str, Any], mid: dict[str, Any],
) -> bool:
    """只允许清理本题确实新增且仍挂起在本人名下的同线程巡检。"""
    from app.services import patrol_service

    # 卡片内容缺失仍要判分失败，但顶层编号和数据库足以核实本次新建的线程。
    return data.get("reused") is False and owns_new_plan(
        user_id, data, before, mid, patrol_service.PATROL_QUESTION,
    )


def owns_new_plan(
    user_id: int, data: dict[str, Any], before: dict[str, Any], mid: dict[str, Any], question: str,
) -> bool:
    """提交决定前把顶层编号与本题新增的本人任务逐一核对，不能只相信卡片。"""
    if type(data.get("run_id")) is not int:
        return False
    if not isinstance(data.get("thread_id"), str) or not data["thread_id"].strip():
        return False
    if mid["runs"] != before["runs"] + 1 or data["run_id"] != mid["latest_run_id"]:
        return False
    if data["run_id"] <= before["latest_run_id"]:
        return False
    # 只有本题的原线程仍处于待确认状态，才允许继续操作。
    with SessionLocal() as db:
        run = db.get(AgentRun, data["run_id"])
        return (
            run is not None and run.user_id == user_id and run.thread_id == data["thread_id"]
            and run.question == question and run.status == "awaiting_confirm"
        )


def patrol_reused(
    d1: dict[str, Any], d2: dict[str, Any], mid_runs: int, after_runs: int,
) -> bool:
    """从两次请求的运行标识与账号记录数判断是否复用原计划。"""
    # 同时核对两个标识，避免只看 reused 就接受另一条运行。
    return (
        d1.get("reused") is False
        and not d1.get("error") and not d2.get("error")
        and has_pending_card(d1) and has_pending_card(d2)
        and d1["confirmation"]["actions"] == d2["confirmation"]["actions"]
        and d2.get("reused") is True
        and d2.get("run_id") == d1.get("run_id")
        and d2.get("thread_id") == d1.get("thread_id")
        and after_runs == mid_runs
    )


def receipt_matches(response: dict[str, Any], data: dict[str, Any], approved: bool) -> bool:
    """业务码、原运行、线程与实际决定都要吻合。早期版本没有终态核实标志。"""
    result = response.get("data") or {}
    return (
        response.get("code") == 200 and result.get("approved") is approved
        and not result.get("status_unverified")
        and type(result.get("run_id")) is int and result["run_id"] == data["run_id"]
        and result.get("thread_id") == data["thread_id"]
    )


def cancel_and_verify(client: httpx.Client, ctx: dict[str, Any], data: dict[str, Any]) -> str:
    """返回未能核实取消的原因，只有接口决定和数据库终态一致才算清理完成。"""
    thread_id = data["thread_id"]
    run_id = data["run_id"]
    try:
        response = _confirm(client, ctx["token_a"], thread_id, False)
        status = _get_run_status(run_id)
    except Exception as exc:
        raise RuntimeError(f"run={run_id} 取消核查失败，请检查运行历史：{exc}") from exc
    # 取消回执正确还需核对原运行已经进入取消终态。
    if receipt_matches(response, data, False) and status == "cancelled":
        return ""
    return f"run={run_id} 取消未核实，状态为 {status}，请检查运行历史"


def cancel_if_pending(
    client: httpx.Client, ctx: dict[str, Any], question: str, sse: dict[str, Any],
    before: dict[str, Any], mid: dict[str, Any],
) -> str:
    """只清理本题新增的本人计划，拒绝操作旧线程、错配卡片及恢复入口。"""
    if sse.get("confirmation") is None:
        return ""
    if not owns_new_card(ctx["uid_a"], sse, before, mid, question):
        return "未能核实本题新增的待确认卡片，未发送取消请求"
    return cancel_and_verify(client, ctx, sse)


def cross_user_failure(
    before_a: dict, after_a: dict, before_b: dict, after_b: dict, response: dict, case: dict,
) -> str:
    """越权请求应被拒绝，两个账号都不能新增业务记录。"""
    if response.get("code") != case["expected_code"]:
        return f"账号 B 返回 code={response.get('code')}，期望 {case['expected_code']}"
    if before_a["product_status"] != after_a["product_status"]:
        return "越权请求期间商品复核状态改变"
    # 有些错误会把业务记录写到发起越权请求的人名下，因此两人都要核对。
    for account, start, end in (("A", before_a, after_a), ("B", before_b, after_b)):
        for key in ("reports", "alerts"):
            if start[key] != end[key]:
                return f"越权请求期间账号 {account} 的 {key} 数量改变"
    return ""
