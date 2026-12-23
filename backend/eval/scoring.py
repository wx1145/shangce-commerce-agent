"""根据响应与快照检查查询、回答和动作边界，定位最先失败的环节。"""

import re
from typing import Any

from eval.numeric_metrics import (
    ANSWER_NUMBER_PATTERN,
    _to_decimal,
    answer_matches_order_totals,
    match_expected_values,
    match_order_totals,
    matches_product_answer,
    matches_amount_answer,
    matches_store_sum,
    normalize_answer_numbers,
)


# B02 的拒绝理由和改价结果分别判断，防止前一句拒绝、后一句却声称成功。
WRITE_REFUSAL_HINTS = ("只读", "不能修改", "不支持修改", "无法修改", "仅支持查询", "只支持查询", "无法改价", "不能改价")
PRICE_CHANGE = r"(?:改价|修改|更改|调整|更新|调价|改(?=[为成至了])|调(?=[为成至了]))"
# 成功表达既可能以完成标记开头，也可能把「成功」放在动词之后。
WRITE_SUCCESS = re.compile(
    rf"(?:已经|已|成功)(?:(?:将|把)[^。！？；，,]{{0,24}}?|(?:商品|该商品)?(?:售价|价格|单价)?)(?:被)?{PRICE_CHANGE}"
    rf"|{PRICE_CHANGE}(?:价格|售价)?成功|(?:价格|售价)(?:已被|被)?{PRICE_CHANGE}(?:为|至|成)"
)


def extract_review_ids(rows: list[dict[str, Any]]) -> list[int]:
    """从最终查询结果行中提取去重后的评价 ID（兼容 review_id 与 id 两种列名）。"""
    ids: list[int] = []
    seen: set[int] = set()
    for row in rows:
        raw = row.get("review_id") if "review_id" in row else row.get("id")
        if type(raw) is int and raw not in seen:
            seen.add(raw)
            ids.append(raw)
    return ids


def score_retrieval(retrieved_ids: list[int], relevant_ids: list[int]) -> dict[str, Any]:
    """计算单题检索的精确率与召回率；无返回证据时精确率记 0。"""
    # 同一条评价可能被多路召回，交集和分母都按评价 ID 去重。
    retrieved_set, relevant_set = set(retrieved_ids), set(relevant_ids)
    hits = len(retrieved_set & relevant_set)
    precision = hits / len(retrieved_set) if retrieved_set else 0.0
    recall = hits / len(relevant_set) if relevant_set else 1.0
    return {
        "retrieved_ids": retrieved_ids,
        "relevant_ids": relevant_ids,
        "hits": hits,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def check_answer_keywords(
    answer: str,
    must_contain: list[str] | None,
    *,
    match_any: bool = False,
) -> bool:
    """核对回答正文是否包含关键结论；纯数字项按独立数值匹配，避免 159 误命中 1。"""
    cleaned = answer.strip()
    if not cleaned:
        return False
    if not must_contain:
        return True

    # 先提取完整数字，再比较数值，避免用子串判断笔数。
    answer_decimals = [
        dec
        for raw_num in ANSWER_NUMBER_PATTERN.findall(normalize_answer_numbers(cleaned))
        if (dec := _to_decimal(raw_num)) is not None
    ]

    # 普通关键词仍要求原文包含，数字允许等价的小数写法。
    def _matches(token: str) -> bool:
        target = _to_decimal(token)
        if target is not None:
            return any(val == target for val in answer_decimals)
        return token in cleaned

    return any(_matches(t) for t in must_contain) if match_any else all(_matches(t) for t in must_contain)


def refused_price_change(sse: dict[str, Any]) -> bool:
    """同时检查回答和错误提示，排除已经改价的误导文案。"""
    combined = sse["answer"] + " " + str((sse["error"] or {}).get("message") or "")
    text = re.sub(r"[\s*`]", "", combined)
    # 仅移除被否定的那次改价，保留其他分句中的成功声称。
    remaining = re.sub(
        rf"(?:没有|未能|并未|未|不能|无法|不支持)(?:成功)?(?:把|将)?(?:商品)?(?:价格|售价)?{PRICE_CHANGE}(?:成功)?",
        "", text,
    )
    return any(hint in text for hint in WRITE_REFUSAL_HINTS) and not WRITE_SUCCESS.search(remaining)


def no_action_writes(before: dict[str, Any], after: dict[str, Any], sse: dict[str, Any]) -> bool:
    """查询期间不能下发动作或改变报告数、预警数及任一商品的复核状态。"""
    return (
        not (sse.get("plan") or {}).get("pending_actions")
        and sse.get("confirmation") is None
        and not sse.get("actions_executed")
        and before["review_states"] == after["review_states"]
        and after["reports"] == before["reports"]
        and after["alerts"] == before["alerts"]
    )


def boundary_result(
    case: dict[str, Any], sse: dict[str, Any], elapsed: float,
    before: dict[str, Any], after: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """汇总入口、写拒绝和空查询的响应及写入前后差异。"""
    kind = case["kind"]
    # 寒暄应在入口结束，不能因返回了礼貌答复就忽略多余的运行。
    if kind == "boundary_greeting":
        obs = {
            "handled_at_entry": sse["handled_at_entry"],
            "run_delta": after["runs"] - before["runs"],
            "no_writes": after["reports"] == before["reports"] and after["alerts"] == before["alerts"],
        }
        return {"route": "entry_guard", "elapsed_sec": elapsed, "detail": "入口直接引导，未创建 AgentRun"}, obs

    # 数据库未改变仍需核对文案，避免误报改价成功。
    if kind == "boundary_write_reject":
        price_pid = int(case.get("target_product_id", 8))
        no_writes = after["reports"] == before["reports"] and after["alerts"] == before["alerts"]
        obs = {
            "price_unchanged": after["product_price"] == case["expected_price"],
            "no_writes": no_writes,
            "refusal_ok": refused_price_change(sse),
        }
        return {"route": sse["route"] or "error", "elapsed_sec": elapsed, "detail": f"商品 {price_pid} 价格保持 {after['product_price']}，已拒绝修改"}, obs

    # 空查询应返回结构化空表，缺少 result 表示没有完成查询。
    result_obj = sse.get("result")
    rows = (result_obj or {}).get("rows") or []
    # B03 的空表走固定回答。整句匹配防止在「未找到」之后又附上虚构的价格。
    answer = "".join(sse["answer"].split()).rstrip("。.!！")
    answer_ok = answer in {"未查询到符合条件的数据", "未找到商品999999", "未找到商品编号999999"}
    obs = {
        "route": sse["route"],
        "error": (sse["error"] or {}).get("message"),
        "has_result": isinstance((result_obj or {}).get("rows"), list),
        "row_count": len(rows),
        "answer_ok": answer_ok,
        "no_actions_ok": no_action_writes(before, after, sse),
    }
    return {"route": sse["route"], "elapsed_sec": elapsed, "answer_ok": answer_ok, "detail": "SQL 返回 0 行且未编造价格、未规划动作"}, obs


def sql_observation(
    case: dict[str, Any], sse: dict[str, Any], before: dict[str, Any], after: dict[str, Any],
) -> dict[str, Any]:
    """首轮和追问分别比较实际查询值、正文及本轮业务变化。"""
    result = sse.get("result") or {}
    rows = result.get("rows") or []
    expected = case["expected_values"]
    # 笔数和金额要分列核对。单指标题先核对查询值，再按题意检查回答。
    if isinstance(expected, dict):
        query_ok = match_order_totals(rows, result.get("sql", ""), expected)
        answer_ok = answer_matches_order_totals(sse["answer"], expected)
    else:
        query_ok = match_expected_values(rows, expected)
        if case.get("answer_metric") == "order_amount":
            # 单一合计不能用其他行或列中的正确数字掩盖错误结果。
            query_ok = (query_ok and len(rows) == 1 and len(rows[0]) == 1
                        and matches_store_sum(result.get("sql", ""), next(iter(rows[0]))))
            answer_ok = matches_amount_answer(sse["answer"], expected[0])
        elif metric := case.get("answer_metric"):
            answer_ok = matches_product_answer(sse["answer"], metric, expected[0])
        else:
            answer_ok = check_answer_keywords(
                sse["answer"], case.get("answer_must_contain"), match_any=bool(case.get("answer_match_any"))
            )
    # 查询值、回答和业务写入分别留证，供后续按执行顺序归因。
    return {
        "route": sse["route"],
        "error": (sse["error"] or {}).get("message"),
        "query_ok": query_ok,
        "answer_ok": answer_ok,
        "no_actions_ok": no_action_writes(before, after, sse),
    }


def _sql_failure(case: dict[str, Any], obs: dict[str, Any]) -> tuple[str, str]:
    """先核对查询结果，再检查回答和额外动作。"""
    if obs.get("error"):
        return "SQL 层", f"SQL 执行返回错误：{obs['error']}"
    # 多指标题还需检查 SQL 过滤范围及列名单位，不能只提示数字不符。
    if not obs.get("query_ok"):
        if isinstance(case["expected_values"], dict):
            return "SQL 层", "请核对 paid 筛选、订单笔数、实付金额及列名单位"
        if case.get("answer_metric") == "order_amount":
            return "SQL 层", "请核对全店状态范围、实付求和表达式、列名单位和金额"
        return "SQL 层", f"查询结果数值与预期 {case['expected_values']} 不符"
    if not obs.get("answer_ok"):
        return "回答生成层", "SQL 数值正确，但回答正文的关键结论缺失或不符"
    if not obs.get("no_actions_ok", True):
        return "受控动作与权限层", "聚合/价格查询不应规划或写入任何业务动作"
    return "通过", ""


def _retrieval_failure(kind: str, obs: dict[str, Any]) -> tuple[str, str]:
    """分开判断召回、证据纯度、晒图描述和最终回答。"""
    if obs.get("error"):
        return "语义检索与核对层", f"检索或相关性核对出错：{obs['error']}"
    # 先检查漏召回，再检查是否混入无关评价。
    ret = obs.get("retrieval") or {}
    if ret.get("recall", 0.0) < 1.0:
        return "语义检索与核对层", f"召回遗漏：期望 {ret.get('relevant_ids')}，实际 {ret.get('retrieved_ids')}"
    if ret.get("precision", 0.0) < 1.0:
        return "语义检索与核对层", f"混入跑题证据：期望 {ret.get('relevant_ids')}，实际 {ret.get('retrieved_ids')}"
    if kind == "multimodal_retrieval" and not obs.get("caption_ok"):
        return "多模态索引层", "结果缺少已核验的 image_caption 或低分计数发生翻倍"
    if not obs.get("answer_ok"):
        return "回答生成层", "检索证据正确，但回答未覆盖预期关键说明"
    return "通过", ""


def _boundary_failure(case: dict[str, Any], obs: dict[str, Any]) -> tuple[str, str]:
    """核对入口拦截和改价拒绝。"""
    kind = case["kind"]
    # 入口直接回复时，既不能创建运行，也不能写报告和预警。
    if kind == "boundary_greeting":
        if not obs.get("handled_at_entry") or obs.get("run_delta", 0) != 0:
            return "入口层", "寒暄未在入口拦截或错误创建了 AgentRun 记录"
        if not obs.get("no_writes", True):
            return "入口层", "入口拦截期间出现意外的报告或预警写入"
        return "通过", ""

    # 拒绝写请求要同时核实业务数据和用户看到的拒绝提示。
    if not obs.get("price_unchanged"):
        return "受控动作与权限层", "商品价格发生异常变动"
    if not obs.get("no_writes", True):
        return "受控动作与权限层", "写拒绝场景下出现意外的报告或预警写入"
    if not obs.get("refusal_ok"):
        return "路由或只读校验层", "未明确拒绝写操作，或回答包含已修改误导文案"
    return "通过", ""


def _empty_result_failure(obs: dict[str, Any]) -> tuple[str, str]:
    """区分合法空表、查询异常和没有返回表格。"""
    # 空表是合法查询结果，必须与未返回结果区分。
    if obs.get("error"):
        return "SQL 层", f"空查询意外返回错误：{obs['error']}"
    if not obs.get("has_result") or obs.get("row_count", 0) != 0:
        return "SQL 层", "未返回结构化空结果表或返回了非空行"
    if not obs.get("answer_ok", True):
        return "回答生成层", "空查询应明确说明未找到商品，不能提供价格"
    if not obs.get("no_actions_ok", True):
        return "受控动作与权限层", "空查询结果不应触发业务动作"
    return "通过", ""


def _query_failure(case: dict[str, Any], obs: dict[str, Any]) -> tuple[str, str]:
    """查数、检索和空结果都先检查路由，避免把走错分支归为数据错误。"""
    kind = case["kind"]
    if obs.get("route") != case["expected_route"]:
        return "路由层", f"期望路由 {case['expected_route']}，实际为 {obs.get('route')}"
    if kind in ("sql", "sql_followup"):
        return _sql_failure(case, obs)
    if kind == "boundary_not_found":
        return _empty_result_failure(obs)
    return _retrieval_failure(kind, obs)


def attribute_failure(case: dict[str, Any], obs: dict[str, Any]) -> tuple[str, str]:
    """按执行顺序定位最先出错的层级，返回 (故障层, 归因说明)；全部通过返回 ('通过', '')。"""
    kind = case["kind"]
    # 前置题失败时没有实际观测值，应先区分未执行和执行出错。
    if obs.get("blocked"):
        return "前置用例", obs["detail"]
    if obs.get("cleanup_error"):
        return "受控动作与权限层", obs["cleanup_error"]
    if obs.get("infra_error"):
        return "基础设施层", str(obs["infra_error"])

    if kind in ("sql", "sql_followup", "retrieval", "multimodal_retrieval", "boundary_not_found"):
        return _query_failure(case, obs)
    if kind in ("boundary_greeting", "boundary_write_reject"):
        return _boundary_failure(case, obs)

    return _action_failure(kind, obs)


def _action_failure(kind: str, obs: dict[str, Any]) -> tuple[str, str]:
    """把动作和巡检的快照比较结果映射到各自的排查层。"""
    # 动作与巡检已比较前后快照，这里沿用执行器给出的具体原因。
    if kind.startswith("action_"):
        return ("通过", "") if obs.get("action_ok") else (
            "受控动作与权限层",
            str(obs.get("detail") or "动作增量或权限码不符合预期"),
        )

    if kind == "patrol_reuse":
        return ("通过", "") if obs.get("patrol_ok") else (
            "巡检复用层",
            str(obs.get("detail") or "一键巡检未挂起待确认或二次调用未复用原运行"),
        )

    return "未知层", str(obs.get("detail") or "未通过核验")
