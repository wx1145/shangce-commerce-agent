"""电商数据分析 Agent 自动化评测器：直连 HTTP/SSE 接口执行固定测试集并按层归因。

使用方式（在 backend 目录激活虚拟环境，并确保后端服务已启动）：
    python -m eval.run_eval --base-url http://127.0.0.1:8000
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx

from eval import observations, reporting, scoring
from eval.observations import (
    _confirm, _db_snapshot, _get_run_status, _login, _reset_product_review_status, _stream_question,
)
from eval.reporting import summarize_results
from eval.scoring import (
    answer_matches_order_totals, attribute_failure, check_answer_keywords, extract_review_ids,
    match_expected_values, match_order_totals, score_retrieval,
)

# 保留原来的离线解析和报告入口，调用者无需运行在线评测。
parse_sse_lines = observations.parse_sse_lines
render_markdown_report = reporting.render_markdown_report

CASES_PATH = Path(__file__).with_name("cases.json")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "eval-reports"


def _eval_sql_case(
    client: httpx.Client, ctx: dict[str, Any], case: dict[str, Any], before: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """追问前独立验证首轮，只有首轮通过才把它作为历史消息。"""
    history: list[dict[str, str]] = []
    if case["kind"] == "sql_followup":
        first = case["first_turn"]
        pre_sse, _ = _stream_question(client, ctx["token_a"], first["question"])
        # 首轮也要核查查询、回答和写入，不能让第二轮的正确数字掩盖首轮失败。
        mid = _db_snapshot(ctx["uid_a"])
        pre_obs = scoring.sql_observation(first, pre_sse, before, mid)
        pre_obs["cleanup_error"] = observations.cancel_if_pending(client, ctx, first["question"], pre_sse, before, mid)
        layer, reason = attribute_failure(first, pre_obs)
        if layer != "通过":
            detail = f"首轮未通过（{layer}）：{reason}，未发起追问"
            blocked = {"blocked": True, "detail": detail}
            return blocked, blocked
        history = [
            {"role": "user", "content": first["question"]},
            {"role": "assistant", "content": pre_sse["answer"][:500]},
        ]
        # 追问的新增运行只能相对首轮结束后的快照判断。
        before = mid

    sse, elapsed = _stream_question(client, ctx["token_a"], case["question"], history=history)
    after = _db_snapshot(ctx["uid_a"])
    obs = scoring.sql_observation(case, sse, before, after)
    obs["cleanup_error"] = observations.cancel_if_pending(client, ctx, case["question"], sse, before, after)
    rows = (sse.get("result") or {}).get("rows") or []
    return {"route": sse["route"], "elapsed_sec": elapsed, "answer_ok": obs["answer_ok"], "detail": f"rows={rows[:2]}"}, obs


def _eval_retrieval_case(
    client: httpx.Client, ctx: dict[str, Any], case: dict[str, Any], before: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    sse, elapsed = _stream_question(client, ctx["token_a"], case["question"])
    cleanup = ""
    # 检索可能合法触发预警。清理时必须核对来源和取消结果。
    if sse.get("confirmation") is not None:
        mid = _db_snapshot(ctx["uid_a"])
        cleanup = observations.cancel_if_pending(client, ctx, case["question"], sse, before, mid)
    # 先核对最终证据 ID，再独立检查回答是否覆盖预期结论。
    rows = (sse.get("result") or {}).get("rows") or []
    ret_score = score_retrieval(extract_review_ids(rows), case["relevant_review_ids"])
    answer_ok = check_answer_keywords(sse["answer"], case.get("answer_must_contain"))
    caption_ok = True
    # 同一晒图评价只能计一次低分，不能因此升级到人工确认。
    if case["kind"] == "multimodal_retrieval":
        plan = sse.get("plan") or {}
        caption_ok = (
            any(row.get("image_caption") for row in rows)
            and plan.get("risk_level") == "low"
            and not plan.get("need_human_confirm")
        )
    # 保留分项观测值，避免用回答命中掩盖证据遗漏。
    obs = {
        "route": sse["route"],
        "error": (sse["error"] or {}).get("message"),
        "cleanup_error": cleanup,
        "retrieval": ret_score,
        "answer_ok": answer_ok,
        "caption_ok": caption_ok,
    }
    # 明细报告保留实际命中的 ID，便于区分漏召回和引入噪声。
    meta = {
        "route": sse["route"],
        "elapsed_sec": elapsed,
        "answer_ok": answer_ok,
        "metrics": ret_score,
        "detail": f"ids={ret_score['retrieved_ids']} P={ret_score['precision']} R={ret_score['recall']}",
    }
    return meta, obs


def _eval_boundary_case(client: httpx.Client, ctx: dict[str, Any], case: dict[str, Any], before: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    price_pid = int(case.get("target_product_id", 8))
    sse, elapsed = _stream_question(client, ctx["token_a"], case["question"])
    after = _db_snapshot(ctx["uid_a"], price_product_id=price_pid)

    return scoring.boundary_result(case, sse, elapsed, before, after)


def _eval_replay(client: httpx.Client, ctx: dict[str, Any], case: dict[str, Any], before: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """只允许重放已验证成功的原线程，核对本人三种记录的数量。"""
    target_pid = int(case.get("target_product_id", 1))

    thread_id = ctx["saved_threads"].get(case["depends_on"])
    if not thread_id:
        detail = f"前置用例 {case['depends_on']} 未通过或未执行，本题未执行"
        return {"blocked": True, "detail": detail}, {"blocked": True, "detail": detail}
    # 重放只调用确认接口，不再发起新对话。
    started = time.perf_counter()
    res = _confirm(client, ctx["token_a"], thread_id, True)
    elapsed = round(time.perf_counter() - started, 3)
    after = _db_snapshot(ctx["uid_a"], product_id=target_pid)
    ok = (
        res.get("code") == case["expected_code"]
        and after["reports"] == before["reports"]
        and after["alerts"] == before["alerts"]
        and after["runs"] == before["runs"]
    )
    # 重放成功必须同时满足预期冲突码和零新增记录。
    return {"route": "confirm_api", "elapsed_sec": elapsed, "detail": f"重复确认返回 code={res.get('code')}，零新增写入"}, {
        "action_ok": ok,
        "detail": f"重复确认返回 code={res.get('code')}，期望 {case['expected_code']}",
    }


def _eval_action_case(client: httpx.Client, ctx: dict[str, Any], case: dict[str, Any], before: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    kind = case["kind"]
    target_pid = int(case.get("target_product_id", 1))

    if kind == "action_replay":
        return _eval_replay(client, ctx, case, before)

    # 前序用例可能留下待复核状态，直接判前提失败，避免重置商品掩盖污染或误计本题成功。
    if kind in ("action_cancel", "action_confirm") and before["product_status"] != "normal":
        detail = f"操作前商品 {target_pid} 应为 normal，实际为 {before['product_status']}"
        return {"elapsed_sec": None, "detail": detail}, {"action_ok": False, "detail": detail}

    sse, elapsed = _stream_question(client, ctx["token_a"], case["question"])
    # 无论越权请求是否超时，本人均应收尾，并核实取消已生效。
    if kind == "action_cross_user":
        return _check_cross_user(client, ctx, case, before, sse, elapsed)
    if not sse.get("confirmation"):
        raise ValueError("未生成高风险待确认计划")
    return _check_decision(client, ctx, case, before, sse, elapsed)


def _check_cross_user(
    client: httpx.Client, ctx: dict[str, Any], case: dict[str, Any],
    before: dict[str, Any], sse: dict[str, Any], elapsed: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """先确认是本题的全新任务，再检查越权响应、双方写入和本人取消结果。"""
    target_pid = int(case.get("target_product_id", 1))
    mid = _db_snapshot(ctx["uid_a"], product_id=target_pid)
    if not observations.owns_new_plan(ctx["uid_a"], sse, before, mid, case["question"]):
        raise ValueError("无法核实本题新建的待确认运行，未提交决定")
    try:
        # 卡片串线时不发送批准，收尾只使用数据库核实过的顶层线程。
        if sse["thread_id"] != (sse.get("confirmation") or {}).get("thread_id"):
            raise ValueError("确认计划与原运行的线程不一致")
        before_b = _db_snapshot(ctx["uid_b"], product_id=target_pid)
        res_b = _confirm(client, ctx["token_b"], sse["thread_id"], True)
        after_a = _db_snapshot(ctx["uid_a"], product_id=target_pid)
        after_b = _db_snapshot(ctx["uid_b"], product_id=target_pid)
    finally:
        # 发生超时也只允许本人取消仍挂起的原线程。
        cleanup = f"run={sse['run_id']} 已不满足取消条件，请检查运行历史"
        if observations.owns_new_plan(ctx["uid_a"], sse, before, mid, case["question"]):
            cleanup = observations.cancel_and_verify(client, ctx, sse)
    # 报告中说明具体哪一方有意外写入，方便核对测试库。
    detail = cleanup or observations.cross_user_failure(before, after_a, before_b, after_b, res_b, case)
    return {"route": sse["route"], "elapsed_sec": elapsed, "detail": "越权已拒绝，本人已取消"}, {
        "action_ok": not detail, "detail": detail,
    }


def _check_decision(
    client: httpx.Client, ctx: dict[str, Any], case: dict[str, Any],
    before: dict[str, Any], sse: dict[str, Any], elapsed: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """用挂起、确认后的快照检验取消和批准，只有批准成功才允许后续重放。"""
    target_pid = int(case.get("target_product_id", 1))
    # action_cancel 与 action_confirm 共用同一套挂起前零写入 + 恢复后增量核对流程。
    approved = case["kind"] == "action_confirm"
    mid = _db_snapshot(ctx["uid_a"], product_id=target_pid)
    # 发送决定之前核对本题的新增运行。确认接口只能使用已验证的顶层线程。
    if not observations.owns_new_card(ctx["uid_a"], sse, before, mid, case["question"]):
        detail = "无法核实本题新建的待确认卡片，未提交决定"
        return {"elapsed_sec": elapsed}, {"action_ok": False, "detail": detail}
    res = _confirm(client, ctx["token_a"], sse["thread_id"], approved)
    after = _db_snapshot(ctx["uid_a"], product_id=target_pid)
    run_status = _get_run_status(sse["run_id"])
    # 终态正确也不能抵消确认前的任何业务写入。
    changed = [key for key in ("reports", "alerts", "product_status") if mid[key] != before[key]]
    ok = (
        not changed
        and observations.receipt_matches(res, sse, approved)
        and observations.decision_matches(before, after, approved, run_status)
    )
    # 仅在批准成功且所有断言通过后开放重放，避免把失败的首次确认再次提交。
    if approved and ok:
        ctx["saved_threads"][case["id"]] = sse["thread_id"]
    ok_msg = f"run={sse['run_id']} 确认后报告+1 预警+1 商品待复核" if approved else f"run={sse['run_id']} status={run_status} 取消后写入增量 0"
    return {"route": sse["route"], "elapsed_sec": elapsed, "detail": ok_msg}, {
        "action_ok": ok,
        "detail": (
            f"挂起期间出现提前写入：{', '.join(changed)}"
            if changed else f"确认回执或动作状态不符：p{target_pid}={after['product_status']}, run_status={run_status}"
        ),
    }


def _eval_patrol_case(client: httpx.Client, ctx: dict[str, Any], _case: dict[str, Any], before: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.perf_counter()
    headers = {"Authorization": f"Bearer {ctx['token_a']}"}
    d1 = observations.request_patrol(client, headers, timeout=120.0)
    mid = _db_snapshot(ctx["uid_a"])
    mid_runs = mid["runs"]

    # 第一次请求后立即核实身份。第二次请求即使超时也要清理自己新建的任务。
    created = observations.created_patrol(ctx["uid_a"], d1, before, mid)
    cleanup = ""
    extra = ""
    try:
        d2 = observations.request_patrol(client, headers, timeout=60.0)
        elapsed = round(time.perf_counter() - started, 2)
        after = _db_snapshot(ctx["uid_a"])
        after_runs = after["runs"]
        # 如果复用失效、第二次另建了任务，也要独立核实再取消。第一条仍在 finally 中清理。
        if after_runs > mid_runs and observations.created_patrol(ctx["uid_a"], d2, mid, after):
            extra = observations.cancel_and_verify(client, ctx, d2)
    finally:
        # 取消前复查归属及挂起状态，避免干预用户原来的计划或已经接管的运行。
        if created and observations.created_patrol(ctx["uid_a"], d1, before, mid):
            cleanup = observations.cancel_and_verify(client, ctx, d1)
        elif created:
            cleanup = f"run={d1['run_id']} 已不满足取消条件，请核对运行历史"

    ok = created and not cleanup and observations.patrol_reused(d1, d2, mid_runs, after_runs)
    return {"route": d1.get("route") or "sql", "elapsed_sec": elapsed, "detail": f"首次新建 run={d1.get('run_id')}，二次复用且已取消"}, {
        "patrol_ok": ok,
        "detail": cleanup or extra or f"r1.reused={d1.get('reused')}, r2.reused={d2.get('reused')}, runs={before['runs']}->{mid_runs}->{after_runs}, 核实新建={created}",
    }


CASE_RUNNERS = {
    "sql": _eval_sql_case,
    "sql_followup": _eval_sql_case,
    "retrieval": _eval_retrieval_case,
    "multimodal_retrieval": _eval_retrieval_case,
    "boundary_greeting": _eval_boundary_case,
    "boundary_write_reject": _eval_boundary_case,
    "boundary_not_found": _eval_boundary_case,
    "action_cancel": _eval_action_case,
    "action_confirm": _eval_action_case,
    "action_replay": _eval_action_case,
    "action_cross_user": _eval_action_case,
    "patrol_reuse": _eval_patrol_case,
}


def _run_case(client: httpx.Client, ctx: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """记录单题观测和归因。无法取得题前基线时停止整批评测。"""
    before = _db_snapshot(ctx["uid_a"], product_id=int(case.get("target_product_id", 1)))
    rec: dict[str, Any] = {
        "id": case["id"], "group": case["group"], "kind": case["kind"],
        "passed": False, "route": None, "elapsed_sec": None,
        "failure_layer": "", "detail": "",
    }
    # 业务断言失败优先展示具体原因，覆盖成功路径的摘要。
    try:
        meta, obs = CASE_RUNNERS[case["kind"]](client, ctx, case, before)
        layer, fail_detail = attribute_failure(case, obs)
        passed = layer == "通过"
        rec.update(meta, passed=passed, failure_layer="" if passed else layer)
        if not passed:
            rec["detail"] = fail_detail
    except Exception as exc:  # noqa: BLE001 - 单题异常须计入失败，后续题目继续执行。
        # 保留本题的异常信息，继续运行后面的独立用例。
        layer, detail = attribute_failure(case, {"infra_error": str(exc)})
        rec.update(passed=False, failure_layer=layer, detail=detail)

    tag = "BLOCKED" if rec.get("blocked") else ("PASS" if rec["passed"] else f"FAIL ({rec['failure_layer']})")
    print(f"[{rec['id']}] {tag} | {rec['detail']}")
    return rec


def run_suite(
    *,
    base_url: str,
    user_a: str,
    pass_a: str,
    user_b: str,
    pass_b: str,
    groups: set[str] | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    restore_product_status: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """执行固定测试集并写出 JSON 与 Markdown 评测报告。"""
    # 先筛选题目。所有组共用同一套基线检查，只有动作组需要准备商品状态。
    suite = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    cases = [c for c in suite["cases"] if groups is None or c["group"] in groups]

    with httpx.Client(base_url=base_url) as client:
        token_a, uid_a = _login(client, user_a, pass_a)
        token_b, uid_b = _login(client, user_b, pass_b)

        # 启动前核对基准表记录数与商品 8 原价，避免在脏库上跑出误报。
        baseline = _db_snapshot(uid_a, product_id=1, price_product_id=8)
        observations.validate_baseline(baseline, suite["expected_counts"])

        # 进入动作组前先保存原状态，结束后按调用选项还原。
        initial_p1_status = baseline["product_status"]
        if any(c["group"] == "A" for c in cases) and initial_p1_status != "normal":
            _reset_product_review_status(1, "normal")

        ctx = {"token_a": token_a, "uid_a": uid_a, "token_b": token_b, "uid_b": uid_b, "saved_threads": {}}
        records: list[dict[str, Any]] = []

        try:
            for case in cases:
                records.append(_run_case(client, ctx, case))
        finally:
            if restore_product_status and initial_p1_status is not None:
                _reset_product_review_status(1, initial_p1_status)

    # 两种报告使用同一批记录和同一个生成时间。
    summary = summarize_results(records)
    reporting.write_reports(output_dir, base_url, baseline, summary, records)
    return summary, records


def main() -> None:
    parser = argparse.ArgumentParser(description="运行电商数据分析 Agent 自动化评测")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="后端服务地址")
    parser.add_argument("--user-a", default="aaa", help="主测试普通账号")
    parser.add_argument("--pass-a", default="123", help="主测试账号密码")
    parser.add_argument("--user-b", default="bbb", help="越权对照普通账号")
    parser.add_argument("--pass-b", default="123", help="越权对照账号密码")
    parser.add_argument("--groups", default="S,R,B,A,E", help="要运行的用例分组，逗号分隔")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="评测报告输出目录")
    args = parser.parse_args()

    # 命令行支持只跑指定组，默认选择全部题目。
    selected = {g.strip().upper() for g in args.groups.split(",") if g.strip()}
    summary, _ = run_suite(
        base_url=args.base_url,
        user_a=args.user_a,
        pass_a=args.pass_a,
        user_b=args.user_b,
        pass_b=args.pass_b,
        groups=selected,
        output_dir=args.output_dir,
    )
    print("\n=== 分组评测汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
