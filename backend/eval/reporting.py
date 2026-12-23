"""按题组汇总固定测试集，生成可对照的 Markdown 报告。"""

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from typing import Any


def _latency_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """重放只调用确认接口，不能混入完整对话的端到端耗时。"""
    # 前置题阻塞时没有耗时样本，不能用零秒参与中位数计算。
    latencies = [
        r["elapsed_sec"]
        for r in records
        if r.get("elapsed_sec") is not None and r["kind"] != "action_replay"
    ]
    return {
        "count": len(latencies),
        "median": round(median(latencies), 2) if latencies else None,
        "min": round(min(latencies), 2) if latencies else None,
        "max": round(max(latencies), 2) if latencies else None,
    }


def _retrieval_macro(records: list[dict[str, Any]]) -> dict[str, float | None]:
    """检索精确率与召回率按题平均，空题组与测得零分分别展示。"""
    r_records = [r for r in records if r["group"] == "R"]
    # 异常未产出 metrics 的检索题按 0 计入分母，避免抬高宏平均。
    precisions = [r.get("metrics", {}).get("precision", 0.0) for r in r_records]
    recalls = [r.get("metrics", {}).get("recall", 0.0) for r in r_records]
    return {
        "precision": round(mean(precisions), 4) if precisions else None,
        "recall": round(mean(recalls), 4) if recalls else None,
    }


def _answer_check(records: list[dict[str, Any]]) -> dict[str, Any]:
    """回答通过率只统计实际检查过回答的题目。"""
    answer_checked = [r for r in records if r.get("answer_ok") is not None]
    answer_passed = sum(1 for r in answer_checked if r["answer_ok"])
    return {
        "passed": answer_passed,
        "total": len(answer_checked),
        "rate": round(answer_passed / len(answer_checked), 4) if answer_checked else None,
    }


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """按组（S/R/B/A/E）汇总通过率、检索宏平均指标、耗时与分层归因计数。"""
    # 组内按全部题目计分，保留未运行组的空比率。
    def _group_rate(group: str) -> dict[str, Any]:
        subset = [r for r in records if r["group"] == group]
        passed = sum(1 for r in subset if r["passed"])
        return {
            "passed": passed,
            "total": len(subset),
            "rate": round(passed / len(subset), 4) if subset else None,
        }

    # 统计首个失败层，未通过的前置依赖也计入分组总数。
    failure_layers = Counter(
        r["failure_layer"] for r in records if not r["passed"] and r.get("failure_layer")
    )

    return {
        "total_cases": len(records),
        "total_passed": sum(1 for r in records if r["passed"]),
        # 各组独立计算通过率，不能用全套题数作为分母。
        "groups": {
            "S_sql": _group_rate("S"),
            "R_retrieval": _group_rate("R"),
            "B_boundary": _group_rate("B"),
            "A_action_auth": _group_rate("A"),
            "E_extension": _group_rate("E"),
        },
        "retrieval_macro": _retrieval_macro(records),
        "answer_check": _answer_check(records),
        "latency_sec": _latency_stats(records),
        "failure_layers": dict(failure_layers),
    }


def _percentage(rate: float | None) -> str:
    """没有可用样本时显示短横线，不能与真实零分混淆。"""
    return "-" if rate is None else f"{rate * 100:.1f}%"


def render_markdown_report(
    summary: dict[str, Any], records: list[dict[str, Any]], meta: dict[str, Any]
) -> str:
    """生成可直接查阅或对照的 Markdown 自动化评测报告。"""
    # 先列出基准数据，便于比较不同批次的结果。
    lines = [
        "# 电商数据分析 Agent 自动化评测报告",
        "",
        f"- 生成时间：{meta['generated_at']}",
        f"- 服务地址：{meta['base_url']}",
        f"- 基准数据：商品 {meta['baseline']['products']} / 订单 {meta['baseline']['orders']} / 评价 {meta['baseline']['reviews']}",
        f"- 总通过：{summary['total_passed']} / {summary['total_cases']}",
        "",
        # 分组比率和逐题结论使用相同的通过数。
        "## 分组指标汇总",
        "",
        "| 指标分组 | 通过 / 总数 | 比率 |",
        "| --- | --- | --- |",
    ]
    # 按固定题组顺序展示，未运行的组用短横线表示。
    labels = [
        ("S_sql", "S 组：SQL 数值查询"),
        ("R_retrieval", "R 组：语义评价检索"),
        ("B_boundary", "B 组：输入与只读边界"),
        ("A_action_auth", "A 组：受控动作与权限"),
        ("E_extension", "E 组：多模态与巡检扩展"),
    ]
    for key, label in labels:
        item = summary["groups"][key]
        rate_text = _percentage(item['rate'])
        lines.append(f"| {label} | {item['passed']} / {item['total']} | {rate_text} |")

    # 检索质量只取 R 组，耗时则汇总所有参与计时的用例。
    rm = summary["retrieval_macro"]
    p_text = _percentage(rm['precision'])
    r_text = _percentage(rm['recall'])
    lines.extend([
        "",
        f"- R 组最终证据宏平均精确率：**{p_text}**，宏平均召回率：**{r_text}**",
        f"- 端到端耗时中位数：**{summary['latency_sec']['median']} s**（最小 {summary['latency_sec']['min']} s，最大 {summary['latency_sec']['max']} s）",
        "",
        # 逐题明细保留路由和耗时，便于从汇总指标回查具体请求。
        "## 逐题明细与分层归因",
        "",
        "| 用例 | 分组 | 结果 | 路由 | 耗时(s) | 归因层 | 说明 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    # 前置依赖未通过的题目单独标为 BLOCKED，避免误认为已经重放。
    for rec in records:
        status = "BLOCKED" if rec.get("blocked") else ("PASS" if rec["passed"] else "FAIL")
        lines.append(
            f"| {rec['id']} | {rec['group']} | {status} | {rec.get('route') or '-'} | "
            f"{rec.get('elapsed_sec') if rec.get('elapsed_sec') is not None else '-'} | "
            f"{rec.get('failure_layer') or '通过'} | {rec.get('detail') or '-'} |"
        )
    return "\n".join(lines) + "\n"



def write_reports(
    output_dir: Path, base_url: str, baseline: dict[str, Any],
    summary: dict[str, Any], records: list[dict[str, Any]],
) -> None:
    """用同一批记录和生成时间输出 JSON 与 Markdown。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "base_url": base_url,
        "baseline": baseline,
    }
    # JSON 保留原始分项指标，Markdown 按相同记录展示归因。
    (output_dir / "latest.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "latest.md").write_text(render_markdown_report(summary, records, meta), encoding="utf-8")
