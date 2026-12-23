from typing import Any, Literal, TypedDict

from app.schemas.chat import ChatMessage

AnalysisAction = Literal["sql", "semantic_product", "semantic_review", "clarify"]


class QueryResult(TypedDict):
    """供调用方展示的表格数据。"""

    sql: str  # 实际执行的查询语句，纯语义检索时为空
    columns: list[str]  # 按展示顺序排列的列名
    rows: list[dict[str, Any]]  # 本轮查询返回的明细或聚合结果
    truncated: bool  # 结果是否可能因行数上限被截断


class AgentState(TypedDict, total=False):
    """声明一轮查询与动作决策中由各节点逐步补齐的状态字典。"""

    # 进入图之前提供；user_id 用于归属校验，thread_id 与 run_id 用于生成动作幂等键和追溯运行记录。
    question: str
    history: list[ChatMessage]  # 用于理解追问的历史消息
    user_id: int  # 发起本轮查询的登录用户 ID
    thread_id: str  # 关联检查点和确认请求的线程 ID
    run_id: int | None  # 本轮运行 ID，创建失败时可能为空

    # 问题理解节点写入动作；需要查询时还会更新 question。
    action: AnalysisAction
    sales: dict[str, Any] | None  # 通过校验的订单实付查询参数
    grouped_sales: bool  # 仅在明确分组时允许金额按维度聚合
    review_detail: bool  # 本轮是否需要逐条核实评价
    needs_review_supplement: bool  # 是否需要在 SQL 结果基础上补查评价
    sql_question: str  # 交给结构化查询的子问题
    supplement_question: str  # 在命中商品范围内补查评价的检索问题

    # 查询节点写入，结果整理节点读取。
    sql: str
    rows: list[dict[str, Any]]  # 本轮查询返回的明细或聚合结果
    truncated: bool  # 结果是否可能因行数上限被截断

    sql_reviews: list[dict[str, Any]]  # 按可信评价 ID 回查的原始评价
    target_product_ids: list[int]  # 限定补查范围的商品 ID 列表
    semantic_rows: list[dict[str, Any]]  # 相关性核对后保留的语义候选

    # 按评价 ID 去重、带来源标记的评价证据列表。
    evidence: list[dict[str, Any]]

    # 结果整理节点写入，调用方读取。
    result: QueryResult

    # 澄清时保存补充提示，查询结束时保存结果摘要。
    summary: str

    # 报告决策阶段写入：动作计划、人工确认结果、实际执行记录与阶段提示。
    plan: dict[str, Any]
    human_approved: bool  # 确认闸门是否放行，低风险自动放行
    actions_executed: list[dict[str, Any]]  # 本轮已执行动作及对应记录标识
    status_message: str  # 当前节点向页面展示的处理进度
