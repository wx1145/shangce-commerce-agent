from datetime import date
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator


class ChatMessage(BaseModel):
    """前端提交的一条历史消息。"""

    role: Literal["user", "assistant"] = Field(description="消息来源")
    content: str = Field(max_length=2000, description="历史文本")


class ChatRequest(BaseModel):
    """当前问题与近期历史消息。"""

    question: str = Field(min_length=1, max_length=1000, description="用户问题")
    history: list[ChatMessage] = Field(
        default_factory=list, max_length=10, description="最近对话"
    )


class ConfirmRequest(BaseModel):
    """人工确认或取消待执行动作的请求体。"""

    # 校验 32 位小写十六进制格式；线程是否存在与归属由确认服务核对。
    thread_id: str = Field(pattern="^[0-9a-f]{32}$", description="待恢复的图线程 ID")
    approved: StrictBool = Field(description="是否批准执行整组动作")


class SalesQuery(BaseModel):
    """单次订单实付合计。模型必须显式交代范围，不能省略筛选字段。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    metric: Literal["sales_amount"]  # 订单实付合计
    product_id: int | None = Field(strict=True, gt=0)  # 按商品主键限定范围
    product_name: str | None = Field(min_length=1, max_length=100)  # 按商品全名精确匹配
    start_date: date | None  # 下单日下界，含当天
    end_date: date | None  # 下单日上界，不含当天
    order_status: Literal["paid", "shipped", "completed", "cancelled", "all"] | None  # 空值排除取消单，all 包含所有状态
    include_order_count: StrictBool = False  # 是否同时返回订单笔数

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def check_date(cls, value):
        """只接收日历日期，避免数字被解读成时间戳。"""
        if value is None or type(value) is date:
            return value
        if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
            raise ValueError("日期必须使用 YYYY-MM-DD")
        return value

    @model_validator(mode="after")
    def check_range(self) -> Self:
        """拒绝互斥的商品条件和无效的日期区间。"""
        if self.product_id is not None and self.product_name is not None:
            raise ValueError("请用商品 ID 或商品名指定一种范围")
        if self.start_date and self.end_date and self.start_date >= self.end_date:
            raise ValueError("结束日期必须晚于开始日期")
        return self


class QuestionDecision(BaseModel):
    """可查询的问题或需要用户补充的信息。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: Literal[
        "sql", "semantic_product", "semantic_review", "clarify"
    ] = Field(description="查询方式或澄清")
    text: str = Field(min_length=1, description="完整问题或澄清提示")
    needs_review_supplement: bool = Field(
        default=False, strict=True, description="是否需要按同款商品补充检索评价"
    )
    sales: SalesQuery | None = None  # 仅单次实付合计需要
    grouped_sales: StrictBool = False  # 是否明确要求分组汇总订单实付
    review_detail: StrictBool = False  # 是否要求逐条评价证据
    sql_question: str = ""  # 交给结构化查询的子问题
    supplement_question: str = ""  # 在命中商品范围内补查评价的检索问题
