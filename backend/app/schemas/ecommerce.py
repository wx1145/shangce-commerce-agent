"""电商商品、订单、评价列表与详情相关的响应模型。"""

from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, field_serializer


class ProductItem(BaseModel):
    """商品只读模型。"""

    id: int  # 商品 ID
    name: str  # 商品名称
    category: str  # 商品分类
    description: str  # 商品详情描述
    price: Decimal  # 商品单价，单位为元
    stock: int  # 当前库存数量
    shelf_status: str  # 商品上下架状态
    review_status: str  # 商品是否待人工复核
    create_time: datetime | None = None  # 记录创建时间

    model_config = ConfigDict(from_attributes=True)

    @field_serializer("price")
    def _price_to_float(self, v: Decimal) -> float:
        return float(v)

    @field_serializer("create_time")
    def _create_time(self, v: datetime | None) -> str | None:
        return v.strftime("%Y-%m-%d %H:%M:%S") if v else None


class OrderItem(BaseModel):
    """订单只读模型。"""

    id: int  # 订单 ID
    order_no: str  # 业务订单号，区别于订单 ID
    product_id: int  # 关联商品 ID
    product_name: str  # 关联商品名称
    buyer_name: str  # 下单买家姓名
    quantity: int  # 该订单购买件数
    amount: Decimal  # 该笔订单实付金额，单位为元
    status: str  # 订单当前的业务状态
    create_time: datetime | None = None  # 记录创建时间

    model_config = ConfigDict(from_attributes=True)

    @field_serializer("amount")
    def _amount_to_float(self, v: Decimal) -> float:
        return float(v)

    @field_serializer("create_time")
    def _create_time(self, v: datetime | None) -> str | None:
        return v.strftime("%Y-%m-%d %H:%M:%S") if v else None


class ReviewItem(BaseModel):
    """评价只读模型。"""

    id: int  # 评价 ID
    product_id: int  # 关联商品 ID
    product_name: str  # 关联商品名称
    order_id: int | None = None  # 关联订单 ID，未关联时为空
    rating: int  # 评价星级，取值为 1～5
    content: str  # 买家评价正文
    img: str | None = None  # 买家晒图路径，无图时为空
    create_time: datetime | None = None  # 记录创建时间

    model_config = ConfigDict(from_attributes=True)

    @field_serializer("create_time")
    def _create_time(self, v: datetime | None) -> str | None:
        return v.strftime("%Y-%m-%d %H:%M:%S") if v else None


class RatingBucket(BaseModel):
    """单个评分星级的评价条数统计。"""

    rating: int  # 评价星级，取值为 1～5
    count: int  # 当前星级的评价条数


class ProductReviewSummary(BaseModel):
    """商品评价汇总信息。"""

    review_count: int  # 该商品评价总数
    avg_rating: float  # 平均星级，无评价时为零
    bad_count: int  # 评分不超过两星的评价条数
    rating_distribution: list[RatingBucket]  # 按一至五星依次排列的评价数


class ProductOrderSummary(BaseModel):
    """商品订单汇总信息（成交额不含已取消订单）。"""

    order_count: int  # 全部订单笔数，包含已取消订单
    total_amount: Decimal  # 排除已取消订单的实付合计，单位为元
    last_order_time: datetime | None = None  # 最近一次下单时间，无订单时为空

    @field_serializer("total_amount")
    def _amount_to_float(self, v: Decimal) -> float:
        return float(v)

    @field_serializer("last_order_time")
    def _last_order_time(self, v: datetime | None) -> str | None:
        return v.strftime("%Y-%m-%d %H:%M:%S") if v else None


class ProductReportItem(BaseModel):
    """商品详情中展示的本人诊断报告精简模型。"""

    id: int  # 诊断报告 ID
    question: str  # 生成报告时的用户问题
    summary: str  # 报告中的诊断摘要
    route: str | None = None  # 生成报告所用的查询路线
    risk_level: str  # 本次动作计划的风险等级
    evidence_count: int  # 本轮用于诊断的评价条数
    product_id: int | None = None  # 关联商品 ID
    create_time: datetime | None = None  # 记录创建时间

    model_config = ConfigDict(from_attributes=True)

    @field_serializer("create_time")
    def _create_time(self, v: datetime | None) -> str | None:
        return v.strftime("%Y-%m-%d %H:%M:%S") if v else None


class ProductAlertItem(BaseModel):
    """商品详情中展示的本人预警通知精简模型。"""

    id: int  # 预警 ID
    title: str  # 预警标题
    content: str  # 预警正文
    level: str  # 预警严重程度
    product_id: int | None = None  # 关联商品 ID
    is_read: int  # 当前用户是否已读
    create_time: datetime | None = None  # 记录创建时间

    model_config = ConfigDict(from_attributes=True)

    @field_serializer("create_time")
    def _create_time(self, v: datetime | None) -> str | None:
        return v.strftime("%Y-%m-%d %H:%M:%S") if v else None


class ProductDetail(BaseModel):
    """商品详情响应：含共享商品/订单/评价数据与当前用户本人关联的报告和预警。"""

    product: ProductItem  # 当前商品的基本信息
    review_summary: ProductReviewSummary  # 评价总数、均分和星级分布
    recent_reviews: list[ReviewItem]  # 最近五条商品评价
    order_summary: ProductOrderSummary  # 商品订单数量、实付合计及最近下单时间
    recent_orders: list[OrderItem]  # 最近三笔订单
    reports: list[ProductReportItem]  # 本人针对该商品生成的最近三份报告
    alerts: list[ProductAlertItem]  # 本人收到的该商品最近三条预警


class OrderDetail(BaseModel):
    """订单详情响应：无关联评价时 review 为 None。"""

    order: OrderItem  # 当前订单及关联商品名称
    review: ReviewItem | None = None  # 该订单关联的最新评价，未评价时为空
