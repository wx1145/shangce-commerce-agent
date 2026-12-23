"""电商商品、订单、评价分页查询与详情聚合服务。"""

from decimal import Decimal
from typing import Any

from sqlalchemy import case, func, or_, select
from sqlalchemy.orm import Session

from app.common.exceptions import BusinessException
from app.common.response import PageResponse
from app.models.alert_notification import AlertNotification
from app.models.diagnosis_report import DiagnosisReport
from app.models.order import Order
from app.models.product import Product
from app.models.review import Review
from app.schemas.ecommerce import (
    OrderDetail,
    OrderItem,
    ProductAlertItem,
    ProductDetail,
    ProductItem,
    ProductOrderSummary,
    ProductReportItem,
    ProductReviewSummary,
    RatingBucket,
    ReviewItem,
)


def _model_with_product_name(
    schema: type[OrderItem] | type[ReviewItem],
    record: Order | Review,
    product_name: str | None,
) -> Any:
    """从 ORM 行与外连接商品名构造响应模型，不向 ORM 实例挂载临时属性。"""
    values = {
        column.name: getattr(record, column.name)
        for column in record.__table__.columns
    }
    values["product_name"] = product_name or ""
    return schema.model_validate(values)


def list_products(
    db: Session, page: int, page_size: int, keywords: str | None = None
) -> PageResponse:
    """分页查询商品列表。"""
    query = db.query(Product)
    keyword = (keywords or "").strip()
    if keyword:
        like = f"%{keyword}%"
        query = query.filter(
            or_(Product.name.ilike(like), Product.category.ilike(like))
        )
    # 按名称和分类筛选后统计总数，再截取当前页。
    total = query.count()
    rows = (
        query.order_by(Product.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return PageResponse(
        list=[ProductItem.model_validate(row) for row in rows], total=total
    )


def list_orders(
    db: Session, page: int, page_size: int, keywords: str | None = None
) -> PageResponse:
    """分页查询订单列表。"""
    query = db.query(Order, Product.name.label("product_name")).outerjoin(
        Product, Order.product_id == Product.id
    )
    keyword = (keywords or "").strip()
    # 订单号、买家和商品名任一命中即可。
    if keyword:
        like = f"%{keyword}%"
        query = query.filter(
            or_(
                Order.order_no.ilike(like),
                Order.buyer_name.ilike(like),
                Product.name.ilike(like),
            )
        )
    # 总数不受分页限制，列表按最新订单优先。
    total = query.count()
    rows = (
        query.order_by(Order.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return PageResponse(
        # 补齐商品名后再返回订单列表。
        list=[
            _model_with_product_name(OrderItem, order, product_name)
            for order, product_name in rows
        ],
        total=total,
    )


def list_reviews(
    db: Session, page: int, page_size: int, keywords: str | None = None
) -> PageResponse:
    """分页查询评价列表。"""
    query = db.query(Review, Product.name.label("product_name")).outerjoin(
        Product, Review.product_id == Product.id
    )
    keyword = (keywords or "").strip()
    if keyword:
        like = f"%{keyword}%"
        query = query.filter(or_(Review.content.ilike(like), Product.name.ilike(like)))
    # 分页前完成评价正文和商品名称筛选。
    total = query.count()
    rows = (
        query.order_by(Review.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return PageResponse(
        # 补齐商品名后再返回评价列表。
        list=[
            _model_with_product_name(ReviewItem, review, product_name)
            for review, product_name in rows
        ],
        total=total,
    )


def _review_summary(db: Session, product_id: int) -> ProductReviewSummary:
    """按星级汇总全部评价，用同一份统计生成均分和低分条数。"""
    rating_rows = db.execute(
        select(Review.rating, func.count(Review.id))
        .where(Review.product_id == product_id)
        .group_by(Review.rating)
    ).all()
    counts = {int(star): int(cnt) for star, cnt in rating_rows}
    total_reviews = sum(counts.values())
    # 按各星级条数加权，没有评价时避免除零。
    avg_rating = (
        round(sum(star * cnt for star, cnt in counts.items()) / total_reviews, 2)
        if total_reviews
        else 0.0
    )
    # 星级分布固定为五档，即使没有评价也保留零值。
    return ProductReviewSummary(
        review_count=total_reviews,
        avg_rating=avg_rating,
        bad_count=sum(cnt for star, cnt in counts.items() if star <= 2),
        rating_distribution=[
            RatingBucket(rating=star, count=counts.get(star, 0))
            for star in range(1, 6)
        ],
    )


def _order_summary(db: Session, product_id: int) -> ProductOrderSummary:
    """统计所有订单的笔数与时间，仅在求和时排除取消订单。"""
    order_count, total_amount, last_order_time = db.execute(
        select(
            func.count(Order.id),
            func.sum(case((Order.status != "cancelled", Order.amount), else_=0)),
            func.max(Order.create_time),
        ).where(Order.product_id == product_id)
    ).one()
    # 没有订单时合计为零，最近下单时间保留为空。
    return ProductOrderSummary(
        order_count=int(order_count or 0),
        total_amount=Decimal(total_amount or 0),
        last_order_time=last_order_time,
    )


def _recent_diagnoses(
    db: Session, product_id: int, user_id: int,
) -> tuple[list[ProductReportItem], list[ProductAlertItem]]:
    """只返回本人的最近三份报告和三条预警。"""
    reports = db.scalars(
        select(DiagnosisReport)
        .where(
            DiagnosisReport.product_id == product_id,
            DiagnosisReport.created_by == user_id,
        )
        .order_by(DiagnosisReport.create_time.desc(), DiagnosisReport.id.desc())
        .limit(3)
    ).all()
    # 预警也须同时匹配商品和当前登录用户。
    alerts = db.scalars(
        select(AlertNotification)
        .where(
            AlertNotification.product_id == product_id,
            AlertNotification.created_by == user_id,
        )
        .order_by(AlertNotification.create_time.desc(), AlertNotification.id.desc())
        .limit(3)
    ).all()

    # 详情只展示响应模型声明的字段。
    return (
        [ProductReportItem.model_validate(row) for row in reports],
        [ProductAlertItem.model_validate(row) for row in alerts],
    )


def get_product_detail(db: Session, product_id: int, user_id: int) -> ProductDetail:
    """查询单个商品的完整概览；报告与预警严格按当前登录用户归属隔离。"""
    product = db.get(Product, product_id)
    if product is None:
        raise BusinessException("商品不存在", code=404)

    review_summary = _review_summary(db, product_id)
    # 汇总使用全部评价，展示区只取最近五条。
    recent_reviews = db.scalars(
        select(Review)
        .where(Review.product_id == product_id)
        .order_by(Review.create_time.desc(), Review.id.desc())
        .limit(5)
    ).all()

    order_summary = _order_summary(db, product_id)
    # 最近订单保留已取消的记录，便于核对订单状态。
    recent_orders = db.scalars(
        select(Order)
        .where(Order.product_id == product_id)
        .order_by(Order.create_time.desc(), Order.id.desc())
        .limit(3)
    ).all()

    reports, alerts = _recent_diagnoses(db, product_id, user_id)

    # 评价和订单列表补齐商品名称，汇总保留完整统计范围。
    return ProductDetail(
        product=ProductItem.model_validate(product),
        review_summary=review_summary,
        recent_reviews=[
            _model_with_product_name(ReviewItem, row, product.name)
            for row in recent_reviews
        ],
        # 订单汇总与列表共用同一商品范围。
        order_summary=order_summary,
        recent_orders=[
            _model_with_product_name(OrderItem, row, product.name)
            for row in recent_orders
        ],
        reports=reports,
        alerts=alerts,
    )


def get_order_detail(db: Session, order_id: int) -> OrderDetail:
    """查询单笔订单详情及其关联最新评价；无关联评价时明确返回 None。"""
    row = db.execute(
        select(Order, Product.name.label("product_name"))
        .outerjoin(Product, Order.product_id == Product.id)
        .where(Order.id == order_id)
    ).first()
    if row is None:
        raise BusinessException("订单不存在", code=404)

    order, product_name = row
    # 一笔订单可能有多条评价，详情只取编号最新的一条。
    review = db.scalar(
        select(Review)
        .where(Review.order_id == order_id)
        .order_by(Review.id.desc())
        .limit(1)
    )
    # 没有关联评价时保留空值，供页面区分未评价订单。
    return OrderDetail(
        order=_model_with_product_name(OrderItem, order, product_name),
        review=(
            _model_with_product_name(ReviewItem, review, product_name)
            if review is not None
            else None
        ),
    )
