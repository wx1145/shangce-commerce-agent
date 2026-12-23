"""查询结果与回答中的数字核对，包含 S06 的订单范围、聚合表达式与单位。"""

import re
from decimal import Decimal, InvalidOperation
from typing import Any

from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError

# 正负号属于数字。千分位与小数也必须一次匹配，不能拆成多个答案。
ANSWER_NUMBER_PATTERN = re.compile(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?")


def normalize_answer_numbers(answer: str) -> str:
    """去掉行首列表标记，保留金额自身的符号，包括写在货币符号前的负号。"""
    answer = re.sub(r"(?m)^[ \t]*[-+*][ \t]+", "", answer)
    answer = answer.replace("*", "").replace('`', "").replace("−", "-").replace("－", "-")
    # 将 -￥39.90 和 ￥-39.90 统一为同一格式，避免被当作正数。
    return re.sub(r"([+-])[ \t]*(人民币|[¥￥]|CNY|RMB)?[ \t]*(?=\d)", r"\2\1", answer, flags=re.I)


def _to_decimal(value: object) -> Decimal | None:
    """将常见数值或数字文本转为 Decimal；布尔值返回 None 防止被当作 0/1。"""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (int, float)):
        return Decimal(str(value))
    # 千分位分隔符不影响金额，无法解析的文本不参与数值比较。
    if isinstance(value, str):
        try:
            return Decimal(value.strip().replace(",", ""))
        except InvalidOperation:
            return None
    return None


def match_expected_values(rows: list[dict[str, Any]], expected_values: list[str]) -> bool:
    """按数值等价（忽略尾随 0，如 39.9 与 39.90）核对 SQL 返回行是否包含全部预期数值。"""
    if not rows:
        return False
    remaining = [
        dec for row in rows for val in row.values()
        if (dec := _to_decimal(val)) is not None
    ]
    # 每次匹配都消耗一个返回值，避免一列同时满足两个相同的期望。
    for target_raw in expected_values:
        target = _to_decimal(target_raw)
        if target is None:
            return False
        matched = next((i for i, val in enumerate(remaining) if val == target), None)
        if matched is None:
            return False
        remaining.pop(matched)
    return True


def matches_store_sum(sql: str, column: str = "") -> bool:
    """全店实付只接受订单表的直接求和与可核对的状态筛选，不用数值巧合代替口径。"""
    try:
        query = parse_one(sql, read="mysql")
    except SqlglotError:
        return False
    if not isinstance(query, exp.Select) or len(query.expressions) != 1:
        return False
    tables = list(query.find_all(exp.Table))
    # 排除会改变计数范围的分组、关联、子查询和额外筛选。
    if len(tables) != 1 or tables[0].name.lower() != "orders" or query.find(exp.Group, exp.Having, exp.Subquery):
        return False
    # SQL 别名和最终表头都不能把金额标成其他指标。
    projection = query.expressions[0]
    if not all(_valid_metric_label(name.casefold(), "paid_amount") for name in (projection.alias, column)):
        return False
    expr = projection.unalias()
    if _aggregate_metric(expr, {tables[0].alias_or_name.lower()}) != "paid_amount":
        return False
    where = query.args.get("where")
    if where is None:
        return False
    return _non_cancelled(where.this.unnest())


def _non_cancelled(predicate: exp.Expression) -> bool:
    """识别排除取消单和枚举全部有效状态两种写法。"""
    negative = isinstance(predicate, exp.Not)
    expr = predicate.this.unnest() if negative else predicate
    # IN 应枚举所有有效状态，NOT IN 只能排除取消单。
    if isinstance(expr, exp.In):
        field = expr.this
        values = {v.this for v in expr.expressions if isinstance(v, exp.Literal) and v.is_string}
        wanted = {"cancelled"} if negative else {"paid", "shipped", "completed"}
        return (isinstance(field, exp.Column) and field.name.lower() == "status"
                and values == wanted and len(values) == len(expr.expressions))
    # status <> 'cancelled' 与 NOT(status = 'cancelled') 等价。
    if not isinstance(expr, exp.EQ if negative else exp.NEQ):
        return False
    field, value = expr.left.unnest(), expr.right.unnest()
    if isinstance(field, exp.Literal):
        field, value = value, field
    return (isinstance(field, exp.Column) and field.name.lower() == "status"
            and isinstance(value, exp.Literal) and value.is_string and value.this == "cancelled")


def _store_scope_conflict(text: str) -> bool:
    """独立核对回答中提及的订单状态。明确排除取消单时允许中英文状态名。"""
    text = re.sub(r"""[\s*'\x22“”「」]""", "", text.casefold())
    # 区分操作进度与订单状态，沿用笔数和实付联合评测的判断。
    text = re.sub(r"已完成(?=查询|统计|汇总|计算|分析|检索)", "", text)
    # 将中英文状态统一后，再区分排除条件与单独限定状态。
    text = re.sub(r"(?:订单)?状态(?:为|是|=|[:：])?", "", text)
    text = re.sub(r"(?:已)?取消|cancelled|canceled", "取消", text)
    cancelled = r"取消的?(?:订单|单)?"
    exclude = r"(?:(?:不|未)(?:包含|包括|含|计入?|统计|算)|(?<![不未])(?:排除|去掉|剔除|扣除)|非|未)"
    text = re.sub(rf"{cancelled}(?:均|都)?(?:不计入|未计入|不参与统计|已排除|已剔除)", "", text)
    text = re.sub(rf"除(?:了)?{cancelled}(?:以)?外|{exclude}{cancelled}", "", text)
    # 无法确定是否涵盖全部有效状态的声明交给人工复核。
    return bool(re.search(r"取消|paid|completed|shipped|已(?:完成|支付|付款|发货)", text))


def matches_amount_answer(answer: str, expected: str) -> bool:
    """检查单一人民币金额，允许附带整数订单笔数。"""
    text = normalize_answer_numbers(answer)
    text = re.sub(r"(?<=\d)\s*元?\s*[（(]\s*(人民币|CNY|RMB|元)\s*[）)]", "元", text, flags=re.I)
    if _store_scope_conflict(text) or re.search(r"负(?:数|的)?\s*[¥￥]?\s*\d", text):
        return False
    if re.search(r"[$€£]|USD|美元|美金|港币|欧元|港元|日元|英镑", text, re.I):
        return False
    amounts = set()
    for match in ANSWER_NUMBER_PATTERN.finditer(text):
        before, after = text[:match.start()].rstrip(), text[match.end():].lstrip()
        # 明确标记为笔数的整数不用作金额。
        if after.startswith(("笔", "单")) and match.group().replace(",", "").isdigit():
            continue
        if re.search(r"(?:订单数|笔数|件数|销量|数量|库存)[为是:：\s]*$", before):
            return False
        # 只接受元、人民币、无单位的独立数字，未知单位不猜测汇率或倍率。
        if not re.match(r"(?:元|人民币|CNY|RMB)?(?:$|[\s。,，；;！!？?、|）)])", after, re.I):
            return False
        amounts.add(_to_decimal(match.group()))
    return amounts == {_to_decimal(expected)}


def matches_product_answer(answer: str, metric: str, expected: str) -> bool:
    """洗衣液问答只需一个价格或评价条数，商品规格、编号不属于答案。"""
    text = normalize_answer_numbers(answer)
    # 先去掉商品信息，再要求余下的数字都与答案一致，避免拿旧价抵消错误的现价。
    text = re.sub(r"\d+(?:\.\d+)?\s*(?:m?l(?![a-z])|毫升|升)", "", text, flags=re.I)
    text = re.sub(r"(?:商品)?(?:ID|编号)\s*[:：]?\s*\d+", "", text, flags=re.I)
    # 回答有时会补充库存。只排除有明确库存标签的数量，保留其他报价和评价数。
    text = re.sub(
        r"库存(?:量)?\s*(?:为|有|剩余|[:：|])?\s*\d+(?:,\d{3})*\s*(?:件|瓶|个|包|箱|(?=[^\w.]|$))",
        "", text,
    )
    if metric == "price":
        wrong_unit = r"\d\s*(?:条|笔|万元|美元|欧元|港币)|[$€£]"
    elif metric == "review_count":
        wrong_unit = r"\d\s*(?:元|笔|万|分)|[¥￥$€£]|人民币|CNY|RMB"
    else:
        raise ValueError(f"未知的商品指标：{metric}")
    # 允许只返回数字，若给出单位则不能与题意冲突。
    values = {_to_decimal(raw) for raw in ANSWER_NUMBER_PATTERN.findall(text)}
    return values == {_to_decimal(expected)} and not re.search(wrong_unit, text, re.I)


def _counts_orders(expr: exp.Count, order_tables: set[str]) -> bool:
    """按非空列计数等于统计行数，去重计数则要求列值唯一。"""
    target = expr.this
    if isinstance(target, exp.Star) or (isinstance(target, exp.Literal) and target.is_int and target.this == "1"):
        return True
    # 课程 orders 表中这些列都声明为 NOT NULL，普通 COUNT 不会因空值少计订单。
    columns = {
        "id", "order_no", "product_id", "buyer_name", "quantity",
        "amount", "status", "create_time", "update_time",
    }
    # 去重时仅主键和唯一订单号能保证同款、同额的两笔订单仍计为两笔。
    if isinstance(target, exp.Distinct):
        columns = {"id", "order_no"}
        if len(target.expressions) != 1:
            return False
        target = target.expressions[0]
    return (
        isinstance(target, exp.Column) and target.name.casefold() in columns
        and (not target.table or target.table.casefold() in order_tables)
    )


def _aggregate_metric(expr: exp.Expression, order_tables: set[str]) -> str | None:
    """剥开金额格式化表达式，识别订单计数和实付合计。"""
    # 金额常用 ROUND 或 COALESCE 处理小数位和空值，按内部聚合判断。
    while isinstance(expr, (exp.Round, exp.Coalesce, exp.Paren)):
        expr = expr.this
    if isinstance(expr, exp.Count) and _counts_orders(expr, order_tables):
        return "order_count"
    if isinstance(expr, exp.Sum) and isinstance(expr.this, exp.Column) and expr.this.name.casefold() == "amount":
        return "paid_amount"
    return None


def _paid_orders_only(query: exp.Expression) -> bool:
    """S06 只统计 orders 全表中状态为 paid 的订单，单笔数字相同不能替代过滤条件。"""
    where = query.args.get("where")
    if where is None or query.find(exp.Subquery, exp.CTE, exp.Having):
        return False

    # 按已经固定的状态分组不改变统计粒度，按商品等其他列分组则不再是全量汇总。
    group = query.args.get("group")
    if group and [column.name.casefold() for column in group.expressions] != ["status"]:
        return False

    return _matches_paid_status(where.this.unnest())


def _matches_paid_status(predicate: exp.Expression) -> bool:
    """等号两侧可以互换，单值 IN 与等号等价，额外筛选条件不计通过。"""
    if isinstance(predicate, exp.EQ):
        field, value = predicate.left.unnest(), predicate.right.unnest()
        if isinstance(field, exp.Literal):
            field, value = value, field
    elif isinstance(predicate, exp.In) and len(predicate.expressions) == 1:
        field, value = predicate.this, predicate.expressions[0]
    else:
        return False
    # 订单状态必须直接和目标字符串比较。
    return (
        isinstance(field, exp.Column) and field.name.casefold() == "status"
        and isinstance(value, exp.Literal) and value.is_string and value.this == "paid"
    )


def _order_projections(sql: str) -> dict[str, str]:
    """从订单查询的最终投影识别聚合指标，无法解析时不猜测列含义。"""
    # 从实际投影表达式识别自定义别名，不能按返回列的先后顺序猜指标。
    projections: dict[str, str] = {}
    try:
        query = parse_one(sql, read="mysql")
    except SqlglotError:
        return {}
    if not isinstance(query, exp.Select) or not _paid_orders_only(query):
        return {}
    # 限定单表聚合，关联查询可能重复计入同一笔订单。
    tables = list(query.find_all(exp.Table))
    if len(tables) != 1 or tables[0].name.casefold() != "orders":
        return {}
    order_tables = {tables[0].alias_or_name.casefold()}
    # 用最终投影名关联结果行，保留别名并忽略大小写。
    for column in query.selects:
        name = (column.alias or column.sql(dialect="mysql")).casefold()
        metric = _aggregate_metric(column.unalias(), order_tables)
        # 错误标签即使出现在额外的非目标列也应拒绝，禁止同名覆盖。
        if name in projections or not _valid_metric_label(name, metric):
            return {}
        if metric:
            projections[name] = metric
    return projections


def _order_label(name: str) -> str | None:
    """识别常用笔数和金额别名，检查与实际表达式的冲突。"""
    key = re.sub(r"[\s_]|[(（](?:元|笔)[)）]", "", name.casefold())
    if key in {
        "count(*)", "count", "cnt", "ordercount", "ordercnt", "paidordercount",
        "totalorders", "orders", "笔数", "总笔数",
    } or key.endswith(("订单数", "订单笔数", "订单总数", "订单数量", "订单量", "订单数目")):
        return "order_count"
    # 金额别名允许带单位，不能与笔数列共用标签。
    if key in {
        "sum(amount)", "amount", "revenue", "paidamount", "totalamount", "amountsum",
        "totalpaid", "totalpaidamount",
    } or key.endswith(("金额", "实付", "实付合计", "金额合计", "实付总额", "金额总计")):
        return "paid_amount"
    return None


def _valid_metric_label(name: str, metric: str | None) -> bool:
    """标签、单位和聚合指标必须相符，允许 x、y 等无业务含义的别名。"""
    key = re.sub(r"\s+", "", name)
    label = _order_label(key)
    if label and label != metric:
        return False
    # 固定题分别以笔和人民币元计量，倍率、外币、相反的单位都不能通过。
    if re.search(r"万元|千元|亿元|万笔|美元|欧元|港币|usd|[$€£]", key):
        return False
    if "元" in key and metric != "paid_amount":
        return False
    return "笔" not in key or metric == "order_count"


def match_order_totals(rows: list[dict[str, Any]], sql: str, expected: dict[str, str]) -> bool:
    """按订单笔数和实付合计分别核对同一行，允许聚合列换序或改别名。"""
    if len(rows) != 1:
        return False

    # 缺少原查询时无法核实订单范围，即使列名和数字都正确也不能判过。
    projections = _order_projections(sql) if sql else {}
    if not projections:
        return False
    found = {}
    for name, value in rows[0].items():
        metric = projections.get(name.casefold())
        if not _valid_metric_label(name.casefold(), metric):
            return False
        if metric is None:
            continue
        # 同一指标重复出现或与列名冲突时，不能任选一个值判分。
        if metric in found:
            return False
        found[metric] = _to_decimal(value)
    return found == {metric: _to_decimal(value) for metric, value in expected.items()}


def _order_answer_text(answer: str) -> str:
    """将 Markdown 表格按表头还原为「指标：值」，保留普通文字中的单位。"""
    answer = normalize_answer_numbers(answer)
    # 数值后括号注明人民币与直接写人民币等价，外币和倍率仍交给单位检查。
    answer = re.sub(r"(?<=\d)\s*[(（]\s*(人民币|CNY|RMB|元)\s*[)）]", r"\1", answer, flags=re.I)
    answer = re.sub(r"(金额|总额|实付|合计)\s*[(（]\s*元\s*[)）]", r"\1", answer)
    answer = re.sub(r"(笔数|订单数|订单量|订单数量)\s*[(（]\s*笔\s*[)）]", r"\1", answer)
    lines = answer.splitlines()
    header = []
    parts = []
    for index, line in enumerate(lines):
        if "|" not in line:
            header = []
            parts.append(line)
            continue
        # 通过分隔行定位表头，只有列数相同的数据行才能逐列配对。
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if index + 1 < len(lines) and re.fullmatch(r"[\s|:-]*---[\s|:-]*", lines[index + 1]):
            header = cells
        elif len(cells) == len(header):
            # 纵表的业务标签在每行第一格，横表则由表头给出。
            if header[0] in ("指标", "项目", "名称") and len(cells) in (2, 3):
                parts.append(f"{cells[0]}：{''.join(cells[1:])}")
            else:
                parts.extend(f"{label}：{value}" for label, value in zip(header, cells, strict=True))
        else:
            parts.append(line)
    return re.sub(r"\s+", "", "，".join(parts))


def _answer_units(before: str, after: str) -> tuple[bool, bool, bool]:
    """按数字两侧的文本判断是否为笔数、是否为金额、是否带有人民币单位。"""
    # 单位和标签均可独立提供含义，但同时出现时必须一致。
    count = after.startswith(("笔", "单")) or re.search(
        r"(?:订单数量|订单总数|订单数目|订单数|订单量|笔数)(?:为|是|[:：])?$", before
    )
    amount_unit = after.upper().startswith(("元", "人民币", "CNY", "RMB"))
    amount = amount_unit or re.search(
        r"(?:实付总额|实付金额|实付|金额)(?:合计|总计)?(?:为|是|[:：])?$|(?:人民币|[¥￥]|CNY|RMB)$",
        before, re.IGNORECASE,
    )
    # 「合计 1 笔」按笔数处理；金额倍率、外币不能因缺少标签而被忽略。
    if not count and re.search(r"(?:合计|总计)(?:为|是|[:：])?$", before):
        amount = True
    return bool(count), bool(amount), amount_unit


def _valid_suffix(after: str, amount_unit: bool) -> bool:
    """数字后允许笔数或金额单位，也允许表格、句子在这里结束。"""
    # 直接写元后又用括号指定外币或倍率，同样不符合人民币元的口径。
    if re.match(r"(?:元|人民币|CNY|RMB)[(（](?:美元|欧元|港币|万元|亿元|USD|EUR|HKD)", after, re.I):
        return False
    if not after or amount_unit or after.startswith(("笔", "单")):
        return True
    return after[0] in "。.,，、；;！!？?）)]|"


def _conflicting_order_status(answer: str) -> bool:
    """S06 允许省略状态，但不能把其他状态的统计说成题目的答案。"""
    # 说明排除范围时可以提及其他状态，如「仅统计 paid，不含已取消订单」。
    text = re.sub(r"[\s*`'\x22“”「」]", "", answer).casefold()
    # 「已完成查询」描述操作进度，只有明确指向订单的完成状态才构成冲突。
    other = r"(?:completed|shipped|cancelled|canceled|unpaid|已完成|已发货|已取消|未支付|未付款)"
    exclusion = r"(?:不含|不包括|不包含|不统计|排除|剔除|不计入|除去|而非|不是|非)(?:状态为)?"
    if re.search(rf"{exclusion}(?:paid|已支付|已付款)", text):
        return True
    excluded = rf"{exclusion}{other}"
    text = re.sub(rf"{excluded}(?:[、,，和或及]+{other})*", "", text)
    text = re.sub(r"已完成(?=查询|统计|汇总|计算|分析|检索)", "", text)
    return re.search(other, text) is not None


def answer_matches_order_totals(answer: str, expected: dict[str, str]) -> bool:
    """按标签和单位核对同一个数字，避免标签匹配截掉后续的倍率、币种或矛盾单位。"""
    if _conflicting_order_status(answer):
        return False
    text = _order_answer_text(answer)
    counts, amounts = set(), set()
    for match in ANSWER_NUMBER_PATTERN.finditer(text):
        before, after = text[:match.start()], text[match.end():]
        value = _to_decimal(match.group())
        count, amount, amount_unit = _answer_units(before, after)
        if not count and not amount:
            continue
        # 题目要求按笔和人民币元报告，不把 159 万元或 159 美元算成 159 元。
        if (count and amount) or re.search(r"(?:[$€£]|USD|美元|欧元|港币|万元|万笔)[)）:：]*$", before, re.IGNORECASE):
            return False
        if not _valid_suffix(after, amount_unit):
            return False
        (counts if count else amounts).add(value)
    return counts == {_to_decimal(expected["order_count"])} and amounts == {_to_decimal(expected["paid_amount"])}
