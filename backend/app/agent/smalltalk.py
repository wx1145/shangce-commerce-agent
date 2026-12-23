"""入口纯规则分流：零模型开销拦截明确寒暄、跑题与无上下文空洞提问。"""

import re

# 命中入口分流时直接返回业务引导，不创建 AgentRun、不调用模型也不写检查点。
REPLIES = {
    "smalltalk": (
        "你好！我是电商数据分析助手，可以查询商品、订单和评价。"
        "请告诉我商品名称，或直接描述你想分析的问题。"
    ),
    "off_topic": (
        "这个问题不在当前电商数据分析范围内。"
        "可以补充商品名称、订单信息或评价问题后再向我提问。"
    ),
    "vague": (
        "还缺少可查询的对象或条件。"
        "请补充商品名称，或说明要查的价格、库存、订单、评价或时间范围。"
    ),
}

MESSAGES = {
    "smalltalk": "识别为日常寒暄，直接返回使用引导",
    "off_topic": "识别为非电商业务话题，直接返回范围提示",
    "vague": "信息过于简略，请补充具体查询对象或条件",
}

# 按长度倒序排列，便于循环剥离「你好呀谢谢」这类连续寒暄片段。
_GREETING_CHUNKS = tuple(
    sorted(
        (
            "你好", "您好", "哈喽", "哈啰", "嗨", "hi", "hello", "hey",
            "ok", "okay", "thanks", "thx", "thankyou",
            "早上好", "中午好", "下午好", "晚上好", "早安", "晚安",
            "在吗", "在么", "在不在", "有人吗", "测试", "test",
            "谢谢", "多谢", "感谢", "辛苦了", "好的", "收到", "明白了",
            "再见", "拜拜", "bye",
        ),
        key=len,
        reverse=True,
    )
)

# 询问助手身份或用法的元问题，同样在入口直接引导。
_META_QUERIES = {
    "你是谁", "你叫什么", "你能做什么", "你会什么", "有什么功能",
    "怎么用", "怎么问", "使用说明", "自我介绍", "介绍一下你", "随便聊聊", "聊聊天",
}

# 电商业务信号词（含常见缺陷短主题）：命中任意一词即直接放行，避免误拦。
_BUSINESS_SIGNALS = (
    "商品", "产品", "订单", "评价", "评论", "评分", "星级", "差评", "好评", "口碑",
    "销量", "销售", "库存", "价格", "售价", "退货", "售后", "上架", "下架", "类目",
    "店铺", "买家", "晒图", "包装", "物流",
    "脱胶", "开胶", "缩水", "杂音", "磨脚", "破损", "开裂", "划痕",
    "异味", "掉色", "漏水", "卡顿", "断连", "变形",
    "跑鞋", "耳机", "洗衣液", "保温杯",
)

# 典型非电商话题词；仅在不含业务信号词且无多轮指代时才拦截。
_OFF_TOPIC_KEYWORDS = (
    "天气", "气温", "下雨", "空气质量", "星期几", "周几", "几点", "今天几号",
    "笑话", "段子", "古诗", "写诗", "对联", "作文", "翻译", "微积分",
    "电影", "电视剧", "综艺", "小说", "歌曲", "游戏",
    "股票", "基金", "汇率", "彩票", "房价", "足球", "篮球", "菜谱", "旅游",
    "星座", "运势", "面试题", "写代码",
)

_VAGUE_NOUNS = {"商品", "产品", "价格", "库存", "评价", "评论", "订单"}
_REFERENCE_ONLY = re.compile(r"(?:它|这个|那个|这款|该商品|这个商品)(?:呢|的呢)?$")
_HAS_REFERENCE = re.compile(r"(?:它|这[个款双件台支瓶套]|那[个款双件台支瓶套]|该商品)")
_QUESTION_WORDS = ("吗", "呢", "怎么", "如何", "为什么", "什么", "多少", "哪些", "哪个", "几")


def _mentions_product(raw: str, product_names: list[str] | None) -> bool:
    """完整商品名可直接命中，去掉规格后的简称至少要有两个字符。"""
    for name in product_names or []:
        if not name:
            continue
        core = re.split(r"[\s　]+", name)[0].strip()
        if name in raw or (len(core) >= 2 and core in raw):
            return True
    return False


def _is_greeting(compact: str) -> bool:
    """允许连续寒暄后接身份或用法问题，混有业务问题时继续分流。"""
    greeting = compact.rstrip("呀啊哦呢吧嘛啦咯哟诶嗯")
    if not greeting or greeting in _META_QUERIES:
        return True

    # 每次只去掉开头的一个寒暄词，直到遇到具体内容。
    rest = greeting
    while rest:
        chunk = next((word for word in _GREETING_CHUNKS if rest.startswith(word)), None)
        if chunk is None:
            break
        rest = rest[len(chunk) :]
    return not rest or rest in _META_QUERIES


def _classify_topic(raw: str, compact: str, has_history: bool) -> str | None:
    """先保护业务查询和带上下文的指代，再判断跑题及过短的输入。"""
    # 出现业务信号词或具体缺陷短词（如「开胶」「缩水」）时直接放行进入查询链。
    if any(word in raw for word in _BUSINESS_SIGNALS):
        return None

    # 有多轮上下文且含指代词（如「它看电影时会漏音吗」）时交由改写节点判断，不凭单跑题词误拦。
    if has_history and _HAS_REFERENCE.search(raw):
        return None
    if any(word in raw for word in _OFF_TOPIC_KEYWORDS):
        return "off_topic"

    if not has_history and _is_short_fragment(raw, compact):
        return "vague"
    return None


def _is_short_fragment(raw: str, compact: str) -> bool:
    """仅拦截一两个字符的空泛片段，数字和疑问词仍可表达具体查询。"""
    return (
        len(compact) <= 2
        and not any(ch.isdigit() for ch in compact)
        and not any(word in raw for word in _QUESTION_WORDS)
    )


def classify_input(
    question: str,
    product_names: list[str] | None = None,
    *,
    has_history: bool = False,
) -> str | None:
    """保守识别入口可拦截类型；返回 smalltalk / off_topic / vague，正常查询返回 None。"""
    raw = question.strip()
    if not raw or _mentions_product(raw, product_names):
        return None

    # 纯标点没有查询内容，寒暄和用法问题直接返回入口提示。
    compact = re.sub(r"[\W_]+", "", raw, flags=re.UNICODE).lower()
    if not compact:
        return "vague"
    if _is_greeting(compact):
        return "smalltalk"

    # 无历史时拦截裸名词或孤立代词；多轮追问交给 prepare_question 结合历史补全。
    if not has_history and (
        compact in _VAGUE_NOUNS or _REFERENCE_ONLY.fullmatch(compact)
    ):
        return "vague"

    return _classify_topic(raw, compact, has_history)
