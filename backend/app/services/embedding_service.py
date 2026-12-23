import logging
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx

from openai import OpenAI
from openai.types import Embedding

from app.config import settings
from app.services import usage_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _native_endpoint(base_url: str) -> str | None:
    base = base_url.rstrip("/")
    path = urlsplit(base).path
    suffix = "/services/embeddings/text-embedding/text-embedding"
    if path.endswith(suffix):
        return base
    if path.endswith("/api/v1"):
        return base + suffix
    return None


def _native_vectors(data: dict, expected_count: int) -> list[list[float]]:
    items = data.get("output", {}).get("embeddings", data.get("embeddings"))
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise ValueError("原生向量接口未返回 embeddings")
    indices = [item.get("index", item.get("text_index")) for item in items]
    if any(type(index) is not int for index in indices) or sorted(indices) != list(range(expected_count)):
        raise ValueError("向量服务返回的数量或位置不正确")
    return _ordered_vectors([
        SimpleNamespace(index=index, embedding=item.get("embedding"))
        for index, item in zip(indices, items)
    ], expected_count)


def _ordered_vectors(items: list[Embedding], expected_count: int) -> list[list[float]]:
    """按响应下标还原输入顺序，拒绝缺项、重复下标与维度不一致的批次。"""
    items = sorted(items, key=lambda item: item.index)
    if [item.index for item in items] != list(range(expected_count)):
        raise ValueError("向量服务返回的数量或位置不正确")
    vectors = [item.embedding for item in items]
    if not vectors[0] or any(len(v) != len(vectors[0]) for v in vectors):
        raise ValueError("向量服务返回的向量维度不一致")
    return vectors


def embed_texts(texts: list[str]) -> list[list[float]]:
    """按输入文本的顺序返回向量，同一批文本共用一次请求。"""
    if not texts or any(not value.strip() for value in texts):
        raise ValueError("向量输入文本不能为空")
    # 先检查独立的向量模型配置，避免用对话模型的参数发送请求。
    if not all(
        (
            settings.EMBEDDING_BASE_URL,
            settings.EMBEDDING_API_KEY,
            settings.EMBEDDING_MODEL,
        )
    ):
        raise ValueError("请配置向量模型的BaseURL、Model和APIKey")
    if settings.EMBEDDING_TIMEOUT_SECONDS <= 0:
        raise ValueError("向量请求的超时时间必须大于 0")

    dimensions = getattr(settings, "EMBEDDING_DIMENSIONS", None)
    if dimensions is not None and (type(dimensions) is not int or dimensions <= 0):
        raise ValueError("向量维度必须为正整数")
    endpoint = _native_endpoint(settings.EMBEDDING_BASE_URL)
    if endpoint is not None:
        parameters = {"output_type": "dense"}
        if dimensions is not None:
            parameters["dimension"] = dimensions
        response = httpx.post(
            endpoint,
            headers={"Authorization": f"Bearer {settings.EMBEDDING_API_KEY}"},
            json={"model": settings.EMBEDDING_MODEL, "input": {"texts": texts}, "parameters": parameters},
            timeout=settings.EMBEDDING_TIMEOUT_SECONDS,
        )
        try:
            response.raise_for_status()
            data = response.json()
        finally:
            response.close()
        usage_service.record_usage(call_type="embedding", model_name=settings.EMBEDDING_MODEL, usage=data.get("usage"))
        vectors = _native_vectors(data, len(texts))
        if dimensions is not None and any(len(vector) != dimensions for vector in vectors):
            raise ValueError("向量服务返回的维度与配置不符")
        return vectors

    # 用量按请求记录，响应校验失败也保留已经发生的消耗。
    with OpenAI(
        base_url=settings.EMBEDDING_BASE_URL,
        api_key=settings.EMBEDDING_API_KEY,
        timeout=settings.EMBEDDING_TIMEOUT_SECONDS,
        max_retries=0,
    ) as client:
        response = client.embeddings.create(
            model=settings.EMBEDDING_MODEL, input=texts, encoding_format="float",
            **({"dimensions": dimensions} if dimensions is not None else {}),
        )  # 要求返回浮点数列表
        usage_service.record_usage(
            call_type="embedding",
            model_name=settings.EMBEDDING_MODEL,
            usage=getattr(response, "usage", None),
        )

    vectors = _ordered_vectors(response.data, len(texts))
    if dimensions is not None and any(len(vector) != dimensions for vector in vectors):
        raise ValueError("向量服务返回的维度与配置不符")
    logger.info("本批生成 %d 条向量", len(vectors))
    return vectors
