"""Native DashScope request shapes and compatibility, without real API requests."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

from app.services import embedding_service as embedding, rerank_service as rerank


class NativeApiTests(unittest.TestCase):
    def test_native_embedding_request_and_order(self):
        settings = SimpleNamespace(
            EMBEDDING_BASE_URL="https://example.test/api/v1", EMBEDDING_API_KEY="test",
            EMBEDDING_MODEL="fixture", EMBEDDING_TIMEOUT_SECONDS=2, EMBEDDING_DIMENSIONS=2,
        )
        response = httpx.Response(200, request=httpx.Request("POST", settings.EMBEDDING_BASE_URL), json={
            "output": {"embeddings": [{"text_index": 1, "embedding": [0., 1.]}, {"text_index": 0, "embedding": [1., 0.]}]},
            "usage": {"total_tokens": 4},
        })
        with patch.object(embedding, "settings", settings), patch.object(embedding.httpx, "post", return_value=response) as post, patch.object(embedding.usage_service, "record_usage") as usage:
            self.assertEqual(embedding.embed_texts(["first", "second"]), [[1., 0.], [0., 1.]])
            payload = post.call_args.kwargs["json"]
            self.assertEqual(payload["input"], {"texts": ["first", "second"]})
            self.assertEqual(payload["parameters"]["dimension"], 2)
            self.assertTrue(post.call_args.args[0].endswith("/services/embeddings/text-embedding/text-embedding"))
            self.assertEqual(usage.call_args.kwargs["usage"], {"total_tokens": 4})

    def test_native_embedding_rejects_bad_indices(self):
        for indices in ([0, 0], [0], [False, 1]):
            data = {"output": {"embeddings": [{"index": i, "embedding": [1., 0.]} for i in indices]}}
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                embedding._native_vectors(data, 2)

    def test_openai_embedding_still_uses_compatible_client(self):
        settings = SimpleNamespace(
            EMBEDDING_BASE_URL="https://example.test/compatible-mode/v1", EMBEDDING_API_KEY="test",
            EMBEDDING_MODEL="fixture", EMBEDDING_TIMEOUT_SECONDS=2, EMBEDDING_DIMENSIONS=None,
        )
        client = Mock()
        client.embeddings.create.return_value = SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1., 0.])], usage=None)
        with patch.object(embedding, "settings", settings), patch.object(embedding, "OpenAI") as factory, patch.object(embedding.usage_service, "record_usage"):
            factory.return_value.__enter__.return_value = client
            self.assertEqual(embedding.embed_texts(["text"]), [[1., 0.]])
            self.assertNotIn("dimensions", client.embeddings.create.call_args.kwargs)

    def test_native_and_compatible_rerank_payloads(self):
        for base, native in [("https://example.test/api/v1/services/rerank/text-rerank/text-rerank", True), ("https://example.test/compatible-api/v1", False)]:
            settings = SimpleNamespace(RERANK_BASE_URL=base, RERANK_API_KEY="test", RERANK_MODEL="fixture", RERANK_TIMEOUT_SECONDS=2)
            rows = [{"index": 1, "relevance_score": .9}, {"index": 0, "relevance_score": .1}]
            response = httpx.Response(200, request=httpx.Request("POST", base), json={"output": {"results": rows}} if native else {"results": rows})
            with self.subTest(native=native), patch.object(rerank, "settings", settings), patch.object(rerank.httpx, "post", return_value=response) as post, patch.object(rerank.usage_service, "record_usage"):
                self.assertEqual(rerank.rerank("query", ["a", "b"], 2), [(1, .9), (0, .1)])
                payload = post.call_args.kwargs["json"]
                self.assertEqual("input" in payload, native)
                self.assertEqual(payload["input"]["documents"] if native else payload["documents"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
