"""Measured retrieval comparison on fixed development fixtures; real configured APIs.

Run: python -m eval.run_rag_practice
No business database, persistent production index, or generative model is used.
"""
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
from statistics import mean
import sys
import time
from unittest.mock import patch
from urllib.parse import urlsplit

from dotenv import dotenv_values

BACKEND = Path(__file__).resolve().parents[1]
PREPARED = BACKEND / "data/rag-practice/prepared"


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def timed(function):
    start = time.perf_counter()
    result = function()
    return result, (time.perf_counter() - start) * 1000


def scores(hits, relevant):
    ids = [hit["id"] for hit in hits[:5]]
    ranks = [i + 1 for i, identifier in enumerate(ids) if identifier in relevant]
    return {"ids": ids, "recall_at_5": len(set(ids) & set(relevant)) / len(set(relevant)),
            "mrr_at_5": 1 / ranks[0] if ranks else 0.,
            "top1": int(bool(ids) and ids[0] in relevant)}


def main():
    local = dotenv_values(BACKEND / ".env.rag")
    for key, value in local.items():
        if value is not None:
            os.environ[key] = value
    for prefix in ("EMBEDDING", "RERANK"):
        if not all(local.get(prefix + suffix) for suffix in ("_API_KEY", "_BASE_URL", "_MODEL")):
            print(prefix + " 配置不完整；未发请求。")
            return 1
        url = urlsplit(local[prefix + "_BASE_URL"])
        host = url.hostname or ""
        if url.scheme != "https" or url.username or url.password or url.query or url.fragment or not (
            host.endswith(".aliyuncs.com") or host.endswith(".qianwenaiapi.com")
        ):
            print(prefix + " 地址不符合本次百炼HTTPS测试范围；未发请求。")
            return 1
    # Isolate every import from the business database and the main application's .env.
    os.environ.update(DATABASE_URL="sqlite://", QUERY_DATABASE_URL="",
                      JWT_SECRET_KEY="rag-practice-isolated-not-a-production-key",
                      ANONYMIZED_TELEMETRY="False",
                      EMBEDDING_TIMEOUT_SECONDS="30", RERANK_TIMEOUT_SECONDS="30")
    os.environ.setdefault("EMBEDDING_DIMENSIONS", "1024")
    import chromadb
    import httpx
    from app.config import settings
    from app.services import embedding_service, rerank_service, semantic_service
    from app.vectorstore import bm25_index, chroma_store

    logging.getLogger("httpx").setLevel(logging.WARNING)
    stamp = datetime.now(timezone(timedelta(hours=9)))
    output = BACKEND / "data/rag-practice/runs" / stamp.strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    calls, rerank_outcomes = [], []
    context = {"purpose": "probe"}
    original_post = httpx.post
    original_rerank = rerank_service.rerank

    def post(url, **kwargs):
        if len(calls) >= 38:
            raise RuntimeError("Reached the fixed 38-request budget")
        payload = kwargs.get("json", {})
        row = {"number": len(calls) + 1, **context, "model": payload.get("model"),
               "path": urlsplit(str(url)).path}
        calls.append(row)
        start = time.perf_counter()
        try:
            response = original_post(url, **kwargs)
            row["http_status"] = response.status_code
            try:
                data = response.json()
                row["usage"] = {k: data.get("usage", {}).get(k) for k in ("prompt_tokens", "total_tokens")}
                row["returned_model"] = data.get("model")
            except (ValueError, AttributeError):
                row["usage"] = None
            return response
        except Exception as exc:
            row["error_type"] = type(exc).__name__
            raise RuntimeError("API transport failed: " + type(exc).__name__) from None
        finally:
            row["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 3)
            dump(output / "api_calls.json", calls)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    def tracked_rerank(*args, **kwargs):
        result = original_rerank(*args, **kwargs)
        rerank_outcomes.append({**context, "succeeded": result is not None})
        return result

    configuration = {
        "started_at": stamp.isoformat(), "embedding_model": settings.EMBEDDING_MODEL,
        "rerank_model": settings.RERANK_MODEL, "dimensions": settings.EMBEDDING_DIMENSIONS,
        "embedding_host": urlsplit(settings.EMBEDDING_BASE_URL).hostname,
        "embedding_path": urlsplit(settings.EMBEDDING_BASE_URL).path,
        "rerank_host": urlsplit(settings.RERANK_BASE_URL).hostname,
        "rerank_path": urlsplit(settings.RERANK_BASE_URL).path,
        "top_k": 5, "candidate_k": 15, "rrf_k": semantic_service.RRF_K,
        "bm25_k1": bm25_index.BM25_K1, "bm25_b": bm25_index.BM25_B,
        "query_embeddings": "precomputed once per corpus and shared by all modes",
        "local_repeats": 3, "live_rerank_repeats": 1, "max_external_requests": 38,
        "cost": "not estimated; default application prices are not used",
        "scope": "existing development labels; text only; not an independent test set",
        "timing": "Embedding/index setup reported separately. Local warm search excludes network embedding; reranked search includes one real rerank request. No full cold-start or production throughput claim.",
    }
    dump(output / "configuration.json", configuration)
    with patch.object(httpx, "post", side_effect=post), patch.object(rerank_service, "rerank", side_effect=tracked_rerank):
        try:
            vectors, probe_ms = timed(lambda: embedding_service.embed_texts(["耳机外壳裂开", "天气晴朗"]))
            chroma_store._validate_vectors(vectors, settings.EMBEDDING_DIMENSIONS)
            ranking, rank_ms = timed(lambda: rerank_service.rerank("耳机质量问题", ["耳机外壳裂开", "天气晴朗"], 2))
            if ranking is None:
                raise ValueError("Rerank probe did not return a valid ranking")
            probe = {"embedding_vectors": len(vectors), "dimensions": len(vectors[0]),
                     "embedding_ms": round(probe_ms, 3), "rerank_ms": round(rank_ms, 3), "ranking": ranking}
            dump(output / "probe.json", probe)
            print("Both API probes passed; starting fixed-corpus comparison.", flush=True)
        except Exception as exc:
            dump(output / "error.json", {"phase": "probe", "error_type": type(exc).__name__})
            print("Probe failed: " + type(exc).__name__ + "; safe records: " + str(output))
            return 1

        client = chromadb.EphemeralClient()
        corpus_reports = {}
        for corpus in ("source", "hard"):
            raw_docs = json.loads((PREPARED / f"{corpus}_documents.json").read_text(encoding="utf-8"))
            cases = json.loads((PREPARED / f"{corpus}_queries.json").read_text(encoding="utf-8"))
            docs = raw_docs if corpus == "source" else [
                {"id": f"{d['kind']}:{d['id']}", "text": d["text"],
                 "metadata": {"doc_type": d["kind"], "business_id": d["id"], "product_id": d["id"]}}
                for d in raw_docs
            ]
            dump(output / f"{corpus}_documents.json", docs)
            dump(output / f"{corpus}_queries.json", cases)
            context.clear(); context.update(corpus=corpus, purpose="index_embeddings")
            doc_vectors, doc_ms = timed(lambda: semantic_service._embed_in_batches(docs))
            context["purpose"] = "query_embeddings"
            query_vectors, query_ms = timed(lambda: embedding_service.embed_texts([c["query"] for c in cases]))
            dump(output / f"{corpus}_vectors.json", {"documents": doc_vectors, "queries": query_vectors})
            records = []
            with ExitStack() as stack:
                stack.enter_context(patch.object(chroma_store, "_get_client", return_value=client))
                stack.enter_context(patch.object(settings, "CHROMA_COLLECTION", f"rag_practice_{corpus}"))
                _, index_ms = timed(lambda: chroma_store.replace_documents(docs, doc_vectors))
                collection = chroma_store.open_collection()
                for case, vector in zip(cases, query_vectors, strict=True):
                    context.clear(); context.update(corpus=corpus, query_id=case["id"], purpose="rerank")
                    query, kind = case["query"], case["kind"]

                    def rrf():
                        vh = chroma_store.search(collection, vector, kind, 15)
                        bh = bm25_index.search(collection, query, kind, 15)
                        return semantic_service.fuse_rrf(vh, bh, top_k=15)

                    functions = {
                        "bm25": lambda: bm25_index.search(collection, query, kind, 5),
                        "vector": lambda: chroma_store.search(collection, vector, kind, 5),
                        "rrf": lambda: rrf()[:5],
                    }
                    for mode, function in functions.items():
                        bm25_index.invalidate_cache()
                        _, first_ms = timed(function)
                        observations = [timed(function) for _ in range(3)]
                        hits = observations[-1][0]
                        records.append({"query_id": case["id"], "query": query, "kind": kind,
                                        "expected": case["relevant_ids"], "mode": mode,
                                        "first_pass_ms": round(first_ms, 3),
                                        "warm_search_ms": round(mean(ms for _, ms in observations), 3),
                                        "repeat_ms": [round(ms, 3) for _, ms in observations],
                                        **scores(hits, case["relevant_ids"])})
                    count_before = len(rerank_outcomes)
                    hits, elapsed = timed(lambda: semantic_service._apply_rerank(query, rrf(), 5))
                    outcomes = rerank_outcomes[count_before:]
                    succeeded = bool(outcomes) and outcomes[-1]["succeeded"]
                    records.append({"query_id": case["id"], "query": query, "kind": kind,
                                    "expected": case["relevant_ids"], "mode": "rrf_rerank",
                                    "search_including_rerank_ms": round(elapsed, 3),
                                    "rerank_succeeded": succeeded, "fallback_or_skipped": not succeeded,
                                    **scores(hits, case["relevant_ids"])})
                    dump(output / f"{corpus}_records.json", records)
            summary = {}
            for mode in ("bm25", "vector", "rrf", "rrf_rerank"):
                rows = [r for r in records if r["mode"] == mode]
                entry = {"queries": len(rows),
                         "recall_at_5": round(mean(r["recall_at_5"] for r in rows), 6),
                         "mrr_at_5": round(mean(r["mrr_at_5"] for r in rows), 6),
                         "top1_hits": sum(r["top1"] for r in rows)}
                if mode == "rrf_rerank":
                    entry["real_rerank_successes"] = sum(r["rerank_succeeded"] for r in rows)
                    entry["fallbacks_or_skips"] = sum(r["fallback_or_skipped"] for r in rows)
                    entry["avg_search_including_rerank_ms"] = round(mean(r["search_including_rerank_ms"] for r in rows), 3)
                    entry["all_results_are_real_rerank"] = entry["fallbacks_or_skips"] == 0
                else:
                    entry["avg_warm_local_search_ms"] = round(mean(r["warm_search_ms"] for r in rows), 3)
                summary[mode] = entry
            corpus_reports[corpus] = {"document_count": len(docs), "query_count": len(cases),
                                      "document_embedding_ms": round(doc_ms, 3),
                                      "batch_query_embedding_ms": round(query_ms, 3),
                                      "local_index_ms": round(index_ms, 3), "modes": summary}
            dump(output / "partial_summary.json", corpus_reports)
            print(json.dumps({corpus: corpus_reports[corpus]}, ensure_ascii=False, indent=2), flush=True)

    known = [(c.get("usage") or {}).get("total_tokens") for c in calls]
    report = {"configuration": configuration, "corpora": corpus_reports,
              "external_request_count": len(calls),
              "api_reported_tokens_sum": sum(v for v in known if type(v) is int),
              "missing_usage_requests": sum(type(v) is not int for v in known),
              "estimated_cost": None,
              "corpus_hashes": {n: hashlib.sha256((output / f"{n}_documents.json").read_bytes()).hexdigest() for n in corpus_reports}}
    dump(output / "summary.json", report)
    print("Finished. Report: " + str(output / "summary.json"), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("Stopped: " + type(exc).__name__ + "; no raw remote error or credentials printed.")
        raise SystemExit(1)
