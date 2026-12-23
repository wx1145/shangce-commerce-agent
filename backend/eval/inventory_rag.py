"""Prepare a source inventory without loading app config, databases, or models."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path

from sqlglot import exp, parse_one

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
OUTPUT = BACKEND / "data/rag-practice/prepared"


def write_json(name, data):
    (OUTPUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def scalar(value):
    if isinstance(value, exp.Null):
        return None
    if isinstance(value, exp.Literal):
        if value.is_string:
            return value.this
        return float(value.this) if "." in value.this else int(value.this)
    raise ValueError("Unexpected SQL fixture value")


def main():
    source = PROJECT / "sql/ecom-analysis-agent.sql"
    sql = source.read_text(encoding="utf-8")
    tables = {}
    for line in sql.splitlines():
        if not any(line.startswith(f"INSERT INTO `{name}` ") for name in ("products", "reviews", "orders")):
            continue
        statement = parse_one(line, read="mysql")
        table = statement.this.this.name
        columns = [column.name for column in statement.this.expressions]
        tables[table] = [dict(zip(columns, map(scalar, row.expressions), strict=True))
                         for row in statement.expression.expressions]

    products = {row["id"]: row for row in tables["products"]}
    documents = []
    for product in products.values():
        documents.append({
            "id": f"product:{product['id']}",
            "text": f"商品：{product['name']}；类目：{product['category']}；描述：{product['description']}",
            "metadata": {"doc_type": "product", "business_id": product["id"], "product_id": product["id"]},
        })
    for review in tables["reviews"]:
        product = products[review["product_id"]]
        documents.append({
            "id": f"review:{review['id']}",
            "text": f"商品：{product['name']}；评价{review['content']}",
            "metadata": {"doc_type": "review", "business_id": review["id"], "product_id": review["product_id"]},
        })

    # Read literal datasets without importing the benchmark or contacting any service.
    benchmark_path = BACKEND / "eval/eval_hybrid_rag.py"
    tree = ast.parse(benchmark_path.read_text(encoding="utf-8"))
    fixtures = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in {"REAL_CORPUS_CASES", "BENCHMARK_DOCS", "BENCHMARK_CASES"}:
                fixtures[node.target.id] = ast.literal_eval(node.value)
    available = {d["id"] for d in documents}
    missing = [f"{case['kind']}:{identifier}" for case in fixtures["REAL_CORPUS_CASES"]
               for identifier in case["relevant_ids"] if f"{case['kind']}:{identifier}" not in available]
    if missing:
        raise ValueError("Dataset labels reference missing fixture records: " + repr(missing))
    hard_docs = fixtures["BENCHMARK_DOCS"]
    hard_available = {f"{d['kind']}:{d['id']}" for d in hard_docs}
    if any(f"{case['kind']}:{identifier}" not in hard_available
           for case in fixtures["BENCHMARK_CASES"] for identifier in case["relevant_ids"]):
        raise ValueError("Hard benchmark has missing expected records")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json("source_documents.json", documents)
    write_json("source_queries.json", fixtures["REAL_CORPUS_CASES"])
    write_json("hard_documents.json", hard_docs)
    write_json("hard_queries.json", fixtures["BENCHMARK_CASES"])
    inventory = {
        "source": "repository SQL seed data; not verified production records",
        "sql_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_table_counts": {name: len(rows) for name, rows in tables.items()},
        "source_retrieval_documents": len(documents),
        "source_queries": len(fixtures["REAL_CORPUS_CASES"]),
        "hard_documents": len(hard_docs),
        "hard_document_types": dict(Counter(d["kind"] for d in hard_docs)),
        "hard_queries": len(fixtures["BENCHMARK_CASES"]),
        "label_source": "existing code fixtures; development queries, not an independent test set",
        "default_persistent_chroma_exists": (BACKEND / "data/chroma").exists(),
        "backend_dotenv_exists": (BACKEND / ".env").exists(),
        "scope": "text only; no image captions, no model calls, no database import",
        "planned_modes": ["bm25", "vector", "rrf"],
        "optional_mode": "hybrid only if a real reranker is configured and succeeds",
        "metrics": ["Recall@5", "MRR@5", "Top1", "per-query latency; cold/warm separated"],
    }
    write_json("inventory.json", inventory)
    print(json.dumps(inventory, ensure_ascii=False, indent=2))
    print("Prepared files: " + str(OUTPUT))


if __name__ == "__main__":
    main()
