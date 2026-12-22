"""Run an offline evaluation or query the synthetic enterprise corpus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from dataclasses import asdict

from .core import Principal, Retriever
from .encoders import SentenceTransformerEncoder
from .evaluation import DATA_PATH, evaluate, load_fixture


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model-path", help="Optional existing local sentence-transformers model directory")
    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search", help="Query as a synthetic test identity")
    search.add_argument("query")
    search.add_argument("--tenant", required=True)
    search.add_argument("--role", required=True, action="append")
    search.add_argument("--method", choices=("bm25", "vector", "hybrid"), default="hybrid")
    search.add_argument("--k", type=int, default=3)
    bench = sub.add_parser("evaluate", help="Benchmark all retrieval methods")
    bench.add_argument("--k", type=int, default=3)
    bench.add_argument("--output", type=Path)
    bench.add_argument("--dashboard-data", type=Path, help="Export a JS data file for docs/index.html")
    args = parser.parse_args()
    corpus, cases = load_fixture(args.data)
    encoder = SentenceTransformerEncoder(args.model_path) if args.model_path else None
    retriever = Retriever(corpus, encoder)
    if args.command == "search":
        principal = Principal(args.tenant, frozenset(args.role))
        hits = retriever.search(principal, args.query, method=args.method, k=args.k)
        answer = retriever.answer(principal, args.query, hits)
        print(json.dumps({"query": args.query, "method": args.method,
                          "hits": [{"id": h.document.id, "title": h.document.title,
                                    "score": round(h.score, 6), "bm25_rank": h.bm25_rank,
                                    "vector_rank": h.vector_rank} for h in hits],
                          "abstained": answer.abstained,
                          "citations": [asdict(c) for c in answer.citations]}, indent=2))
    else:
        result = {"description": "Synthetic fixture; not a real-world measure of RAG accuracy.",
                  "encoder": "local-sentence-transformer" if encoder else "concept-hash",
                  "results": [evaluate(retriever, cases, method=method, k=args.k)
                              for method in ("bm25", "vector", "hybrid")]}
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {args.output}")
        if args.dashboard_data:
            args.dashboard_data.parent.mkdir(parents=True, exist_ok=True)
            args.dashboard_data.write_text("window.RAG_BENCHMARK = " + json.dumps(result, separators=(",", ":"), ensure_ascii=True) + ";\n", encoding="utf-8")
            print(f"Wrote {args.dashboard_data}")
        print(json.dumps({r["method"]: r["summary"] for r in result["results"]}, indent=2))


if __name__ == "__main__":
    main()
