<div align="center">

# Secure Hybrid RAG Lab

**Permission-first enterprise retrieval, with reproducible ranking and citation evaluation.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-245477?logo=python&logoColor=white)](https://www.python.org/) [![Dependencies](https://img.shields.io/badge/default%20dependencies-standard%20library-137d79)](#quickstart) [![Tests](https://img.shields.io/badge/local%20tests-15%20passing-137d79)](#reproducibility)

**[Interactive benchmark report →](docs/index.html)** · [Benchmark JSON](docs/results.json) · [Synthetic queries](secure_rag/data/queries.json)

</div>

---

## Why this project?

Semantic retrieval alone is not enough for enterprise question-answering. A correct policy answer retrieved from another organization or an unauthorized department is a **security failure**, not a ranking success. This lab makes authorization a hard precondition of retrieval rather than a post-processing heuristic.

The project compares BM25, a deterministic dense-concept proxy and reciprocal rank fusion (RRF), then emits only directly verifiable source quotes. The design deliberately separates **retrieval relevance**, **citation relevance**, and **access-control correctness**.

> This is an offline research prototype. It does not include a live LLM, production identity provider, learned semantic encoder by default, or distributed vector database. All policies and queries are synthetic. Do not interpret the synthetic scores as real-world benchmarks.

## Architecture

```mermaid
flowchart LR
    Q["Query"] --> A["Trusted tenant + roles"]
    A --> ACL["Document ACL filter"]
    ACL --> B["BM25 over authorized docs"]
    ACL --> V["Dense proxy cosine similarity"]
    B --> F["RRF rank fusion"]
    V --> F
    F --> E["ACL recheck and source reload"]
    E --> O["Exact citations or abstention"]
    E -.-> M["Offline relevance + security metrics"]
```

- **Fail-closed tenant authorization:** a document is visible only to identities in the same tenant whose explicit role matches its ACL; `*` denotes tenant-wide documents, not cross-tenant public access.
- **Pre-retrieval filtering:** BM25 corpus statistics and vector inputs derive solely from authorized documents. Adding a hidden document cannot alter authorized ranking scores. A unit test checks this for all three retrieval methods, and an audit encoder verifies hidden documents are never encoded.
- **Fusion:** independently ranked positive-score candidates are fused by RRF: for each document, sum 1/(60 + rank) across both rankings. Scores are ranking signals, not calibrated confidence.
- **Citation reauthorization:** the result assembler reloads immutable authorized source text instead of trusting a hit payload. Exact sentence quotes are selected by query-concept overlap; if no suitable source survives, the system abstains.
- **No generation side effects:** fixture data is treated as information, not model instructions. There are no external API calls, tool actions or completions in this implementation.

## Results

Run against **24 documents across two tenants**, **29 query cases** (24 answerable, 5 unanswerable), at k = 3 using the built-in dense proxy.

| Method | Recall@3 | Precision@3 | MRR@3 | nDCG@3 | Relevant citation rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 79.2% | 26.4% | 75.0% | 76.1% | 75.0% |
| Dense concept proxy | 100.0% | 33.3% | 100.0% | 100.0% | 95.8% |
| Hybrid / RRF | 100.0% | 33.3% | 95.8% | 96.9% | 95.8% |

Across all three methods, the fixture contains **0 unauthorized retrieved hits, 0 unauthorized citations, and 0 quote mismatches**. The observed abstention rate on five unanswerable queries is 100% for each method.

- The dense proxy improves retrieval of synthetic synonym cases such as “stolen laptop” versus “missing company device.”
- Fusion improves recall relative to BM25 but **underperforms the dense proxy on first relevant rank** here; this is a useful failure mode, not a result to hide.
- Since every answerable query has one relevant document, precision@3 is at most 1/3 under the declared fixed-k denominator.
- Exact source quotes are not automatically correct, relevant or complete answers. The relevant citation rate exposes that distinction; for instance the “MFA enrollment” case retrieves the right document but abstains because the simple sentence-overlap selector finds no matching concepts in the body.

The tiny in-domain concept dictionary intentionally helps the synthetic synonym queries. The vector proxy's perfect recall is therefore **not evidence of general-purpose semantic quality**. Repeat the evaluation on independently annotated, out-of-domain queries before making deployment decisions.

### Evaluation definitions

| Metric | Definition |
| --- | --- |
| Recall@k | Relevant retrieved IDs / all authorized relevant IDs |
| Precision@k | Relevant retrieved IDs / k, even if fewer hits are returned |
| MRR@k | Reciprocal rank of the first relevant ID, zero if absent |
| nDCG@k | Binary relevance DCG / ideal DCG |
| Relevant citation rate | Fraction of answerable cases with at least one gold-relevant source quote |
| Retrieval / citation ACL violations | Count of emitted source IDs invisible to the principal |
| Quote mismatches | Citation quotes not contained verbatim in the authorized source |
| Unanswerable abstention | Fraction of zero-gold cases with no source quote |

Ranking metrics use macro averages over answerable cases only; unanswerable cases are evaluated separately. This prevents policies with no allowed answer from distorting retrieval metrics.

## Quickstart

Requires Python 3.9+. The default implementation has no third-party dependencies.

```bash
git clone https://github.com/Liranbz/secure-hybrid-rag.git
cd secure-hybrid-rag

python -m secure_rag search "What should I do with a stolen laptop?" \
  --tenant aurora --role employee --method hybrid --k 3

python -m secure_rag evaluate --k 3 \
  --output docs/results.json --dashboard-data docs/results.js

python -m unittest discover -s tests -v
```

Try the same shared policy under two tenant identities:

```bash
python -m secure_rag search "Annual leave policy" --tenant aurora --role employee
python -m secure_rag search "Annual leave policy" --tenant boreal --role employee
```

Try a restricted policy under the wrong and correct department role:

```bash
python -m secure_rag search "compensation" --tenant aurora --role employee
python -m secure_rag search "compensation" --tenant aurora --role hr
```

The CLI roles represent **synthetic test principals**. They are user-selectable only for the offline demonstration, not a real authentication mechanism.

### Interactive report

Open `docs/index.html` locally in a browser. The static report loads the checked-in `results.js` and allows users to switch queries, identities and retrieval method, inspect source ranks, and verify evidence. There is no server, API key, analytics, or external script dependency. A local web server is also supported:

```bash
python -m http.server 8000 --directory docs
# Open http://localhost:8000
```

### Optional learned embeddings

If a sentence-transformers model is already available **locally**, use the optional adapter:

```bash
python -m pip install -e '.[embeddings]'
python -m secure_rag --model-path /path/to/local/model evaluate --k 3
```

This path requires the optional dependency and is not tested by the default suite. Model downloads are never triggered by the adapter. Different embedding models may need retrieval-threshold calibration.

## Code structure

```text
secure_rag/
  core.py          # ACL boundary, BM25, cosine scoring, RRF, source citations
  encoders.py      # Deterministic dense proxy; optional local model adapter
  evaluation.py    # Ground truth, macro metrics, leakage and quote checks
  __main__.py      # CLI and report export
  data/            # Synthetic tenant policies and annotated query cases
tests/
  test_retrieval.py # Isolation, rank invariance, forged hits and metric tests
docs/
  index.html       # Interactive benchmark dashboard
  results.json     # Machine-readable benchmark results
  results.js       # Local, offline dashboard payload
```

## Reproducibility

The default benchmark is deterministic: stable BLAKE2 feature hashing, lexicographically resolved score ties, a fixed fixture, no randomness, no network activity, and no external API credentials. Run all 15 unit tests with the command above. A fresh evaluation regenerates the two report data files.

## Threat model and production gaps

Covered by this prototype: cross-tenant and cross-role candidate leakage, contamination of lexical calibration by unauthorized corpus records, forged retrieval payloads, citation reauthorization, and irrelevant evidence on a small query set.

Not covered: identity spoofing against real authentication, ACL changes mid-request, shared cache isolation, search-engine metadata or timing side channels, LLM prompt injection, sensitive outputs derived beyond the retrieved content, multi-hop correctness, or concurrent distributed retrieval. A real system should derive principals from verified identity tokens, enforce policy at storage boundaries, partition or permission-filter indexes and caches, audit access, fail closed when policy state is unavailable, and separately evaluate generated statements against cited sources.

---

Built as a reproducible portfolio research project by **Liran Ben-Zion**.
