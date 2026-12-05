"""Measure first-stage retrieval (dense, BM25, hybrid) with and without cross-encoder
re-ranking on BEIR SciFact.

* Stage 1: dense and BM25 each retrieve their top 100 per query once. Every hybrid variant
  (RRF, and the weighted blend for each `alpha` in `ALPHAS`) is fused from those two cached
  lists and cut to 100 candidates, so all first stages hand the re-ranker the same number of
  documents. The hybrid variant used downstream is chosen on **dev** nDCG@10.
* Stage 2: for each re-ranked first stage (dense, BM25 and the chosen hybrid) each
  cross-encoder scores the 100 candidates once, and every `rerank_k` in {10, 20, 50, 100}
  reuses the same scores.
* For each (first stage, re-ranker), `rerank_k` is chosen on the **train (dev)** queries:
  the best nDCG@10 among the k whose p95 latency fits the budget, preferring the smaller k
  when within 0.002. If no k fits, the smallest k is kept and flagged `within_budget: false`,
  and the promotion gate will reject it. Only **test** numbers are reported as results.
* Latency is measured per query (stage 1 + re-ranking), on dev queries, on whatever device
  runs the evaluation (the README says which). A first fp32 run chose k by quality alone;
  its most accurate model was 9x over budget and the gate rejected it, which is why latency
  now constrains the choice of k.
"""

from __future__ import annotations

import time

import numpy as np

from biomedrag import data
from biomedrag.lexical import BM25Retriever, build_first_stage, fuse
from biomedrag.metrics import evaluate_run
from biomedrag.retrieve import DenseRetriever, Hit, Reranker, SearchConfig

DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKERS = ("cross-encoder/ms-marco-MiniLM-L6-v2", "ncbi/MedCPT-Cross-Encoder")
RERANK_KS = (10, 20, 50, 100)
ALPHAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
CANDIDATES = 100
TIE_TOLERANCE = 0.002
LATENCY_BUDGET_MS = 250.0  # p95 per query; the registry's promotion gate uses the same default


def choose_k(dev_ndcg: dict[int, float], tol: float = TIE_TOLERANCE, p95_ms: dict[int, float] | None = None,
             budget_ms: float = LATENCY_BUDGET_MS) -> tuple[int, bool]:
    """-> (k, within_budget): the best dev nDCG@10 among the k that fit the latency budget."""
    allowed = {k: v for k, v in dev_ndcg.items() if p95_ms is None or p95_ms[k] <= budget_ms}
    if not allowed:
        return min(dev_ndcg), False
    best = max(allowed.values())
    return min(k for k, v in allowed.items() if v >= best - tol), True


def stage_configs(encoder: str, alphas: tuple[float, ...] = ALPHAS) -> list[SearchConfig]:
    return ([SearchConfig(encoder), SearchConfig(encoder, first_stage="bm25"),
             SearchConfig(encoder, first_stage="hybrid", fusion="rrf")]
            + [SearchConfig(encoder, first_stage="hybrid", fusion="linear", alpha=a) for a in alphas])


def choose_hybrid(dev_ndcg: dict[str, float]) -> str:
    """The hybrid stage label with the best dev nDCG@10; RRF wins ties (it has nothing tuned)."""
    hybrids = {k: v for k, v in dev_ndcg.items() if k.startswith("hybrid")}
    return max(hybrids, key=lambda k: (hybrids[k], k == "hybrid-rrf"))


def _ids(hits) -> list[str]:
    return [h.doc.id for h in hits]


def _stage_hits(cfg: SearchConfig, dense: list[list[Hit]], bm25: list[list[Hit]]) -> list[list[Hit]]:
    if cfg.first_stage == "dense":
        return dense
    if cfg.first_stage == "bm25":
        return bm25
    return [fuse(d, b, cfg.fusion, cfg.alpha)[:CANDIDATES] for d, b in zip(dense, bm25, strict=True)]


def _latency(retriever, rr: Reranker | None, queries: list[str], k: int) -> dict:
    times = []
    for q in queries:
        t0 = time.perf_counter()
        hits = retriever.search([q], max(k, 10))[0]
        if rr is not None:
            rr.rerank(q, hits, k)
        times.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}


def _row(cfg: SearchConfig) -> dict:
    return {"label": cfg.label, "first_stage": cfg.first_stage, "fusion": cfg.fusion, "alpha": cfg.alpha,
            "reranker": cfg.reranker, "rerank_k": cfg.rerank_k}


def evaluate(encoder: str = DEFAULT_ENCODER, rerankers: tuple[str, ...] = DEFAULT_RERANKERS,
             ks: tuple[int, ...] = RERANK_KS, root=None, latency_queries: int = 100,
             budget_ms: float = LATENCY_BUDGET_MS, alphas: tuple[float, ...] = ALPHAS,
             rerank_stages: tuple[str, ...] = ("dense", "bm25", "hybrid")
             ) -> tuple[dict, dict[str, object]]:
    """-> (report, {"dense": DenseRetriever, "bm25": BM25Retriever}) for registering configs."""
    splits = {"dev": data.load("train", root), "test": data.load("test", root)}
    docs = list(splits["dev"].corpus.values())
    dense, bm25 = DenseRetriever(encoder, docs), BM25Retriever(docs)
    models = {name: Reranker(name) for name in rerankers}

    texts = {s: [ds.queries[q] for q in ds.queries] for s, ds in splits.items()}
    raw = {s: (dense.search(texts[s], CANDIDATES), bm25.search(texts[s], CANDIDATES)) for s in splits}

    def score(cfg_hits: dict[str, list[list[Hit]]]) -> dict:
        return {s: evaluate_run({q: _ids(h) for q, h in zip(ds.queries, cfg_hits[s], strict=True)}, ds.qrels)
                for s, ds in splits.items()}

    stages, stage_hits, configs = stage_configs(encoder, alphas), {}, []
    for cfg in stages:
        stage_hits[cfg.label] = {s: _stage_hits(cfg, *raw[s]) for s in splits}
        configs.append({**_row(cfg), **score(stage_hits[cfg.label])})
    hybrid_label = choose_hybrid({c["label"]: c["dev"]["ndcg@10"] for c in configs})
    by_label = {cfg.label: cfg for cfg in stages}
    to_rerank = [by_label[hybrid_label if st == "hybrid" else st] for st in rerank_stages]

    for scfg in to_rerank:
        hits = stage_hits[scfg.label]
        for name, rr in models.items():
            scores = {s: [rr.score(t, h[: max(ks)]) for t, h in zip(texts[s], hits[s], strict=True)]
                      for s in splits}
            for k in ks:
                run = {s: [rr.rerank(t, h, k, scores=sc) for t, h, sc in zip(texts[s], hits[s], scores[s],
                                                                               strict=True)] for s in splits}
                cfg = SearchConfig(encoder, name, k, first_stage=scfg.first_stage, fusion=scfg.fusion,
                                   alpha=scfg.alpha)
                configs.append({**_row(cfg), **score(run)})

    lat_q = list(splits["dev"].queries.values())[:latency_queries]
    first = models[rerankers[0]] if rerankers else None
    _latency(dense, first, lat_q[:5], 10)  # warm-up (CUDA init)
    for c in configs:
        cfg = SearchConfig(encoder, c["reranker"], c["rerank_k"], first_stage=c["first_stage"],
                           fusion=c["fusion"], alpha=c["alpha"])
        retriever = build_first_stage(cfg, docs, dense=dense, bm25=bm25)
        c["latency"] = _latency(retriever, models.get(c["reranker"]), lat_q, c["rerank_k"])

    chosen = []
    for scfg in to_rerank:
        chosen.append(next(c for c in configs if c["label"] == scfg.label))
        for name in rerankers:
            mine = [c for c in configs if c["reranker"] == name and c["first_stage"] == scfg.first_stage
                    and c["fusion"] == scfg.fusion and c["alpha"] == scfg.alpha]
            k, ok = choose_k({c["rerank_k"]: c["dev"]["ndcg@10"] for c in mine}, TIE_TOLERANCE,
                             {c["rerank_k"]: c["latency"]["p95_ms"] for c in mine}, budget_ms)
            chosen.append({**next(c for c in mine if c["rerank_k"] == k), "within_budget": ok})

    from biomedrag.models import device

    report = {
        "dataset": "BEIR SciFact", "corpus_docs": len(docs), "encoder": encoder, "candidates": CANDIDATES,
        "queries": {"dev(train)": len(splits["dev"].queries), "test": len(splits["test"].queries)},
        "device": device(), "latency_budget_p95_ms": budget_ms,
        "bm25": {"k1": bm25.k1, "b": bm25.b, "tokenizer": "lowercase alnum, Lucene English stopwords, Porter"},
        "hybrid_chosen_on_dev": hybrid_label,
        "selection": f"hybrid fusion = best dev nDCG@10 (RRF wins ties); rerank_k = best dev nDCG@10 with "
                     f"dev p95 <= {budget_ms:.0f} ms (ties within {TIE_TOLERANCE} -> smaller k)",
        "configs": configs, "chosen": chosen,
    }
    return report, {"dense": dense, "bm25": bm25}
