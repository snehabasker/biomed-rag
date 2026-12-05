"""BM25 keyword retrieval, and hybrid retrieval that fuses it with the dense retriever.

Why a keyword retriever next to a dense one: a bi-encoder compresses an abstract into one
384-d vector, so rare exact terms (gene names, drug names, numbers such as "IL-6" or "BRCA1")
can get washed out. BM25 matches those terms exactly but knows nothing about synonyms or
paraphrase. The two make different mistakes, so fusing their candidate lists can raise
recall@100, which is the ceiling for everything the cross-encoder does afterwards.

BM25 here is Lucene-style, so the baseline can be checked against published SciFact numbers:
lowercase alphanumeric tokens, Lucene's English stopword list, Porter stemming (PyStemmer),
Lucene's idf `log(1 + (N - df + 0.5) / (df + 0.5))`, and Pyserini's defaults k1 = 0.9, b = 0.4.
The index is a sparse term x document matrix of precomputed BM25 weights, so a query is one
sparse product.

Fusion of the two top-`depth` lists:
* `rrf`: reciprocal rank fusion, `sum 1 / (rrf_k + rank)` with rrf_k = 60. It uses ranks
  only, so it needs no score calibration and has nothing to tune.
* `linear`: min-max normalise each list's scores over its own top `depth`, then
  `alpha * dense + (1 - alpha) * bm25`; a document missing from one list gets 0 there.
  `alpha` is chosen on the dev split (see `evaluate.py`).
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from scipy import sparse

from biomedrag.data import Doc
from biomedrag.retrieve import FIRST_STAGES, FUSIONS, DenseRetriever, Hit, SearchConfig

# Lucene's EnglishAnalyzer default stop set.
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it", "no", "not",
    "of", "on", "or", "such", "that", "the", "their", "then", "there", "these", "they", "this", "to", "was",
    "will", "with"})
_TOKEN = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=1)
def _stemmer():
    import Stemmer

    return Stemmer.Stemmer("porter")


def tokenize(text: str) -> list[str]:
    words = [w for w in _TOKEN.findall(text.lower()) if w not in STOPWORDS]
    return _stemmer().stemWords(words)


class BM25Retriever:
    def __init__(self, docs: list[Doc], k1: float = 0.9, b: float = 0.4):
        self.docs, self.k1, self.b = docs, k1, b
        vocab: dict[str, int] = {}
        rows, cols, tf = [], [], []
        lengths = np.zeros(len(docs), dtype=np.float32)
        for j, d in enumerate(docs):
            toks = tokenize(d.passage)
            lengths[j] = len(toks)
            counts: dict[int, int] = {}
            for t in toks:
                i = vocab.setdefault(t, len(vocab))
                counts[i] = counts.get(i, 0) + 1
            rows += counts.keys()
            cols += [j] * len(counts)
            tf += counts.values()
        self.vocab = vocab
        n = len(docs)
        tf = np.asarray(tf, dtype=np.float32)
        cols_a = np.asarray(cols, dtype=np.int64)
        df = np.bincount(np.asarray(rows, dtype=np.int64), minlength=len(vocab)).astype(np.float32)
        idf = np.log1p((n - df + 0.5) / (df + 0.5))
        avg = float(lengths.mean()) if n else 1.0
        norm = k1 * (1 - b + b * lengths[cols_a] / max(avg, 1e-9))
        weights = idf[np.asarray(rows, dtype=np.int64)] * tf * (k1 + 1) / (tf + norm)
        self.matrix = sparse.csr_matrix((weights, (rows, cols)), shape=(len(vocab), n), dtype=np.float32)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document (repeated query terms count once per occurrence, as in Lucene)."""
        q = np.zeros(len(self.vocab), dtype=np.float32)
        for t in tokenize(query):
            i = self.vocab.get(t)
            if i is not None:
                q[i] += 1.0
        return np.asarray(self.matrix.T @ q).ravel()

    def search(self, queries: list[str], k: int) -> list[list[Hit]]:
        out = []
        for query in queries:
            s = self.scores(query)
            k_eff = min(k, len(self.docs))
            top = np.argpartition(-s, k_eff - 1)[:k_eff] if k_eff else np.zeros(0, dtype=int)
            top = top[np.lexsort((top, -s[top]))]  # score desc, then doc position: deterministic ties
            out.append([Hit(self.docs[i], float(s[i]), "bm25") for i in top if s[i] > 0])
        return out


def _minmax(hits: list[Hit]) -> dict[str, float]:
    if not hits:
        return {}
    s = np.array([h.score for h in hits], dtype=np.float64)
    lo, span = s.min(), s.max() - s.min()
    return {h.doc.id: (float((h.score - lo) / span) if span > 0 else 1.0) for h in hits}


def fuse(dense: list[Hit], lexical: list[Hit], method: str = "rrf", alpha: float = 0.5,
         rrf_k: int = 60) -> list[Hit]:
    """Fuse two ranked lists into one; ties keep dense order first, then BM25 order."""
    if method not in FUSIONS:
        raise ValueError(f"fusion must be one of {FUSIONS}, not {method!r}")
    if method == "linear" and not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], not {alpha}")
    docs = {h.doc.id: h.doc for h in lexical} | {h.doc.id: h.doc for h in dense}
    first_seen = {d: i for i, d in enumerate(dict.fromkeys([h.doc.id for h in dense] + [h.doc.id for h in lexical]))}
    if method == "rrf":
        score: dict[str, float] = {}
        for hits in (dense, lexical):
            for rank, h in enumerate(hits, start=1):
                score[h.doc.id] = score.get(h.doc.id, 0.0) + 1.0 / (rrf_k + rank)
    else:
        nd, nl = _minmax(dense), _minmax(lexical)
        score = {d: alpha * nd.get(d, 0.0) + (1 - alpha) * nl.get(d, 0.0) for d in docs}
    order = sorted(score, key=lambda d: (-score[d], first_seen[d]))
    return [Hit(docs[d], score[d], "hybrid") for d in order]


class HybridRetriever:
    """Dense + BM25, each retrieving `depth` candidates, fused into one list."""

    def __init__(self, dense: DenseRetriever, lexical: BM25Retriever, method: str = "rrf",
                 alpha: float = 0.5, depth: int = 100, rrf_k: int = 60):
        if method not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}, not {method!r}")
        self.dense, self.lexical = dense, lexical
        self.method, self.alpha, self.depth, self.rrf_k = method, alpha, depth, rrf_k

    @property
    def docs(self) -> list[Doc]:
        return self.dense.docs

    @property
    def embeddings(self) -> np.ndarray:
        return self.dense.embeddings

    def search(self, queries: list[str], k: int) -> list[list[Hit]]:
        depth = max(k, self.depth)
        d, lx = self.dense.search(queries, depth), self.lexical.search(queries, depth)
        return [fuse(a, b, self.method, self.alpha, self.rrf_k)[:k] for a, b in zip(d, lx, strict=True)]


def build_first_stage(cfg: SearchConfig, docs: list[Doc], embeddings: np.ndarray | None = None,
                      dense: DenseRetriever | None = None, bm25: BM25Retriever | None = None):
    """The stage-1 retriever a config asks for. Pass already-built parts to reuse them."""
    if cfg.first_stage not in FIRST_STAGES:
        raise ValueError(f"first_stage must be one of {FIRST_STAGES}, not {cfg.first_stage!r}")
    if cfg.first_stage == "bm25":
        return bm25 or BM25Retriever(docs)
    dense = dense or DenseRetriever(cfg.encoder, docs, embeddings)
    if cfg.first_stage == "dense":
        return dense
    return HybridRetriever(dense, bm25 or BM25Retriever(docs), cfg.fusion, cfg.alpha)
