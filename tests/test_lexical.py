import json
import math

import numpy as np
import pytest

from biomedrag import data, registry
from biomedrag.data import Doc
from biomedrag.evaluate import choose_hybrid, stage_configs
from biomedrag.lexical import BM25Retriever, HybridRetriever, build_first_stage, fuse, tokenize
from biomedrag.retrieve import DenseRetriever, Hit, SearchConfig


def _docs(*texts):
    return [Doc(f"d{i}", "", t) for i, t in enumerate(texts, start=1)]


def test_tokenize_drops_stopwords_stems_and_splits_on_punctuation():
    assert tokenize("The statins REDUCED it") == tokenize("statin reduces")  # stopwords + Porter stems
    assert tokenize("IL-6 levels") == ["il", "6", "level"]
    assert tokenize("the of and") == []


def test_bm25_score_matches_hand_computation():
    r = BM25Retriever(_docs("apple banana", "apple", "cherry"), k1=0.9, b=0.4)
    n, df, avg = 3, 2, 4 / 3
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expect = [idf * 1 * 1.9 / (1 + 0.9 * (1 - 0.4 + 0.4 * dl / avg)) for dl in (2, 1)]
    np.testing.assert_allclose(r.scores("apples")[:2], expect, rtol=1e-5)
    assert r.scores("apples")[2] == 0.0
    assert [h.doc.id for h in r.search(["apple"], 10)[0]] == ["d2", "d1"]  # shorter doc wins at equal tf


def test_bm25_ranks_the_rare_exact_term_first_and_skips_non_matches():
    r = BM25Retriever(_docs("BRCA1 mutation breast cancer", "breast cancer screening", "cancer cancer cancer",
                            "vitamin D"))
    hits = r.search(["BRCA1 breast cancer"], 10)[0]
    assert hits[0].doc.id == "d1" and {h.stage for h in hits} == {"bm25"}
    assert "d4" not in [h.doc.id for h in hits]  # zero score is not a hit
    assert r.search(["the of"], 10) == [[]]  # stopword-only query
    assert r.search(["unknownterm"], 10) == [[]]


def _h(ids, start=1.0):
    return [Hit(Doc(i, "", i), start - n * 0.1, "x") for n, i in enumerate(ids)]


def test_rrf_matches_hand_computation_and_rewards_agreement():
    out = fuse(_h(["a", "b", "c"]), _h(["c", "d"]), "rrf", rrf_k=60)
    s = {h.doc.id: h.score for h in out}
    assert s["c"] == pytest.approx(1 / 63 + 1 / 61) and s["a"] == pytest.approx(1 / 61)
    assert [h.doc.id for h in out] == ["c", "a", "b", "d"]  # in both lists -> first; then dense before BM25 tie
    assert {h.stage for h in out} == {"hybrid"}


def test_linear_fusion_endpoints_reproduce_each_input_order():
    dense, lex = _h(["a", "b", "c"]), _h(["c", "d", "a"], start=12.0)
    assert [h.doc.id for h in fuse(dense, lex, "linear", alpha=1.0)][:3] == ["a", "b", "c"]
    assert [h.doc.id for h in fuse(dense, lex, "linear", alpha=0.0)][:3] == ["c", "d", "a"]
    mid = {h.doc.id: h.score for h in fuse(dense, lex, "linear", alpha=0.5)}
    assert mid["a"] == pytest.approx(0.5 * 1.0 + 0.5 * 0.0) and mid["c"] == pytest.approx(0.5 * 0 + 0.5 * 1)


def test_fusion_edge_cases():
    assert fuse([], [], "rrf") == []
    one = fuse(_h(["a"]), [], "linear", alpha=0.3)  # single hit: min-max span 0 -> 1.0, not NaN
    assert [h.doc.id for h in one] == ["a"] and one[0].score == pytest.approx(0.3)
    with pytest.raises(ValueError):
        fuse([], [], "max")
    with pytest.raises(ValueError):
        fuse([], [], "linear", alpha=1.5)
    with pytest.raises(ValueError):
        build_first_stage(SearchConfig(first_stage="sparse"), _docs("x"))


def test_hybrid_retriever_equals_fusing_the_cached_lists(beir_root):
    """evaluate.py fuses cached top-100 lists; that must equal what a deployed HybridRetriever returns."""
    docs = list(data.load("test", beir_root).corpus.values())
    dense, bm25 = DenseRetriever("fake", docs), BM25Retriever(docs)
    for method, alpha in [("rrf", 0.5), ("linear", 0.3)]:
        h = HybridRetriever(dense, bm25, method, alpha, depth=100)
        q = "aspirin myocardial infarction"
        expect = fuse(dense.search([q], 100)[0], bm25.search([q], 100)[0], method, alpha)[:5]
        assert [(x.doc.id, x.score) for x in h.search([q], 5)[0]] == [(x.doc.id, x.score) for x in expect]


def test_labels_and_old_configs_still_mean_dense():
    assert SearchConfig().label == "dense"
    assert SearchConfig(first_stage="bm25", reranker="x/MedCPT", rerank_k=20).label == "bm25+MedCPT@20"
    assert SearchConfig(first_stage="hybrid", fusion="linear", alpha=0.3).label == "hybrid-linear(a=0.3)"
    old = json.loads('{"encoder": "e", "reranker": null, "rerank_k": 0, "top_k": 10}')  # pre-hybrid registry
    assert SearchConfig(**old).first_stage == "dense"
    labels = [c.label for c in stage_configs("e", (0.2, 0.8))]
    assert labels == ["dense", "bm25", "hybrid-rrf", "hybrid-linear(a=0.2)", "hybrid-linear(a=0.8)"]


def test_choose_hybrid_picks_best_dev_and_prefers_rrf_on_ties():
    assert choose_hybrid({"dense": 0.9, "hybrid-rrf": 0.70, "hybrid-linear(a=0.3)": 0.72}) == "hybrid-linear(a=0.3)"
    assert choose_hybrid({"hybrid-linear(a=0.3)": 0.70, "hybrid-rrf": 0.70}) == "hybrid-rrf"


@pytest.fixture
def reg(beir_root, monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("BIOMEDRAG_ARTIFACTS", str(tmp_path / "artifacts"))
    return list(data.load("test", beir_root).corpus.values())


@pytest.mark.parametrize("cfg", [SearchConfig("fake", first_stage="bm25"),
                                 SearchConfig("fake", "fake-ce", 4, first_stage="hybrid", fusion="linear", alpha=0.4)])
def test_bm25_and_hybrid_versions_load_from_the_registry(reg, cfg):
    m = {"ndcg@10": 0.5, "mrr@10": 0.5, "recall@10": 0.9, "recall@100": 0.95}
    v = registry.register(cfg, build_first_stage(cfg, reg), m, m, {"p50_ms": 1.0, "p95_ms": 2.0})
    registry.promote(v)
    out = registry.load_champion().predict(["smoking lung cancer"])
    assert out[0][0]["doc_id"] == "d4"
    assert out[0][0]["stage"] == ("bm25" if cfg.first_stage == "bm25" else "rerank")
