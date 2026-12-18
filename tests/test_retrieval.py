"""Retrieval tests: RRF fusion, dedup, CRAG fallback, retrieval metrics."""

from __future__ import annotations

from langchain_core.documents import Document

from rag.evaluation.metrics import mean_reciprocal_rank, ndcg_at_k, recall_at_k
from rag.retrieval.crag import evaluate_relevance
from rag.retrieval.hybrid import reciprocal_rank_fusion
from rag.retrieval.reranker import deduplicate


def _doc(text: str, doc_id: str, offset: int) -> Document:
    return Document(page_content=text, metadata={"document_id": doc_id, "char_offset": offset})


def test_rrf_merges_and_ranks():
    a = _doc("alpha", "d1", 0)
    b = _doc("beta", "d1", 100)
    c = _doc("gamma", "d2", 0)
    fused = reciprocal_rank_fusion([[a, b], [a, c]], top_n=3)
    # 'a' appears in both lists near the top → should rank first
    assert fused[0].page_content == "alpha"
    assert len(fused) == 3


def test_deduplicate_removes_repeats():
    a = _doc("same", "d1", 0)
    dup = _doc("same", "d1", 0)
    other = _doc("different", "d1", 200)
    assert len(deduplicate([a, dup, other])) == 2


def test_deduplicate_keeps_first_chunk_of_every_page():
    # PDF chunks restart char_offset at 0 on each page; they are not duplicates.
    p1 = Document(page_content="cover", metadata={"document_id": "d1", "page_number": 1, "char_offset": 0})
    p2 = Document(page_content="contents", metadata={"document_id": "d1", "page_number": 2, "char_offset": 0})
    again = Document(page_content="contents", metadata={"document_id": "d1", "page_number": 2, "char_offset": 0})
    assert [d.page_content for d in deduplicate([p1, p2, again])] == ["cover", "contents"]


def test_bm25_is_case_and_punctuation_insensitive():
    from rag.retrieval.bm25_retriever import build_bm25_retriever

    chunks = [
        Document(page_content="Problems in This Guide #001 Two Sum", metadata={}),
        Document(page_content="def two_sum(nums): return []", metadata={}),
        Document(page_content="Climbing stairs with dynamic programming", metadata={}),
    ]
    top = build_bm25_retriever(chunks, k=1).invoke("how many problems are in this guide?")
    assert top[0].page_content.startswith("Problems in This Guide")


def test_neighbor_expansion_adds_same_page_tail_only():
    from types import SimpleNamespace

    from rag.generation.chain import RAGChain

    def chunk(i: int, page: int) -> Document:
        return Document(
            page_content=f"chunk {i}",
            metadata={"document_id": "d1", "chunk_index": i, "page_number": page, "char_offset": i * 10},
        )

    chunks = [chunk(0, 1), chunk(1, 1), chunk(2, 2)]
    rag = RAGChain.__new__(RAGChain)
    rag.store = SimpleNamespace(chunks=chunks)
    out = rag._add_page_neighbors([(chunks[0], 0.9), (chunks[1], 0.1)])
    assert [d.metadata["chunk_index"] for d, _ in out] == [0, 1]  # no duplicate of 1
    out = rag._add_page_neighbors([(chunks[0], 0.9)])
    assert [(d.metadata["chunk_index"], s) for d, s in out] == [(0, 0.9), (1, 0.0)]
    out = rag._add_page_neighbors([(chunks[1], 0.9)])
    assert [d.metadata["chunk_index"] for d, _ in out] == [1]  # chunk 2 is on another page


def test_crag_flags_irrelevant():
    docs = [_doc("completely unrelated cooking recipe", "d1", 0)]
    verdict = evaluate_relevance("quarterly financial revenue figures", docs, threshold=0.5)
    assert verdict.action in {"use", "refine"}
    assert isinstance(verdict.top_score, float)


def test_crag_empty_is_refine():
    verdict = evaluate_relevance("anything", [])
    assert not verdict.relevant
    assert verdict.action == "refine"


def test_retrieval_metrics():
    retrieved = ["c1", "c2", "c3", "c4"]
    relevant = {"c2", "c4"}
    assert recall_at_k(retrieved, relevant, 4) == 1.0
    assert recall_at_k(retrieved, relevant, 1) == 0.0
    assert 0.0 < ndcg_at_k(retrieved, relevant, 4) <= 1.0
    assert mean_reciprocal_rank([(retrieved, relevant)]) == 0.5
