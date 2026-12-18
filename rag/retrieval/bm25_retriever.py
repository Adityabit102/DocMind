"""BM25 sparse retriever wrapper (keyword/lexical matching)."""

from __future__ import annotations

import re

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from app.config import get_settings

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, so "Problems" matches "problems" and
    "guide?" matches "Guide". LangChain's default is a case-sensitive split()."""
    return _TOKEN.findall(text.lower())


def build_bm25_retriever(chunks: list[Document], k: int | None = None) -> BM25Retriever:
    """Build a BM25 retriever from the in-memory chunk corpus.

    BM25 indexes raw tokens, so it complements dense retrieval on exact terms,
    identifiers, and rare keywords that embeddings tend to blur.
    """
    k = k or get_settings().retrieval_k
    retriever = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)
    retriever.k = k
    return retriever
