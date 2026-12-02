"""Lightweight re-ranking: vector score fused with keyword overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .retriever import ScoredChunk

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")

_STOPWORDS = frozenset(
    "the,a,an,and,or,for,with,from,that,this,what,when,where,which,who,how,why,"
    "does,are,was,were,has,have,had,will,would,can,could,should,there,their,its,"
    "into,about,than,then".split(",")
)


def keyword_overlap(question: str, text: str) -> float:
    """Fraction of distinctive question tokens present in the chunk text."""
    q_terms = {t for t in _TOKEN_RE.findall(question.lower()) if t not in _STOPWORDS}
    if not q_terms:
        return 0.0
    text_terms = set(_TOKEN_RE.findall(text.lower()))
    return len(q_terms & text_terms) / len(q_terms)


@dataclass(frozen=True)
class RerankedChunk:
    """A chunk with fused vector + keyword score."""

    chunk: ScoredChunk
    rerank_score: float


def rerank(question: str, candidates: list[ScoredChunk], *, top_n: int = 4) -> list[RerankedChunk]:
    """Fuse cosine similarity (70%) with keyword overlap (30%) and take top-n.

    Args:
        question: The user's question.
        candidates: Vector-ordered retrieval candidates.
        top_n: Maximum chunks to keep (1-20).

    Returns:
        Re-ordered chunks, best first; empty input yields [].
    """
    bounded = max(1, min(top_n, 20))
    ranked = [
        RerankedChunk(
            # Clamp at zero: normalized cosine can dip negative, which would
            # otherwise poison the NOT_FOUND_THRESHOLD comparison downstream.
            chunk=c,
            rerank_score=max(0.0, 0.7 * c.score + 0.3 * keyword_overlap(question, c.text)),
        )
        for c in candidates
    ]
    ranked.sort(key=lambda r: r.rerank_score, reverse=True)
    return ranked[:bounded]


__all__ = ["RerankedChunk", "keyword_overlap", "rerank"]
