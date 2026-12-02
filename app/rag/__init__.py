"""RAG building blocks for Phase 2: extraction, chunking, embeddings."""

from __future__ import annotations

from .chunking import ChunkRecord, chunk_pages, estimate_tokens
from .citations import Citation, build_citations, format_context
from .embeddings import EmbeddingsProvider, HashEmbeddings, SentenceTransformerEmbeddings
from .extraction import ExtractedPage, extract_pages
from .graph_extract import (
    ChunkInput,
    ExtractedEntity,
    ExtractedRelation,
    GraphRecords,
    classify_entity,
    extract_graph,
)
from .prompts import NOT_FOUND_ANSWER, SYSTEM_PROMPT, user_prompt
from .reranker import RerankedChunk, keyword_overlap, rerank
from .retriever import ScoredChunk, retrieve_chunks

__all__ = [
    "ChunkRecord",
    "chunk_pages",
    "estimate_tokens",
    "Citation",
    "build_citations",
    "format_context",
    "EmbeddingsProvider",
    "HashEmbeddings",
    "SentenceTransformerEmbeddings",
    "ExtractedPage",
    "extract_pages",
    "ChunkInput",
    "ExtractedEntity",
    "ExtractedRelation",
    "GraphRecords",
    "classify_entity",
    "extract_graph",
    "NOT_FOUND_ANSWER",
    "SYSTEM_PROMPT",
    "user_prompt",
    "RerankedChunk",
    "keyword_overlap",
    "rerank",
    "ScoredChunk",
    "retrieve_chunks",
]
