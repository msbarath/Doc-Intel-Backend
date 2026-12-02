"""Structured comparison and clause diff over stored chunks.

Both operations are deterministic and citation-backed — no LLM involved,
so outputs are tables and lists, never free text. Aspects come from detected
section headings (with a "General" fallback); diffs come from
sentence-level sequence alignment with chunk/page provenance.
"""

from __future__ import annotations

import difflib
import logging
import re
import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.exceptions import NotFoundError, ValidationError
from ..models.chunk import DocumentChunk
from ..models.document import Document
from ..schemas.compare import (
    CompareCell,
    CompareDoc,
    CompareResponse,
    CompareRow,
    DiffClause,
    DiffModified,
    DiffResponse,
)
from ..schemas.query import CitationRead

logger = logging.getLogger(__name__)

_GENERAL_ASPECT = "General"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
# Sequence alignment is quadratic-ish: bound inputs so a book-length
# document cannot stall the request path.
_MAX_DIFF_SENTENCES_PER_DOC = 4000
# Minimum SequenceMatcher ratio for a replace-pair to count as a genuine
# modification rather than an unrelated removal + addition.
_MODIFIED_SIMILARITY = 0.6


def _similar_enough(old_text: str, new_text: str) -> bool:
    """Return True when two paired sentences are plausibly the same clause."""
    if old_text == new_text:
        return True
    return (
        difflib.SequenceMatcher(a=old_text, b=new_text, autojunk=False).ratio()
        >= _MODIFIED_SIMILARITY
    )


def _cap_sentences(sentences: list[_Sentence]) -> list[_Sentence]:
    """Truncate sentence lists past the alignment safety bound (logged)."""
    if len(sentences) <= _MAX_DIFF_SENTENCES_PER_DOC:
        return sentences
    logger.warning(
        "Diff input truncated past the alignment safety bound",
        extra={
            "sentences": len(sentences),
            "cap": _MAX_DIFF_SENTENCES_PER_DOC,
            "document_id": str(sentences[0].document_id) if sentences else None,
        },
    )
    return sentences[:_MAX_DIFF_SENTENCES_PER_DOC]


@dataclass(frozen=True)
class _Sentence:
    text: str
    page_number: int | None
    section: str | None
    chunk_id: uuid.UUID
    document_id: uuid.UUID


async def load_owned_documents(
    session: AsyncSession, *, owner_id: uuid.UUID, document_ids: list[uuid.UUID]
) -> list[Document]:
    """Fetch owned documents in request order, or raise 404 naming the gap."""
    rows = await session.execute(
        select(Document).where(Document.owner_id == owner_id, Document.id.in_(document_ids))
    )
    found = {doc.id: doc for doc in rows.scalars().all()}
    missing = [d for d in document_ids if d not in found]
    if missing:
        raise NotFoundError(message=f"Documents not found: {', '.join(str(m) for m in missing)}")
    return [found[d] for d in document_ids]


async def load_document_chunks(
    session: AsyncSession, *, document_ids: list[uuid.UUID]
) -> dict[uuid.UUID, list[DocumentChunk]]:
    """Load chunks per document in chunk_index order."""
    rows = await session.execute(
        select(DocumentChunk)
        .where(DocumentChunk.document_id.in_(document_ids))
        .order_by(DocumentChunk.document_id, DocumentChunk.chunk_index.asc())
    )
    grouped: dict[uuid.UUID, list[DocumentChunk]] = {d: [] for d in document_ids}
    for chunk in rows.scalars().all():
        grouped.setdefault(chunk.document_id, []).append(chunk)
    return grouped


def _excerpt(text: str, cap: int) -> str:
    collapsed = " ".join(text.split())
    return collapsed[:cap]


def _aspect_of(chunk: DocumentChunk) -> str:
    section = (chunk.section or "").strip()
    return section[:120] if section else _GENERAL_ASPECT


_NUMERIC_PREFIX_RE = re.compile(r"^\d{1,3}[.\)]\s+")


def _normalize_aspect(section: str) -> str:
    """Normalize an aspect grouping key (casefold + numeric prefix strip).

    Display labels keep the first-seen raw heading; only grouping is
    normalized so "Introduction" and "INTRODUCTION" land in one row.
    """
    cleaned = _NUMERIC_PREFIX_RE.sub("", section.strip()).casefold().strip()
    return cleaned[:120] if cleaned else _GENERAL_ASPECT


def _sentences_of(chunks: list[DocumentChunk]) -> list[_Sentence]:
    sentences: list[_Sentence] = []
    for chunk in chunks:
        parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(chunk.text) if s.strip()]
        for part in parts:
            sentences.append(
                _Sentence(
                    text=part,
                    page_number=chunk.page_number,
                    section=chunk.section,
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                )
            )
    return sentences


async def build_comparison(
    session: AsyncSession,
    *,
    owner_id: uuid.UUID,
    document_ids: list[uuid.UUID],
    max_chars_per_cell: int = 400,
) -> CompareResponse:
    """Build an aspect x document comparison table with cell citations.

    Raises:
        ValidationError: If fewer than 2 documents are requested, or any
            document is listed twice (self-comparison is meaningless).
        NotFoundError: If any document is unknown or unowned.
    """
    if len(document_ids) < 2:
        raise ValidationError(message="Comparison requires at least 2 documents")
    if len(set(document_ids)) != len(document_ids):
        raise ValidationError(message="Comparison requires distinct documents")
    documents = await load_owned_documents(session, owner_id=owner_id, document_ids=document_ids)
    grouped = await load_document_chunks(session, document_ids=document_ids)
    aspect_keys: list[str] = []
    aspect_display: dict[str, str] = {}
    for doc_id in document_ids:
        for chunk in grouped.get(doc_id, []):
            raw = _aspect_of(chunk)
            key = _normalize_aspect(raw)
            if key not in aspect_display:
                aspect_display[key] = raw
                aspect_keys.append(key)
    if not aspect_keys:
        aspect_keys = [_GENERAL_ASPECT]
        aspect_display.setdefault(_GENERAL_ASPECT, _GENERAL_ASPECT)
    rows: list[CompareRow] = []
    citations: list[CitationRead] = []
    for aspect in aspect_keys:
        cells: list[CompareCell] = []
        for doc in documents:
            match = next(
                (c for c in grouped.get(doc.id, []) if _normalize_aspect(_aspect_of(c)) == aspect),
                None,
            )
            if match is None:
                cells.append(CompareCell(document_id=doc.id, excerpt=""))
                continue
            excerpt = _excerpt(match.text, max_chars_per_cell)
            cells.append(
                CompareCell(
                    document_id=doc.id,
                    excerpt=excerpt,
                    chunk_id=match.id,
                    page_number=match.page_number,
                    section=match.section,
                )
            )
            citations.append(
                CitationRead(
                    chunk_id=match.id,
                    document_id=doc.id,
                    page_number=match.page_number,
                    section=match.section,
                    quote=excerpt[:240],
                )
            )
        rows.append(CompareRow(aspect=aspect_display.get(aspect, aspect), cells=cells))
    return CompareResponse(
        documents=[CompareDoc(id=d.id, filename=d.filename) for d in documents],
        rows=rows,
        citations=citations,
    )


async def build_diff(
    session: AsyncSession,
    *,
    owner_id: uuid.UUID,
    old_document_id: uuid.UUID,
    new_document_id: uuid.UUID,
) -> DiffResponse:
    """Align two documents at sentence level into added/removed/modified lists.

    Raises:
        ValidationError: If both IDs are identical.
        NotFoundError: If either document is unknown or unowned.
    """
    if old_document_id == new_document_id:
        raise ValidationError(message="Diff requires two different documents")
    await load_owned_documents(
        session, owner_id=owner_id, document_ids=[old_document_id, new_document_id]
    )
    grouped = await load_document_chunks(session, document_ids=[old_document_id, new_document_id])
    old_sentences = _cap_sentences(_sentences_of(grouped.get(old_document_id, [])))
    new_sentences = _cap_sentences(_sentences_of(grouped.get(new_document_id, [])))
    matcher = difflib.SequenceMatcher(
        a=[s.text for s in old_sentences],
        b=[s.text for s in new_sentences],
        autojunk=False,
    )
    added: list[DiffClause] = []
    removed: list[DiffClause] = []
    modified: list[DiffModified] = []
    citations: list[CitationRead] = []

    def cite(sentence: _Sentence) -> None:
        citations.append(
            CitationRead(
                chunk_id=sentence.chunk_id,
                document_id=sentence.document_id,
                page_number=sentence.page_number,
                section=sentence.section,
                quote=sentence.text[:240],
            )
        )

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "delete":
            for s in old_sentences[i1:i2]:
                removed.append(
                    DiffClause(text=s.text, page_number=s.page_number, section=s.section)
                )
                cite(s)
        elif tag == "insert":
            for s in new_sentences[j1:j2]:
                added.append(DiffClause(text=s.text, page_number=s.page_number, section=s.section))
                cite(s)
        else:  # replace -> pair only genuinely similar sentences
            old_block = old_sentences[i1:i2]
            new_block = new_sentences[j1:j2]
            for old_s, new_s in zip(old_block, new_block, strict=False):
                if _similar_enough(old_s.text, new_s.text):
                    modified.append(
                        DiffModified(
                            old_text=old_s.text,
                            new_text=new_s.text,
                            old_page=old_s.page_number,
                            new_page=new_s.page_number,
                        )
                    )
                    cite(old_s)
                    cite(new_s)
                else:
                    # Unrelated sentences sharing a block are a removal plus
                    # an addition, not a modification.
                    removed.append(
                        DiffClause(
                            text=old_s.text, page_number=old_s.page_number, section=old_s.section
                        )
                    )
                    cite(old_s)
                    added.append(
                        DiffClause(
                            text=new_s.text, page_number=new_s.page_number, section=new_s.section
                        )
                    )
                    cite(new_s)
            for s in old_block[len(new_block) :]:
                removed.append(
                    DiffClause(text=s.text, page_number=s.page_number, section=s.section)
                )
                cite(s)
            for s in new_block[len(old_block) :]:
                added.append(DiffClause(text=s.text, page_number=s.page_number, section=s.section))
                cite(s)
    return DiffResponse(added=added, removed=removed, modified=modified, citations=citations)


__all__ = [
    "build_comparison",
    "build_diff",
    "load_owned_documents",
    "load_document_chunks",
]
