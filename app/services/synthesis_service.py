"""Research-gap synthesis over stored chunks: themes, approaches, limits, gaps.

Deterministic and fully cited — every statement carries at least one chunk
citation, so no claim can appear without traceable evidence:

* themes: aspects (section headings) shared by 2+ documents;
* common approaches: sentences with method cues across 2+ documents;
* limitations: sentences with limitation cues;
* gaps: aspects covered by exactly one document, plus explicit
  future-work sentences.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from ..core.exceptions import ValidationError
from ..models.chunk import DocumentChunk
from ..schemas.query import CitationRead
from ..schemas.synthesis import FindingRead, SynthesisResponse, ThemeRead
from .compare_service import load_document_chunks, load_owned_documents

logger = logging.getLogger(__name__)

_GENERAL_ASPECT = "General"
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

_APPROACH_CUES = frozenset(
    "propose|proposes|proposed|implement|implemented|develop|developed|design|designed|"
    "train|trained|evaluate|evaluated|measure|measured|analyze|analyzed|introduce|"
    "introduced|present|presents|presented|apply|applied|use|uses|used|employ|employed|"
    "build|built|create|created".split("|")
)

_LIMITATION_CUES = frozenset(
    "however|although|though|limitation|limitations|limited|fails|fail|failure|"
    "lacks|lack|insufficient|challenge|challenges|challenging|difficult|difficulty|"
    "drawback|drawbacks|weakness|weaknesses|shortcoming|unable|cannot|struggles|"
    "struggle|remains difficult|open problem".split("|")
)

_FUTURE_CUES = frozenset(
    "future work|further research|remains open|unexplored|not yet|needs further|"
    "promising direction|open question|left for future".split("|")
)


@dataclass(frozen=True)
class _Provenance:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    page_number: int | None
    section: str | None


@dataclass(frozen=True)
class _Statement:
    text: str
    provenance: _Provenance


def _sentences(chunk: DocumentChunk) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(chunk.text) if s.strip()]


def _cue_res(cues: frozenset[str]) -> list[re.Pattern[str]]:
    return [re.compile(r"\b" + re.escape(cue) + r"\b") for cue in cues]


_APPROACH_RES = _cue_res(_APPROACH_CUES)
_LIMITATION_RES = _cue_res(_LIMITATION_CUES)
_FUTURE_RES = _cue_res(_FUTURE_CUES)


def _contains_any(lowered: str, patterns: list[re.Pattern[str]]) -> bool:
    # Word boundaries: the cue "use" must not fire inside "because", and
    # "present" must not fire inside "representation".
    return any(pattern.search(lowered) for pattern in patterns)


def classify_sentence(text: str) -> str | None:
    """Classify a sentence as approach, limitation, gap-cue, or None.

    Args:
        text: Single sentence to classify.

    Returns:
        "approach", "limitation", "gap", or None when no cue matches.
        Future-work cues win over limitation cues on overlap.
    """
    lowered = text.lower()
    if _contains_any(lowered, _FUTURE_RES):
        return "gap"
    if _contains_any(lowered, _LIMITATION_RES):
        return "limitation"
    if _contains_any(lowered, _APPROACH_RES):
        return "approach"
    return None


def _cite(statement: _Statement, quote_chars: int = 240) -> CitationRead:
    collapsed = " ".join(statement.text.split())
    return CitationRead(
        chunk_id=statement.provenance.chunk_id,
        document_id=statement.provenance.document_id,
        page_number=statement.provenance.page_number,
        section=statement.provenance.section,
        quote=collapsed[:quote_chars],
    )


_NUMERIC_PREFIX_RE = re.compile(r"^\d{1,3}[.\)]\s+")


def _normalize_aspect(section: str) -> str:
    """Normalize an aspect key so "Introduction" and "INTRODUCTION" join.

    The display label keeps the first-seen raw heading; only the grouping
    key is normalized (casefolded, numeric "1. " prefixes stripped).
    """
    cleaned = _NUMERIC_PREFIX_RE.sub("", section.strip()).casefold().strip()
    return cleaned[:120] if cleaned else _GENERAL_ASPECT


def _aspect_of(chunk: DocumentChunk) -> str:
    section = (chunk.section or "").strip()
    return section[:120] if section else _GENERAL_ASPECT


async def build_synthesis(
    session: AsyncSession,
    *,
    owner_id: uuid.UUID,
    document_ids: list[uuid.UUID],
    max_items_per_section: int = 5,
) -> SynthesisResponse:
    """Synthesize themes, approaches, limitations, and gaps with citations.

    Raises:
        ValidationError: If fewer than 2 documents are requested, or any
            document is listed twice (self-synthesis inflates coverage).
        NotFoundError: If any document is unknown or unowned.
    """
    if len(document_ids) < 2:
        raise ValidationError(message="Synthesis requires at least 2 documents")
    if len(set(document_ids)) != len(document_ids):
        raise ValidationError(message="Synthesis requires distinct documents")
    cap = max(1, min(max_items_per_section, 20))
    await load_owned_documents(session, owner_id=owner_id, document_ids=document_ids)
    grouped = await load_document_chunks(session, document_ids=document_ids)

    aspect_docs: dict[str, set[uuid.UUID]] = {}
    aspect_first: dict[tuple[str, uuid.UUID], _Statement] = {}
    aspect_example: dict[str, _Statement] = {}
    aspect_display: dict[str, str] = {}
    classified: dict[str, list[_Statement]] = {"approach": [], "limitation": [], "gap": []}
    seen_statements: set[tuple[str, uuid.UUID]] = set()
    for doc_id in document_ids:
        for chunk in grouped.get(doc_id, []):
            raw_aspect = _aspect_of(chunk)
            aspect = _normalize_aspect(raw_aspect)
            aspect_docs.setdefault(aspect, set()).add(doc_id)
            if chunk.text.strip():
                statement = _Statement(
                    text=" ".join(chunk.text.split())[:300],
                    provenance=_Provenance(
                        chunk_id=chunk.id,
                        document_id=doc_id,
                        page_number=chunk.page_number,
                        section=chunk.section,
                    ),
                )
                aspect_first.setdefault((aspect, doc_id), statement)
                aspect_example.setdefault(aspect, statement)
                aspect_display.setdefault(aspect, raw_aspect)
            for sentence in _sentences(chunk):
                # Dedupe per (sentence, document): the same sentence in a
                # second document is independent evidence with its own
                # provenance, not a duplicate to drop.
                key = (sentence.lower(), doc_id)
                if key in seen_statements:
                    continue
                kind = classify_sentence(sentence)
                if kind is None:
                    continue
                seen_statements.add(key)
                classified[kind].append(
                    _Statement(
                        text=sentence,
                        provenance=_Provenance(
                            chunk_id=chunk.id,
                            document_id=doc_id,
                            page_number=chunk.page_number,
                            section=chunk.section,
                        ),
                    )
                )

    citations: list[CitationRead] = []
    themes: list[ThemeRead] = []
    for aspect in sorted(aspect_docs):
        covering = aspect_docs[aspect]
        if len(covering) < 2 or aspect not in aspect_example:
            continue
        theme_cites = [
            _cite(aspect_first[(aspect, doc_id)])
            for doc_id in sorted(covering, key=str)
            if (aspect, doc_id) in aspect_first
        ]
        if not theme_cites:
            continue
        citations.extend(theme_cites)
        themes.append(
            ThemeRead(
                label=aspect_display.get(aspect, aspect),
                summary=f"Covered by {len(covering)} of {len(document_ids)} documents.",
                document_count=len(covering),
                citations=theme_cites,
            )
        )
        if len(themes) >= cap:
            break

    def findings(kind: str) -> list[FindingRead]:
        items: list[FindingRead] = []
        for statement in classified[kind][:cap]:
            cite = _cite(statement)
            citations.append(cite)
            items.append(FindingRead(statement=statement.text, kind=kind, citations=[cite]))
        return items

    gaps: list[FindingRead] = findings("gap")
    # Single-coverage aspects are structural gaps: explored in only one doc.
    for aspect in sorted(aspect_docs):
        if len(gaps) >= cap:
            break
        if len(aspect_docs[aspect]) == 1 and aspect in aspect_example:
            example = aspect_example[aspect]
            cite = _cite(example)
            citations.append(cite)
            display = aspect_display.get(aspect, aspect)
            gaps.append(
                FindingRead(
                    statement=f"Only one document covers '{display}': {example.text[:160]}",
                    kind="gap",
                    citations=[cite],
                )
            )

    return SynthesisResponse(
        documents=list(document_ids),
        themes=themes,
        common_approaches=findings("approach"),
        limitations=findings("limitation"),
        gaps=gaps,
        citations=citations,
    )


__all__ = ["build_synthesis", "classify_sentence"]
