"""Tests for research-gap synthesis: every claim cited."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import AsyncClient

from app.core.dependencies import get_current_user
from app.core.exceptions import NotFoundError, ValidationError
from app.models.chunk import DocumentChunk
from app.models.document import Document
from app.models.user import User
from app.services.synthesis_service import build_synthesis, classify_sentence


def _make_user() -> User:
    now = datetime.now(UTC)
    user = User(
        email="marie@example.com",
        name="Marie",
        password_hash="argon2$stub",  # noqa: S106 - test fixture constant
        is_active=True,
        is_admin=False,
    )
    user.id = uuid.uuid4()
    user.created_at = now
    user.updated_at = now
    return user


def _make_doc(owner_id: uuid.UUID, name: str) -> Document:
    now = datetime.now(UTC)
    doc = Document(
        owner_id=owner_id,
        filename=name,
        content_type="application/pdf",
        size_bytes=64,
        s3_key=f"documents/{uuid.uuid4().hex}.pdf",
        sha256="4" * 64,
        status="ready",
    )
    doc.id = uuid.uuid4()
    doc.created_at = now
    doc.updated_at = now
    return doc


def _make_chunk(doc_id: uuid.UUID, index: int, text: str, section: str | None) -> DocumentChunk:
    now = datetime.now(UTC)
    chunk = DocumentChunk(
        document_id=doc_id,
        chunk_index=index,
        page_number=index + 1,
        section=section,
        text=text,
        token_count=12,
        qdrant_point_id=uuid.uuid4().hex,
    )
    chunk.id = uuid.uuid4()
    chunk.created_at = now
    chunk.updated_at = now
    return chunk


class _Scalars:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def all(self) -> list[Any]:
        """Return all ORM rows."""
        return self._rows


class _Result:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def scalars(self) -> _Scalars:
        """Wrap rows in a scalars accessor."""
        return _Scalars(self._rows)

    def scalar_one_or_none(self) -> Any | None:
        """Return the single row or None."""
        return self._rows[0] if self._rows else None


class _FakeSession:
    def __init__(self, docs: list[Document], chunks: list[DocumentChunk]) -> None:
        self._docs = docs
        self._chunks = chunks

    async def execute(self, query: Any) -> _Result:
        """Route document vs chunk selects to preset rows (chunks index-ordered)."""
        compiled = str(query)
        if "document_chunks" in compiled:
            ordered = sorted(self._chunks, key=lambda c: (str(c.document_id), c.chunk_index))
            return _Result(ordered)
        return _Result(list(self._docs))


def test_classify_sentence_cues() -> None:
    """Cue lexicons classify; future-work wins ties; plain text is None."""
    assert classify_sentence("We propose a novel filter design.") == "approach"
    assert classify_sentence("However, the method fails on noisy data.") == "limitation"
    assert classify_sentence("Future work should explore sparse variants.") == "gap"
    assert classify_sentence("The sky is blue today.") is None


def test_classify_sentence_word_boundaries() -> None:
    """Substrings inside unrelated words must not trigger cues."""
    # "use" lives inside "abuse"/"reuse"; "present" inside "representation".
    assert classify_sentence("We abuse the system daily.") is None
    assert classify_sentence("The representation shows steady growth.") is None
    assert classify_sentence("We use this method daily.") == "approach"


@pytest.mark.asyncio
async def test_synthesis_themes_and_gaps_cited() -> None:
    """Shared aspects become themes; single-coverage aspects become gaps."""
    user = _make_user()
    doc_a = _make_doc(user.id, "a.pdf")
    doc_b = _make_doc(user.id, "b.pdf")
    chunks = [
        _make_chunk(doc_a.id, 0, "We propose a novel filter. Results are strong.", "Methods"),
        _make_chunk(doc_b.id, 0, "We implement a baseline filter. Results vary.", "Methods"),
        _make_chunk(doc_a.id, 1, "Only here: quantum calibration details.", "Quantum"),
    ]
    response = await build_synthesis(
        _FakeSession([doc_a, doc_b], chunks),  # type: ignore[arg-type]
        owner_id=user.id,
        document_ids=[doc_a.id, doc_b.id],
    )
    assert [d for d in response.documents] == [doc_a.id, doc_b.id]
    assert len(response.themes) == 1
    theme = response.themes[0]
    assert theme.label == "Methods"
    assert theme.document_count == 2
    assert len(theme.citations) == 2
    # Theme citations must each belong to the cited document (provenance).
    assert {c.document_id for c in theme.citations} == {doc_a.id, doc_b.id}
    assert response.common_approaches, "method sentences expected"
    assert all(f.citations for f in response.common_approaches)
    gap_labels = [g.statement for g in response.gaps]
    assert any("Quantum" in s for s in gap_labels)
    # Every claim across sections carries at least one citation.
    for section in response.common_approaches + response.limitations + response.gaps:
        assert section.citations, f"uncited claim: {section.statement}"
    assert response.citations, "top-level evidence list must be non-empty"


@pytest.mark.asyncio
async def test_synthesis_rejects_duplicate_ids() -> None:
    """Synthesizing a document with itself inflates coverage; reject it."""
    user = _make_user()
    doc = _make_doc(user.id, "a.pdf")
    with pytest.raises(ValidationError):
        await build_synthesis(
            _FakeSession([doc], []),  # type: ignore[arg-type]
            owner_id=user.id,
            document_ids=[doc.id, doc.id],
        )


@pytest.mark.asyncio
async def test_synthesis_merges_case_variant_aspects() -> None:
    """'Methods' and 'METHODS' group into one theme with per-doc evidence."""
    user = _make_user()
    doc_a = _make_doc(user.id, "a.pdf")
    doc_b = _make_doc(user.id, "b.pdf")
    chunks = [
        _make_chunk(doc_a.id, 0, "We propose a filter.", "Methods"),
        _make_chunk(doc_b.id, 0, "We implement a filter.", "METHODS"),
    ]
    response = await build_synthesis(
        _FakeSession([doc_a, doc_b], chunks),  # type: ignore[arg-type]
        owner_id=user.id,
        document_ids=[doc_a.id, doc_b.id],
    )
    assert len(response.themes) == 1
    assert response.themes[0].document_count == 2
    assert {c.document_id for c in response.themes[0].citations} == {doc_a.id, doc_b.id}


@pytest.mark.asyncio
async def test_synthesis_keeps_per_document_provenance() -> None:
    """Identical sentences in two docs are independent evidence, not dupes."""
    user = _make_user()
    doc_a = _make_doc(user.id, "a.pdf")
    doc_b = _make_doc(user.id, "b.pdf")
    chunks = [
        _make_chunk(doc_a.id, 0, "We propose a shared filter.", "Methods"),
        _make_chunk(doc_b.id, 0, "We propose a shared filter.", "Methods"),
    ]
    response = await build_synthesis(
        _FakeSession([doc_a, doc_b], chunks),  # type: ignore[arg-type]
        owner_id=user.id,
        document_ids=[doc_a.id, doc_b.id],
    )
    assert {c.document_id for c in response.citations} == {doc_a.id, doc_b.id}


@pytest.mark.asyncio
async def test_synthesis_rejects_single_and_missing() -> None:
    """Single-doc synthesis is 422; unknown docs are 404."""
    user = _make_user()
    doc = _make_doc(user.id, "a.pdf")
    with pytest.raises(ValidationError):
        await build_synthesis(
            _FakeSession([doc], []),  # type: ignore[arg-type]
            owner_id=user.id,
            document_ids=[doc.id],
        )
    with pytest.raises(NotFoundError):
        await build_synthesis(
            _FakeSession([doc], []),  # type: ignore[arg-type]
            owner_id=user.id,
            document_ids=[doc.id, uuid.uuid4()],
        )


@pytest.mark.asyncio
async def test_synthesis_caps_and_empty_corpus() -> None:
    """Section caps hold; chunkless docs yield a valid vacuous response."""
    user = _make_user()
    doc_a = _make_doc(user.id, "a.pdf")
    doc_b = _make_doc(user.id, "b.pdf")
    chunks = [
        _make_chunk(doc_a.id, i, f"We propose method variant {i}.", "Methods") for i in range(6)
    ] + [_make_chunk(doc_b.id, i, f"We implement baseline {i}.", "Methods") for i in range(6)]
    capped = await build_synthesis(
        _FakeSession([doc_a, doc_b], chunks),  # type: ignore[arg-type]
        owner_id=user.id,
        document_ids=[doc_a.id, doc_b.id],
        max_items_per_section=2,
    )
    assert len(capped.common_approaches) <= 2
    assert len(capped.gaps) <= 2
    assert len(capped.themes) <= 2

    empty = await build_synthesis(
        _FakeSession([doc_a, doc_b], []),  # type: ignore[arg-type]
        owner_id=user.id,
        document_ids=[doc_a.id, doc_b.id],
    )
    assert empty.themes == []
    assert empty.common_approaches == []
    assert empty.limitations == []
    assert empty.gaps == []
    assert empty.citations == []
    assert empty.documents == [doc_a.id, doc_b.id]


@pytest.mark.asyncio
async def test_loaders_preserve_order_and_scope() -> None:
    """Shared loaders return request-ordered docs and index-ordered chunks."""
    from app.services.compare_service import load_document_chunks, load_owned_documents

    user = _make_user()
    doc_a = _make_doc(user.id, "a.pdf")
    doc_b = _make_doc(user.id, "b.pdf")
    chunks = [
        _make_chunk(doc_b.id, 1, "second", None),
        _make_chunk(doc_b.id, 0, "first", None),
    ]
    docs = await load_owned_documents(
        _FakeSession([doc_a, doc_b], chunks),  # type: ignore[arg-type]
        owner_id=user.id,
        document_ids=[doc_b.id, doc_a.id],
    )
    assert [d.id for d in docs] == [doc_b.id, doc_a.id]
    grouped = await load_document_chunks(
        _FakeSession([doc_a, doc_b], chunks),  # type: ignore[arg-type]
        document_ids=[doc_b.id],
    )
    assert [c.chunk_index for c in grouped[doc_b.id]] == [0, 1]


@pytest.mark.asyncio
async def test_synthesis_router_auth_and_shape(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Synthesis endpoint needs auth and returns structured sections."""
    import app.api.v1.synthesis as v1
    from app.schemas.synthesis import SynthesisResponse

    doc_id, other = uuid.uuid4(), uuid.uuid4()
    assert (
        await client.post(
            "/api/v1/synthesis/research-gaps",
            json={"document_ids": [str(doc_id), str(other)]},
        )
    ).status_code == 401

    user = _make_user()

    async def _override_user() -> User:
        return user

    async def _stub_synthesis(*args: Any, **kwargs: Any) -> SynthesisResponse:
        return SynthesisResponse(
            documents=[doc_id, other],
            themes=[],
            common_approaches=[],
            limitations=[],
            gaps=[],
            citations=[],
        )

    app.dependency_overrides[get_current_user] = _override_user
    monkeypatch.setattr(v1, "build_synthesis", _stub_synthesis)
    try:
        response = await client.post(
            "/api/v1/synthesis/research-gaps",
            json={"document_ids": [str(doc_id), str(other)]},
        )
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {
            "documents",
            "themes",
            "common_approaches",
            "limitations",
            "gaps",
            "citations",
        }
    finally:
        app.dependency_overrides.pop(get_current_user, None)
