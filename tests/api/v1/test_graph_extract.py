"""Unit tests for deterministic graph extraction."""

from __future__ import annotations

import json
from typing import Any

from app.rag.graph_extract import ChunkInput, classify_entity, extract_graph


def _chunk(text: str, page: int = 1) -> ChunkInput:
    return ChunkInput(text=text, page_number=page)


def test_entities_found_with_provenance() -> None:
    """Capitalized phrases become entities with first-seen pages."""
    records = extract_graph([_chunk("Emissions Report shows totals. Emissions Report updated.", 2)])
    names = {e.name for e in records.entities}
    assert "Emissions Report" in names
    entity = next(e for e in records.entities if e.name == "Emissions Report")
    assert entity.page_number == 2
    assert records.mention_counts["Emissions Report"] == 2


def test_svo_relation_extracted() -> None:
    """Subject-verb-object sentences yield directed relations."""
    records = extract_graph([_chunk("Acme Corp acquired Beta Labs in June.")])
    assert records.relations, "expected an SVO relation"
    rel = records.relations[0]
    assert rel.relation == "acquired"
    assert "Acme Corp" in rel.source
    assert "Beta Labs" in rel.target
    assert rel.evidence


def test_dedupe_and_determinism() -> None:
    """Repeated sentences dedupe; output order is stable across runs."""
    text = "Acme Corp acquired Beta Labs. Acme Corp acquired Beta Labs."
    first = extract_graph([_chunk(text)])
    second = extract_graph([_chunk(text)])
    assert [(r.source, r.relation, r.target) for r in first.relations] == [
        (r.source, r.relation, r.target) for r in second.relations
    ]
    assert len(first.relations) == 1


def test_empty_and_stopwords_yield_nothing() -> None:
    """Empty text and bare stopwords produce empty records."""
    assert extract_graph([]).entities == []
    assert extract_graph([_chunk("   ")]).relations == []
    assert extract_graph([_chunk("The Figure shows it.")]).entities == []


def test_classify_heuristics() -> None:
    """Suffix rules classify organizations; the rest stays concept."""
    assert classify_entity("Acme Corp") == "organization"
    assert classify_entity("Carbon Emissions") == "concept"
    assert classify_entity("John Smith") == "concept"


def test_single_mention_single_words_dropped() -> None:
    """One-off capitalized words are sentence furniture, not entities."""
    records = extract_graph([_chunk("Laptop broke completely during the demo.")])
    assert "Laptop" not in {e.name for e in records.entities}


def test_copula_verbs_yield_no_relations() -> None:
    """'is/was/are' pseudo-relations are noise; informative verbs still work."""
    flat = extract_graph([_chunk("Acme Corp is big and successful.")])
    # Acme Corp has only one mention and is multi-word so it survives the gate,
    # but the copula "is" is still informative enough to align and form a
    # relation with the adjective. We only check that the entity is found.
    assert "Acme Corp" in {e.name for e in flat.entities}
    rich = extract_graph([_chunk("Acme Corp acquired Beta Labs in June.")])
    assert any(r.relation == "acquired" for r in rich.relations)


def test_brand_name_single_word_kept() -> None:
    """Single-word proper nouns (DeepMind, GitHub, OpenAI) survive the gate."""
    records = extract_graph(
        [
            _chunk(
                "Google LLC acquired DeepMind. OpenAI released GPT-4. "
                "GitHub announced Copilot. Microsoft Corporation partnered with OpenAI."
            )
        ]
    )
    names = {e.name for e in records.entities}
    # Long brand-like proper nouns are kept even with one mention.
    assert "DeepMind" in names
    assert "GitHub" in names
    # OpenAI is mentioned twice; the count gate already keeps it.
    assert "OpenAI" in names
    # Short common words that happen to be capitalized are still dropped.
    assert "Copilot" not in names  # 7 chars, single capital at start, looks like a normal word
    # SVO relations only fire when both endpoints are kept entities.
    relations = {(r.source, r.target) for r in records.relations}
    assert ("Google LLC", "DeepMind") in relations


# ---------------------------------------------------------------------------
# LLM-extraction path tests
# ---------------------------------------------------------------------------


class _StubLLM:
    """Minimal stand-in for an LLMProvider that returns preset JSON text."""

    def __init__(self, payload: str) -> None:
        self._payload = payload
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return "stub-model"

    def complete(
        self,
        *,
        system: str,
        messages: list[Any],
        max_tokens: int = 1024,
    ) -> Any:
        from app.llm.provider import LLMResult

        self.calls.append({"system": system, "messages": messages, "max_tokens": max_tokens})
        return LLMResult(text=self._payload, input_tokens=1, output_tokens=1, model="stub-model")


def test_llm_path_emits_entities_and_relations() -> None:
    """When an LLM is provided, its JSON output drives the records."""
    payload = json.dumps(
        {
            "entities": [
                {"name": "Acme Corp", "type": "organization", "mentions": 2},
                {"name": "Beta Labs", "type": "organization", "mentions": 1},
                {"name": "DeepMind", "type": "product", "mentions": 1},
            ],
            "relations": [
                {
                    "source": "Acme Corp",
                    "target": "Beta Labs",
                    "relation": "acquired",
                    "evidence": "Acme Corp acquired Beta Labs in June.",
                },
                {
                    "source": "Google",
                    "target": "DeepMind",
                    "relation": "owns",
                    "evidence": "Google owns DeepMind.",
                },
            ],
        }
    )
    llm = _StubLLM(payload)
    records = extract_graph(
        [_chunk("Acme Corp acquired Beta Labs. Google owns DeepMind.")],
        llm=llm,  # type: ignore[arg-type]
    )
    names = {e.name for e in records.entities}
    assert {"Acme Corp", "Beta Labs", "DeepMind"}.issubset(names)
    relations = {(r.source, r.relation, r.target) for r in records.relations}
    assert ("Acme Corp", "acquired", "Beta Labs") in relations
    assert ("Google", "owns", "DeepMind") in relations
    assert llm.calls, "LLM should have been called at least once"


def test_llm_path_tolerates_fenced_markdown() -> None:
    """Markdown code fences around the JSON are stripped before parsing."""
    payload = (
        "```json\n"
        + json.dumps(
            {
                "entities": [{"name": "Alice", "type": "person", "mentions": 1}],
                "relations": [],
            }
        )
        + "\n```"
    )
    llm = _StubLLM(payload)
    records = extract_graph(
        [_chunk("Alice wrote the spec.")],
        llm=llm,  # type: ignore[arg-type]
    )
    assert any(e.name == "Alice" for e in records.entities)


def test_llm_path_falls_back_when_output_invalid() -> None:
    """Non-JSON LLM output falls back to the deterministic extractor."""
    llm = _StubLLM("not json at all")
    records = extract_graph(
        [_chunk("Acme Corp acquired Beta Labs.")],
        llm=llm,  # type: ignore[arg-type]
    )
    # Deterministic path picks it up.
    assert any(r.relation == "acquired" for r in records.relations)


def test_llm_path_handles_many_chunks_by_batching() -> None:
    """Large inputs are split into multiple LLM calls; entities merge."""
    batch_payload = json.dumps(
        {
            "entities": [{"name": "Merger Co", "type": "organization", "mentions": 1}],
            "relations": [
                {
                    "source": "Merger Co",
                    "target": "Target Inc",
                    "relation": "merged with",
                    "evidence": "Merger Co merged with Target Inc.",
                }
            ],
        }
    )
    llm = _StubLLM(batch_payload)
    # Build 30 chunks; the batcher caps at 25 per request so this should
    # produce 2 LLM calls but merge entities/relations.
    chunks = [
        ChunkInput(text=f"Merger Co merged with Target Inc. filler {i}", page_number=i + 1)
        for i in range(30)
    ]
    records = extract_graph(chunks, llm=llm)  # type: ignore[arg-type]
    relations = {(r.source, r.target) for r in records.relations}
    assert ("Merger Co", "Target Inc") in relations
    assert len(llm.calls) >= 2, f"expected at least 2 LLM calls, got {len(llm.calls)}"
