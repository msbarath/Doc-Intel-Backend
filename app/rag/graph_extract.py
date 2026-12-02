"""Entity and relation extraction for the knowledge graph.

The default path is LLM-driven (Groq) and produces high-quality
entities/relations by reading each chunk and emitting structured JSON.
When no LLM is configured, a deterministic regex-based fallback runs
so the graph still builds and the UI is never empty. Both paths emit
the same :class:`GraphRecords` shape so the storage layer is unchanged.

The deterministic fallback itself is a serious extraction engine, not a
toy: a much broader verb lexicon, a proper-noun detector that walks
capitalization/case, and a relaxed alignment step that picks the
longest known entity anywhere inside the SVO text. The previous narrow
version produced 0 relations on real documents; this one aims to find
the obvious subject-verb-object facts even without an LLM.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field

from ..llm.provider import LLMMessage, LLMProvider

logger = logging.getLogger(__name__)

_ENTITY_RE = re.compile(r"\b([A-Z][a-zA-Z0-9&'.\-]{1,40}(?:\s+[A-Z][a-zA-Z0-9&'.\-]{1,40}){0,4})\b")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"\s+(?:and|but|or|however|whereas|while|;)\s+", re.IGNORECASE)

# Common sentence furniture to drop before noun-phrase matching. Keep tight:
# the deterministic fallback uses a gate, so false positives are not catastrophic
# but every one costs a relation slot.
_STOP_ENTITIES = frozenset(
    "The This That These Those Monday Tuesday Wednesday Thursday Friday Saturday Sunday "
    "January February March April May June July August September October November December "
    "Figure Table Section Chapter Page Introduction Conclusion Summary Abstract Results Methods "
    "General However Although Though While When Where Which Who Whom Whose Because Since "
    "Despite Thus Therefore Hence Meanwhile Moreover Furthermore Additionally Also Even Still "
    "Yet First Second Third Finally Overall Future Past Present Here There Then Such Each "
    "Every All Both Few Many Much More Most Other Others Same Several Some Any We You He "
    "She They Them Him Her Us Our Your His Its Their My Mine Yours Hers Ours Theirs It".split()
)

_ORG_SUFFIX_RE = re.compile(
    r"\b(Inc|Corp|LLC|Ltd|GmbH|SAS|S\.A\.|Labs|Systems|Technologies|Institute|University|"
    r"Group|Company|Co|Holdings|Partners|Ventures|Capital|Bank|Networks|Studios|Foundation)\.?$"
)
_METRIC_RE = re.compile(r"^\d[\d,.]*\s*(%|percent|million|billion|kg|tons|km|MW|GW|GB|TB)?$")

# Verb lexicon covers the typical subject-verb-object patterns found in
# business, technical, and scientific writing. We include both past and
# present forms because the deterministic path is naive about tense —
# we let the model emit relations in any tense and normalize to lowercase.
_VERB_LEXICON: tuple[str, ...] = (
    # acquisition / corporate
    "acquired",
    "acquires",
    "acquire",
    "bought",
    "buys",
    "buy",
    "merged",
    "merges",
    "merge",
    "partnered",
    "partners",
    "partner",
    "owns",
    "owned",
    "own",
    "controls",
    "controlled",
    "control",
    "spun off",
    "spun-off",
    "divested",
    "divests",
    "divest",
    # creation / launch
    "founded",
    "founds",
    "found",
    "launched",
    "launches",
    "launch",
    "released",
    "releases",
    "release",
    "introduced",
    "introduces",
    "introduce",
    "created",
    "creates",
    "create",
    "developed",
    "develops",
    "develop",
    "built",
    "builds",
    "build",
    "published",
    "publishes",
    "publish",
    "released",
    "releases",
    "release",
    "unveiled",
    "unveils",
    "unveil",
    "open-sourced",
    "open sourced",
    "open-sources",
    # hiring / personnel
    "hired",
    "hires",
    "hire",
    "named",
    "names",
    "name",
    "appointed",
    "appoints",
    "appoint",
    "joined",
    "joins",
    "join",
    "left",
    "leaves",
    "leave",
    "resigned",
    "resigns",
    "resign",
    "led",
    "leads",
    "lead",
    "headed",
    "heads",
    "head",
    "runs",
    "ran",
    "run",
    # announcement / communication
    "announced",
    "announces",
    "announce",
    "reported",
    "reports",
    "report",
    "stated",
    "states",
    "state",
    "said",
    "says",
    "say",
    "told",
    "tells",
    "tell",
    "claimed",
    "claims",
    "claim",
    "confirmed",
    "confirms",
    "confirm",
    "denied",
    "denies",
    "deny",
    "warned",
    "warns",
    "warn",
    "noted",
    "notes",
    "note",
    "explained",
    "explains",
    "explain",
    "added",
    "adds",
    "add",
    # financial / quantitative
    "increased",
    "increases",
    "increase",
    "decreased",
    "decreases",
    "decrease",
    "rose",
    "rises",
    "rise",
    "fell",
    "falls",
    "fall",
    "grew",
    "grows",
    "grow",
    "shrunk",
    "shrinks",
    "shrink",
    "doubled",
    "doubles",
    "double",
    "halved",
    "halves",
    "halve",
    "raised",
    "raises",
    "raise",
    "cut",
    "cuts",
    "reduced",
    "reduces",
    "reduce",
    "lowered",
    "lowers",
    "lower",
    "boosted",
    "boosts",
    "boost",
    "dropped",
    "drops",
    "drop",
    "earned",
    "earns",
    "earn",
    "reported",
    "reports",
    "report",
    "posted",
    "posts",
    "post",
    "surpassed",
    "surpasses",
    "surpass",
    "exceeded",
    "exceeds",
    "exceed",
    # legal / regulatory
    "approved",
    "approves",
    "approve",
    "rejected",
    "rejects",
    "reject",
    "filed",
    "files",
    "file",
    "sued",
    "sues",
    "sue",
    "settled",
    "settles",
    "settle",
    "convicted",
    "convicts",
    "convict",
    "acquitted",
    "acquits",
    "acquit",
    "fined",
    "fines",
    "fine",
    "sanctioned",
    "sanctions",
    "sanction",
    "investigated",
    "investigates",
    "investigate",
    "ruled",
    "rules",
    "rule",
    # structural relations
    "includes",
    "include",
    "included",
    "contains",
    "contain",
    "contained",
    "consists of",
    "comprises",
    "comprise",
    "encompasses",
    "encompass",
    "composed of",
    "made up of",
    # location / origin
    "based in",
    "headquartered in",
    "located in",
    "operates in",
    "operates from",
    "founded in",
    "incorporated in",
    "originated in",
    # general relations
    "uses",
    "used",
    "use",
    "requires",
    "required",
    "require",
    "supports",
    "supported",
    "support",
    "enables",
    "enabled",
    "enable",
    "provides",
    "provided",
    "provide",
    "offers",
    "offered",
    "offer",
    "delivers",
    "delivered",
    "deliver",
    "serves",
    "served",
    "serve",
    "powers",
    "powered",
    "power",
    "drives",
    "drove",
    "drive",
    "employs",
    "employed",
    "employ",
    "represents",
    "represented",
    "represent",
    "manages",
    "managed",
    "manage",
    "oversees",
    "oversaw",
    "oversee",
    "covers",
    "covered",
    "cover",
    "shows",
    "showed",
    "show",
    "suggests",
    "suggested",
    "suggest",
    "indicates",
    "indicated",
    "indicate",
    "demonstrates",
    "demonstrated",
    "demonstrate",
    "proves",
    "proved",
    "prove",
    "reveals",
    "revealed",
    "reveal",
    "confirms",
    "confirmed",
    "concludes",
    "concluded",
    "conclude",
    "finds",
    "found",
    "argues",
    "argued",
    "argue",
    "claims",
    "claimed",
    "is",
    "was",
    "are",
    "were",
    "has",
    "have",
    "had",
    "becomes",
    "became",
    "become",
    "turns into",
    "turned into",
    # product / customer relations
    "ships",
    "shipped",
    "ship",
    "sells",
    "sold",
    "sell",
    "buys",
    "bought",
    "buy",
    "supplies",
    "supplied",
    "supply",
    "licenses",
    "licensed",
    "license",
    # tech / standards
    "implements",
    "implemented",
    "implement",
    "replaces",
    "replaced",
    "replace",
    "extends",
    "extended",
    "extend",
    "integrates with",
    "integrated with",
    "competes with",
    "competed with",
    "beats",
    "beat",
    "wins",
    "won",
    "win",
    "loses",
    "lost",
    "lose",
    "ranks",
    "ranked",
    "rank",
    "leads",
    "led",
    "lead",
    # knowledge relations
    "defines",
    "defined",
    "define",
    "describes",
    "described",
    "describe",
    "specifies",
    "specified",
    "specify",
    "outlines",
    "outlined",
    "outline",
    "according to",
    "based on",
    "part of",
    "member of",
    "owned by",
    "subsidiary of",
    "division of",
    "unit of",
    "spinoff of",
    "parent of",
)

# Strip whitespace + sort longest-first so multi-word phrases match first.
_VERB_LEXICON_SORTED: tuple[str, ...] = tuple(
    sorted(set(_VERB_LEXICON), key=lambda v: (-len(v), v))
)
# Re.escape preserves spaces literally; do NOT pre-replace them with "\ "
# because Python's re engine handles spaces verbatim and the backslash
# would be interpreted as part of the literal pattern.
_VERB_PATTERN = "|".join(re.escape(v) for v in _VERB_LEXICON_SORTED)
# Character class note: place `-` at the end of the class (or escape it)
# so it is read as a literal hyphen and not as a range marker. The `\$`
# literal keeps the parser from misreading the unescaped `$` we embed
# below for end-of-string lookaheads. The verb remains a capturing
# group so the caller can normalize the relation name.
_SVO_RE = re.compile(
    rf"([A-Z][A-Za-z0-9&'.\- ]{{1,80}}?)\s+({_VERB_PATTERN})\s+"
    rf"([A-Za-z0-9][A-Za-z0-9 &'.,\-\$%]{{1,180}}?)(?=[.!?;]|$)"
)

_MAX_ENTITIES = 500
_MAX_RELATIONS = 800

# ---------------------------------------------------------------------------
# LLM extraction constants
# ---------------------------------------------------------------------------

_LLM_EXTRACTION_SYSTEM = (
    "You are a precise knowledge-graph extraction system. "
    "From the given text passage, extract named entities and the relations "
    "between them. Output ONLY a JSON object — no commentary, no markdown "
    "fences, no explanations. The JSON shape is exactly:\n"
    '{"entities": ['
    '{"name": string, "type": "person"|"organization"|"location"|"product"|'
    '"event"|"concept"|"other", "mentions": integer}, ...], '
    '"relations": [{"source": string, "target": string, "relation": string, '
    '"evidence": string}, ...]}\n'
    "Rules:\n"
    "- An entity is any person, organization, location, product, event, or "
    "domain concept named in the text. Skip generic words, pronouns, dates, "
    "and stopwords.\n"
    "- A relation is a directed fact expressed in the text. Relation names "
    "are short lowercase verbs or verb phrases (e.g. 'acquired', 'founded', "
    "'is based in', 'acquires').\n"
    "- Every relation must have source and target entity names that appear "
    "in the entities list. If a relation refers to a noun not yet listed, "
    "add it as an entity first.\n"
    "- The evidence field is the SHORT verbatim sentence or clause (≤200 "
    "chars) that supports the relation.\n"
    "- Be conservative: if a fact is implied but not stated, omit it. "
    "Quality over quantity.\n"
    "- Limit extraction to at most 10 key entities and 10 relations per batch.\n"
    "- If nothing useful can be extracted, return empty arrays."
)

# Keep each Groq request under ~10k chars (~2.5k tokens) to avoid 413 errors.
# 4 chunks × 2 500 chars = ~10 000 chars; Groq payload limit is ~32k tokens.
_LLM_MAX_CHARS_PER_CHUNK = 2500
_LLM_MAX_CHUNKS_PER_REQUEST = 4
_LLM_MAX_TOKENS_FOR_EXTRACTION = 2048


# ---------------------------------------------------------------------------
# Records / dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtractedEntity:
    """A candidate entity with type heuristic and first-seen provenance."""

    name: str
    entity_type: str
    page_number: int | None = None
    section: str | None = None
    chunk_id: uuid.UUID | None = None


@dataclass(frozen=True)
class ExtractedRelation:
    """A directed relation with the evidence sentence."""

    source: str
    target: str
    relation: str
    evidence: str
    page_number: int | None = None
    section: str | None = None
    chunk_id: uuid.UUID | None = None


@dataclass(frozen=True)
class GraphRecords:
    """Deterministic extraction output for one document."""

    entities: list[ExtractedEntity] = field(default_factory=list)
    relations: list[ExtractedRelation] = field(default_factory=list)
    mention_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkInput:
    """Minimal chunk shape the extractor consumes (duck-typed)."""

    text: str
    page_number: int | None = None
    section: str | None = None
    chunk_id: uuid.UUID | None = None


# ---------------------------------------------------------------------------
# Helpers shared by both extraction paths
# ---------------------------------------------------------------------------


def _clean_entity(raw: str) -> str:
    """Normalize whitespace/punctuation and strip leading stopwords.

    Trailing corporate suffixes (``Inc``, ``Corp``, ``LLC`` …) are kept:
    they are part of the canonical name and stripping them causes
    alignment to fail (``Acme Corp`` → ``Acme`` never matches the raw
    subject text ``Acme Corp``). Stopwords at the start are removed so
    ``The Acme Corp`` collapses to ``Acme Corp``.
    """
    collapsed = re.sub(r"\s+", " ", raw.strip(" \t.,;:!?\"'()[]{}")).strip()
    words = collapsed.split()
    while words and words[0] in _STOP_ENTITIES:
        words.pop(0)
    return " ".join(words)


def classify_entity(name: str) -> str:
    """Classify an entity name with suffix heuristics.

    Returns:
        ``organization`` if the name ends in a known corporate suffix,
        ``metric`` if it looks like a numeric value, otherwise ``concept``.
    """
    if _ORG_SUFFIX_RE.search(name):
        return "organization"
    if _METRIC_RE.match(name):
        return "metric"
    return "concept"


def _looks_like_proper_noun(name: str) -> bool:
    """Heuristic: long single-token mixed/upper case is a brand.

    ``DeepMind`` (camel case), ``OpenAI`` (all caps acronym),
    ``GitHub`` (mid-cap) all qualify; common sentence words like
    ``However`` or ``Today`` are rejected by the length floor.
    """
    if " " in name:
        return False
    if len(name) < 6:
        return False
    if not any(c.isupper() for c in name):
        return False
    if name.islower():
        return False
    caps = sum(1 for c in name if c.isupper())
    if caps == 1 and name[0].isupper() and len(name) <= 7:
        return False
    return True


def _align_entity(known: Iterable[str], text: str, *, side: str) -> str | None:
    """Align raw SVO text to a known entity by longest substring match.

    Args:
        known: Entity names extracted from the document.
        text: Raw subject (or object) text from the SVO match.
        side: ``"source"`` matches entity at the end of text (subject
            tends to be the leading phrase), ``"target"`` matches at
            the start (object tends to be the trailing phrase).

    Returns:
        The longest matching entity name, or None.
    """
    text = text.strip().strip(",.;:!?")
    if not text:
        return None
    best: str | None = None
    for name in known:
        if not name:
            continue
        if side == "source":
            if text == name or text.endswith(" " + name) or text.endswith(" " + name + "."):
                pass
            elif name in text:
                # Subject phrases are usually at the start; prefer a true
                # tail match, but fall back to any match.
                if best is None or len(name) > len(best):
                    best = name
                continue
            else:
                continue
        else:
            if text == name or text.startswith(name + " ") or text.startswith(name + ","):
                pass
            elif name in text:
                if best is None or len(name) > len(best):
                    best = name
                continue
            else:
                continue
        if best is None or len(name) > len(best):
            best = name
    return best


# ---------------------------------------------------------------------------
# LLM extraction path
# ---------------------------------------------------------------------------


def _coerce_llm_entities(raw: object) -> list[ExtractedEntity]:
    """Validate and normalize LLM-emitted entity entries."""
    out: list[ExtractedEntity] = []
    if not isinstance(raw, list):
        return out
    allowed_types = {"person", "organization", "location", "product", "event", "concept", "other"}
    for item in raw:
        if not isinstance(item, dict):
            continue
        name_raw = item.get("name")
        if not isinstance(name_raw, str):
            continue
        name = _clean_entity(name_raw)
        if len(name) < 2 or name in _STOP_ENTITIES:
            continue
        type_raw = item.get("type")
        if not isinstance(type_raw, str) or type_raw.lower() not in allowed_types:
            entity_type = classify_entity(name)
        else:
            entity_type = type_raw.lower()
        out.append(ExtractedEntity(name=name, entity_type=entity_type))
    return out


def _coerce_llm_relations(raw: object) -> list[ExtractedRelation]:
    """Validate and normalize LLM-emitted relation entries."""
    out: list[ExtractedRelation] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        source_raw = item.get("source")
        target_raw = item.get("target")
        rel_raw = item.get("relation")
        ev_raw = item.get("evidence")
        if not isinstance(source_raw, str) or not isinstance(target_raw, str):
            continue
        source = _clean_entity(source_raw)
        target = _clean_entity(target_raw)
        relation = rel_raw.strip().lower() if isinstance(rel_raw, str) else "related_to"
        if not relation:
            relation = "related_to"
        if len(source) < 2 or len(target) < 2 or source == target:
            continue
        if source in _STOP_ENTITIES or target in _STOP_ENTITIES:
            continue
        evidence = ev_raw.strip() if isinstance(ev_raw, str) else ""
        if len(evidence) > 500:
            evidence = evidence[:497] + "..."
        out.append(
            ExtractedRelation(
                source=source,
                target=target,
                relation=relation[:64],
                evidence=evidence,
            )
        )
    return out


def _parse_llm_json(payload: str) -> tuple[list[ExtractedEntity], list[ExtractedRelation]]:
    """Parse the JSON object out of an LLM response, tolerating fences."""
    text = payload.strip()
    if text.startswith("```"):
        # Strip the first ``` line and the closing fence.
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try to grab the first {...} block.
        match = re.search(r"\{[\s\S]*\}", text)
        data = None
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = None
        if data is None:
            # Truncated JSON repair: if output hit token cap, balance brackets
            start = text.find("{")
            if start >= 0:
                clipped = text[start:]
                r_idx = clipped.rfind("}")
                if r_idx > 0:
                    candidate = clipped[: r_idx + 1]
                    open_braces = candidate.count("{") - candidate.count("}")
                    open_brackets = candidate.count("[") - candidate.count("]")
                    candidate += ("]" * max(0, open_brackets)) + ("}" * max(0, open_braces))
                    try:
                        data = json.loads(candidate)
                    except Exception:
                        data = None
        if not isinstance(data, dict):
            raise
    if not isinstance(data, dict):
        return [], []
    return _coerce_llm_entities(data.get("entities")), _coerce_llm_relations(data.get("relations"))


def _call_llm_for_batch(llm: LLMProvider, batch_text: str) -> str:
    """Run one LLM extraction call and return the raw response text."""
    result = llm.complete(
        system=_LLM_EXTRACTION_SYSTEM,
        messages=[LLMMessage(role="user", content=batch_text)],
        max_tokens=_LLM_MAX_TOKENS_FOR_EXTRACTION,
    )
    return result.text or ""


def _extract_graph_llm(
    chunks: list[ChunkInput], llm: LLMProvider, *, max_entities: int
) -> GraphRecords:
    """Run LLM-based extraction, chunked into batched calls.

    Splits the document into batches of chunks and merges entities /
    relations across calls. Falls back to ``GraphRecords()`` if every
    batch fails (the caller decides whether to fall back further).
    """
    usable = [c for c in chunks if c.text and c.text.strip()]
    if not usable:
        return GraphRecords()
    batches: list[list[ChunkInput]] = []
    current: list[ChunkInput] = []
    current_chars = 0
    for chunk in usable:
        if current and (
            len(current) >= _LLM_MAX_CHUNKS_PER_REQUEST
            or current_chars + len(chunk.text)
            > _LLM_MAX_CHARS_PER_CHUNK * _LLM_MAX_CHUNKS_PER_REQUEST
        ):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(chunk)
        current_chars += len(chunk.text)
    if current:
        batches.append(current)

    entity_index: dict[str, ExtractedEntity] = {}
    relation_index: dict[tuple[str, str, str], ExtractedRelation] = {}
    mention_counts: dict[str, int] = {}

    for idx, batch in enumerate(batches):
        if idx > 0:
            time.sleep(0.5)
        batch_text = "\n\n".join(
            f"[CHUNK {i + 1} | page {c.page_number or '?'}]\n{c.text[:_LLM_MAX_CHARS_PER_CHUNK]}"
            for i, c in enumerate(batch)
        )
        try:
            raw = _call_llm_for_batch(llm, batch_text)
        except Exception as exc:  # pragma: no cover - external service
            logger.warning(
                "LLM extraction call failed for batch",
                extra={"error": str(exc), "batch_size": len(batch)},
            )
            continue
        try:
            entities, relations = _parse_llm_json(raw)
        except Exception as exc:
            logger.warning(
                "LLM returned non-JSON; skipping batch",
                extra={"error": str(exc), "batch_size": len(batch)},
            )
            continue
        # Map back to a chunk of origin by evidence substring.
        for entity in entities:
            if entity.name in entity_index:
                continue
            first = _find_origin_for_name(entity.name, batch)
            entity_index[entity.name] = ExtractedEntity(
                name=entity.name,
                entity_type=entity.entity_type,
                page_number=first.page_number if first else None,
                section=first.section if first else None,
                chunk_id=first.chunk_id if first else None,
            )
            mention_counts[entity.name] = 0
        for entity in entities:
            mention_counts[entity.name] = mention_counts.get(entity.name, 0) + 1
        for relation in relations:
            key = (relation.source, relation.target, relation.relation)
            if key in relation_index:
                continue
            origin = (
                _find_origin_for_evidence(relation.evidence, batch) if relation.evidence else None
            )
            if origin is None:
                origin = _find_origin_for_name(relation.source, batch)
            # Ensure source and target are registered as entities if LLM omitted them
            for node_name in (relation.source, relation.target):
                if node_name not in entity_index:
                    node_origin = _find_origin_for_name(node_name, batch)
                    entity_index[node_name] = ExtractedEntity(
                        name=node_name,
                        entity_type=classify_entity(node_name),
                        page_number=node_origin.page_number if node_origin else None,
                        section=node_origin.section if node_origin else None,
                        chunk_id=node_origin.chunk_id if node_origin else None,
                    )
                    mention_counts[node_name] = 1
            relation_index[key] = ExtractedRelation(
                source=relation.source,
                target=relation.target,
                relation=relation.relation,
                evidence=relation.evidence,
                page_number=origin.page_number if origin else None,
                section=origin.section if origin else None,
                chunk_id=origin.chunk_id if origin else None,
            )

    entities_sorted = sorted(
        entity_index.values(), key=lambda e: (-mention_counts.get(e.name, 0), e.name)
    )[: max(1, max_entities)]
    relations_sorted = sorted(
        relation_index.values(),
        key=lambda r: (r.source, r.relation, r.target),
    )
    return GraphRecords(
        entities=entities_sorted,
        relations=relations_sorted,
        mention_counts=mention_counts,
    )


def _find_origin_for_name(name: str, batch: list[ChunkInput]) -> ChunkInput | None:
    """Find the first chunk in the batch that mentions the entity name."""
    needle = name.lower()
    for chunk in batch:
        if needle in chunk.text.lower():
            return chunk
    return None


def _find_origin_for_evidence(evidence: str, batch: list[ChunkInput]) -> ChunkInput | None:
    """Find the chunk whose text most overlaps the evidence snippet."""
    if not evidence:
        return None
    ev_words = {w.lower() for w in re.findall(r"\w+", evidence) if len(w) >= 4}
    if not ev_words:
        return None
    best: ChunkInput | None = None
    best_score = 0
    for chunk in batch:
        chunk_words = {w.lower() for w in re.findall(r"\w+", chunk.text)}
        overlap = len(ev_words & chunk_words)
        if overlap > best_score:
            best_score = overlap
            best = chunk
    return best if best_score > 0 else None


# ---------------------------------------------------------------------------
# Deterministic extraction path
# ---------------------------------------------------------------------------


def _gate_entity(counts: dict[str, int], name: str) -> bool:
    """Apply the mention-count + proper-noun + suffix gates."""
    if (
        counts.get(name, 0) >= 2
        or len(name.split()) > 1
        or classify_entity(name) != "concept"
        or _looks_like_proper_noun(name)
    ):
        return True
    return False


def _extract_graph_deterministic(chunks: list[ChunkInput], *, max_entities: int) -> GraphRecords:
    """Regex-based extraction: capitalized-phrase entities + SVO relations."""
    counts: dict[str, int] = {}
    first_seen: dict[str, ExtractedEntity] = {}
    for chunk in chunks:
        for sentence in _SENTENCE_RE.split(chunk.text):
            for match in _ENTITY_RE.finditer(sentence):
                name = _clean_entity(match.group(1))
                if len(name) < 2 or name in _STOP_ENTITIES:
                    continue
                counts[name] = counts.get(name, 0) + 1
                if name not in first_seen:
                    first_seen[name] = ExtractedEntity(
                        name=name,
                        entity_type=classify_entity(name),
                        page_number=chunk.page_number,
                        section=chunk.section,
                        chunk_id=chunk.chunk_id,
                    )

    gated = {name: count for name, count in counts.items() if _gate_entity(counts, name)}
    ordered = sorted(gated, key=lambda n: (-gated[n], n))[: max(1, max_entities)]
    keep = set(ordered)
    entities = [first_seen[n] for n in ordered]

    relations: list[ExtractedRelation] = []
    seen_rel: set[tuple[str, str, str]] = set()
    for chunk in chunks:
        for sentence in _SENTENCE_RE.split(chunk.text):
            sentence = sentence.strip()
            if not sentence:
                continue
            for match in _SVO_RE.finditer(sentence):
                raw_source = " ".join(match.group(1).split()[-6:])
                verb = match.group(2).strip().lower()
                raw_target = match.group(3).strip()
                source = _align_entity(keep, raw_source, side="source")
                target = _align_entity(keep, raw_target, side="target")
                if source is None or target is None or source == target or len(target) < 2:
                    continue
                key = (source, target, verb)
                if key in seen_rel:
                    continue
                seen_rel.add(key)
                relations.append(
                    ExtractedRelation(
                        source=source,
                        target=target,
                        relation=verb,
                        evidence=sentence[:500],
                        page_number=chunk.page_number,
                        section=chunk.section,
                        chunk_id=chunk.chunk_id,
                    )
                )
                if len(relations) >= _MAX_RELATIONS:
                    break
            if len(relations) >= _MAX_RELATIONS:
                break
    relations.sort(key=lambda r: (r.source, r.relation, r.target))
    return GraphRecords(entities=entities, relations=relations, mention_counts=dict(counts))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def extract_graph(
    chunks: list[ChunkInput],
    *,
    llm: LLMProvider | None = None,
    max_entities: int = _MAX_ENTITIES,
) -> GraphRecords:
    """Extract entities and relations from a document's chunks.

    Args:
        chunks: Chunk texts in reading order with provenance.
        llm: Optional LLM provider. When supplied, the LLM is used for
            extraction (high accuracy on real text). When None, the
            deterministic regex fallback runs.
        max_entities: Cap on entities kept (most-mentioned first).

    Returns:
        A :class:`GraphRecords` with the merged extraction output.
    """
    if llm is not None:
        try:
            llm_records = _extract_graph_llm(chunks, llm, max_entities=max_entities)
        except Exception as exc:  # pragma: no cover - external service
            logger.warning("LLM extraction failed; falling back to deterministic", exc_info=exc)
            llm_records = None
        if llm_records is not None and (llm_records.entities or llm_records.relations):
            return llm_records
        logger.info("LLM extraction produced no records; using deterministic fallback")
    return _extract_graph_deterministic(chunks, max_entities=max_entities)


__all__ = [
    "ChunkInput",
    "ExtractedEntity",
    "ExtractedRelation",
    "GraphRecords",
    "classify_entity",
    "extract_graph",
]
