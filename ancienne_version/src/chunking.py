"""Passage preparation: four chunking strategies implemented from scratch.

Vocabulary used in this project
-------------------------------
* raw document       – the original file (HTML page, PDF) kept unchanged in data/raw
* processed document – cleaned text + structural blocks (data/processed/documents.jsonl)
* chunk              – a contiguous span of a processed document produced by a chunker
* passage            – a chunk + its metadata (id, source, location); the retrieval unit
* embedding          – dense vector representing one passage (or one query)
* vector index       – data structure storing all passage embeddings for k-NN search

Strategies
----------
1. ``fixed_size_chunks``     – consecutive windows of N tokens (baseline, structure-blind)
2. ``sliding_window_chunks`` – windows of N tokens with an overlap of O tokens
3. ``paragraph_chunks``      – one block (paragraph/list/table) = one chunk
4. ``section_aware_chunks``  – blocks packed up to a token budget *inside* a section,
                                oversized blocks split at sentence boundaries,
                                tiny chunks merged with a neighbour of the same section.

Token counts always use the tokenizer of the embedding model, so that the
limit we enforce is exactly the limit the model sees.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Iterable

from .utils import get_logger

log = get_logger("chunking")


# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=4)
def get_tokenizer(model_name: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_name)


class TokenCounter:
    """Counts model tokens (without [CLS]/[SEP]) and maps token windows to text spans."""

    def __init__(self, model_name: str):
        self.tok = get_tokenizer(model_name)
        self.tok.model_max_length = 10**9   # counting only: silence the "longer than 512" warning

    def count(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False, truncation=False)["input_ids"])

    def count_many(self, texts: list[str]) -> list[int]:
        if not texts:
            return []
        enc = self.tok(texts, add_special_tokens=False, truncation=False)
        return [len(ids) for ids in enc["input_ids"]]

    def offsets(self, text: str) -> list[tuple[int, int]]:
        enc = self.tok(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        return enc["offset_mapping"]


# --------------------------------------------------------------------------- #
# Sentence splitting (medical-text aware)
# --------------------------------------------------------------------------- #
_ABBREV = ["e.g", "i.e", "et al", "etc", "vs", "approx", "fig", "figs", "tab", "ref", "refs", "dr", "prof",
           "no", "nos", "vol", "ca", "cf", "spp", "sp", "min", "max", "mg", "ml", "resp", "incl", "var",
           "subsp", "sec", "eq", "st", "jr", "mr", "mrs", "ms", "u.s", "u.k", "a.m", "p.m", "ph.d"]
_ABBREV_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a in _ABBREV) + r")\.\s", re.I)
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'\[-])")


def split_sentences(text: str) -> list[str]:
    """Split on sentence-final punctuation followed by a capital/digit.

    Abbreviations (e.g., i.e., et al., Fig.), decimals (0.05) and dosages
    ("2.5 mg") are protected so that clinical statements are not cut apart.
    """
    protected = _ABBREV_RE.sub(lambda m: m.group(0).replace(". ", "\u0000 "), text)
    parts = _SENT_RE.split(protected)
    return [p.replace("\u0000", ".").strip() for p in parts if p.strip()]


# --------------------------------------------------------------------------- #
# Strategy 1 & 2: token windows on the flat text
# --------------------------------------------------------------------------- #
def sliding_window_chunks(text: str, counter: TokenCounter, size: int, overlap: int = 0) -> list[str]:
    """Windows of ``size`` tokens advancing by ``size - overlap`` tokens.

    The text of each window is sliced from the original string using the
    tokenizer's character offsets, so casing and punctuation are preserved.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    offs = counter.offsets(text)
    if not offs:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(offs), step):
        window = offs[start:start + size]
        chunks.append(text[window[0][0]:window[-1][1]].strip())
        if start + size >= len(offs):
            break
    return [c for c in chunks if c]


def fixed_size_chunks(text: str, counter: TokenCounter, size: int) -> list[str]:
    """Baseline: consecutive non-overlapping windows of ``size`` tokens."""
    return sliding_window_chunks(text, counter, size, overlap=0)


# --------------------------------------------------------------------------- #
# Strategy 3 & 4: structure-aware chunking on blocks
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    text: str
    section_path: list[str]
    pages: list[int]
    anchor: str | None
    kinds: list[str]
    tokens: int


def _split_oversized(block: dict[str, Any], counter: TokenCounter, max_tokens: int,
                     overlap_sentences: int = 1) -> list[str]:
    """Split one long block at sentence (or table-row) boundaries.

    For tables the first line (caption/header) is repeated in every part so that
    each piece remains interpretable. For prose, the last sentence of a piece is
    repeated at the start of the next one (overlap of 1 sentence).
    """
    if block["kind"] == "table":
        lines = block["text"].split("\n")
        head, rows = lines[0], lines[1:]
        parts, cur = [], [head]
        for row in rows:
            if counter.count("\n".join(cur + [row])) > max_tokens and len(cur) > 1:
                parts.append("\n".join(cur))
                cur = [head]
            cur.append(row)
        parts.append("\n".join(cur))
        # a single enormous row can still exceed the budget -> fall back to windows
        out = []
        for p in parts:
            out.extend(sliding_window_chunks(p, counter, max_tokens, 32) if counter.count(p) > max_tokens else [p])
        return out

    sents = split_sentences(block["text"])
    lens = counter.count_many(sents)
    parts, cur, cur_len = [], [], 0
    for s, n in zip(sents, lens):
        if n > max_tokens:  # pathological sentence (e.g. long enumeration): token windows
            if cur:
                parts.append(" ".join(cur))
                cur, cur_len = [], 0
            parts.extend(sliding_window_chunks(s, counter, max_tokens, 32))
            continue
        if cur and cur_len + n > max_tokens:
            parts.append(" ".join(cur))
            cur = cur[-overlap_sentences:] if overlap_sentences else []
            cur_len = counter.count(" ".join(cur)) if cur else 0
            if cur_len + n > max_tokens:
                cur, cur_len = [], 0
        cur.append(s)
        cur_len += n
    if cur:
        parts.append(" ".join(cur))
    return parts


def _block_pages(b: dict[str, Any]) -> list[int]:
    return [p for p in (b.get("page"), b.get("page_end")) if p]


def paragraph_chunks(blocks: list[dict[str, Any]], counter: TokenCounter, max_tokens: int) -> list[Chunk]:
    """One non-heading block = one chunk (long blocks split by sentences)."""
    out = []
    for b in blocks:
        if b["kind"] == "heading":
            continue
        n = counter.count(b["text"])
        pieces = [b["text"]] if n <= max_tokens else _split_oversized(b, counter, max_tokens)
        for piece in pieces:
            out.append(Chunk(piece, b["section_path"], _block_pages(b), b.get("anchor"),
                             [b["kind"]], counter.count(piece) if len(pieces) > 1 else n))
    return out


def section_aware_chunks(blocks: list[dict[str, Any]], counter: TokenCounter, *, target_tokens: int,
                         max_tokens: int, min_tokens: int, drop_below: int = 12) -> list[Chunk]:
    """Pack consecutive blocks of the same section up to ``target_tokens``.

    Rules
    -----
    * a chunk never spans two different sections (section_path changes => flush);
    * a block larger than ``max_tokens`` is split at sentence boundaries;
    * a chunk smaller than ``min_tokens`` is merged into the previous chunk of
      the same top-level section if the result stays <= ``max_tokens``;
    * chunks below ``drop_below`` tokens that cannot be merged (stray labels)
      are dropped and counted.
    """
    units: list[Chunk] = []
    for b in blocks:
        if b["kind"] == "heading":
            continue
        n = counter.count(b["text"])
        pieces = [b["text"]] if n <= max_tokens else _split_oversized(b, counter, max_tokens)
        for piece in pieces:
            units.append(Chunk(piece, b["section_path"], _block_pages(b), b.get("anchor"),
                               [b["kind"]], n if len(pieces) == 1 else counter.count(piece)))

    packed: list[Chunk] = []
    cur: Chunk | None = None
    for u in units:
        if cur is not None and u.section_path == cur.section_path and cur.tokens + u.tokens + 1 <= target_tokens:
            cur.text += "\n" + u.text
            cur.tokens += u.tokens + 1
            cur.pages += u.pages
            cur.kinds += u.kinds
            continue
        if cur is not None:
            packed.append(cur)
        cur = Chunk(u.text, list(u.section_path), list(u.pages), u.anchor, list(u.kinds), u.tokens)
    if cur is not None:
        packed.append(cur)

    merged: list[Chunk] = []
    dropped = 0
    for c in packed:
        prev = merged[-1] if merged else None
        same_top = prev is not None and prev.section_path[:1] == c.section_path[:1]
        if c.tokens < min_tokens and same_top and prev.tokens + c.tokens + 1 <= max_tokens:
            prev.text += "\n" + c.text
            prev.tokens += c.tokens + 1
            prev.pages += c.pages
            prev.kinds += c.kinds
            continue
        if prev is not None and prev.tokens < min_tokens and same_top and prev.tokens + c.tokens + 1 <= max_tokens:
            prev.text += "\n" + c.text   # previous one was tiny: absorb the current chunk into it
            prev.tokens += c.tokens + 1
            prev.pages += c.pages
            prev.kinds += c.kinds
            prev.section_path = c.section_path if len(c.section_path) > len(prev.section_path) else prev.section_path
            continue
        merged.append(c)
    final = []
    for c in merged:
        if c.tokens < drop_below:
            dropped += 1
            continue
        final.append(c)
    if dropped:
        log.debug("dropped %d stray chunks below %d tokens", dropped, drop_below)
    return final


# --------------------------------------------------------------------------- #
# Passages = chunks + metadata
# --------------------------------------------------------------------------- #
def format_location(page_start: int | None, page_end: int | None, section: str, anchor: str | None) -> str:
    parts = []
    if page_start:
        parts.append(f"p. {page_start}" if page_start == page_end else f"pp. {page_start}-{page_end}")
    if section:
        parts.append(f"section: {section}")
    if anchor:
        parts.append(f"anchor: #{anchor}")
    return " | ".join(parts)


def chunks_to_passages(doc: dict[str, Any], chunks: Iterable[Chunk], strategy: str) -> list[dict[str, Any]]:
    """Attach the metadata required by the professor (id, text, document id, location) and more."""
    passages = []
    for pos, c in enumerate(chunks):
        pages = sorted(set(p for p in c.pages if p))
        section = " > ".join(c.section_path)
        page_start, page_end = (pages[0], pages[-1]) if pages else (None, None)
        url = doc.get("source_url")
        passages.append({
            "passage_id": f"{doc['document_id']}::{strategy[:3]}{pos:04d}",
            "document_id": doc["document_id"],
            "text": c.text,
            "title": doc.get("title"),
            "source": doc.get("source"),
            "source_url": url,
            "document_type": doc.get("document_type"),
            "book_title": doc.get("book_title"),
            "section": section,
            "page_start": page_start,
            "page_end": page_end,
            "anchor": c.anchor,
            "location": format_location(page_start, page_end, section, c.anchor),
            "position": pos,
            "token_count": c.tokens,
            "n_words": len(c.text.split()),
            "block_kinds": sorted(set(c.kinds)),
            "publication_date": doc.get("publication_date"),
            "license_status": doc.get("license_status"),
            "chunk_strategy": strategy,
        })
    return passages


def embedding_input(passage: dict[str, Any], max_header_chars: int = 200) -> str:
    """Text actually fed to the embedding model: short context header + passage.

    The header (document title and section) makes passages self-contained
    (e.g. a list of treatments under "Atopic eczema > Management"), while the
    stored ``text`` field remains the original extracted passage.
    """
    header = " | ".join(x for x in [passage.get("title") or "", passage.get("section") or ""] if x)
    return (header[:max_header_chars] + "\n" + passage["text"]) if header else passage["text"]


def chunk_document(doc: dict[str, Any], counter: TokenCounter, cfg: dict[str, Any],
                   strategy: str = "section_aware") -> list[dict[str, Any]]:
    """Apply one strategy to a processed document and return passages."""
    c = cfg["chunking"]
    if strategy == "section_aware":
        chunks = section_aware_chunks(doc["blocks"], counter, target_tokens=c["target_tokens"],
                                      max_tokens=c["max_tokens"], min_tokens=c["min_tokens"])
    elif strategy == "paragraph":
        chunks = paragraph_chunks(doc["blocks"], counter, c["max_tokens"])
    elif strategy in ("fixed", "sliding"):
        flat = "\n".join(b["text"] for b in doc["blocks"] if b["kind"] != "heading")
        size = c["baseline_size_tokens"]
        overlap = c["baseline_overlap_tokens"] if strategy == "sliding" else 0
        chunks = [Chunk(t, [], [], None, ["flat"], counter.count(t))
                  for t in sliding_window_chunks(flat, counter, size, overlap)]
    else:
        raise ValueError(f"unknown strategy {strategy}")
    return chunks_to_passages(doc, chunks, strategy)


def deduplicate_passages(passages: list[dict[str, Any]], normalise: Callable[[str], str] | None = None
                         ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove exact duplicate passages (after whitespace/case normalisation)."""
    normalise = normalise or (lambda t: re.sub(r"\W+", " ", t.lower()).strip())
    seen: dict[str, str] = {}
    kept, dups = [], []
    for p in passages:
        key = normalise(p["text"])
        if key in seen:
            dups.append({"passage_id": p["passage_id"], "duplicate_of": seen[key], "text": p["text"][:200]})
            continue
        seen[key] = p["passage_id"]
        kept.append(p)
    return kept, dups
