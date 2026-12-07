"""Quality control: near-duplicate detection and reproducible extraction sampling.

Near duplicates are estimated with MinHash (implemented with NumPy):
the Jaccard similarity J(A, B) = |A ∩ B| / |A ∪ B| of the 5-word shingle sets
of two documents equals the probability that both sets have the same minimum
under a random hash permutation. With 128 permutations the standard error of
the estimate is about sqrt(J(1-J)/128) ≈ 0.04.
"""
from __future__ import annotations

import random
import re
import zlib
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

_PRIME = 4294967311  # smallest prime > 2^32


def shingles(text: str, n: int = 5) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    return {zlib.crc32(" ".join(words[i:i + n]).encode()) for i in range(max(0, len(words) - n + 1))}


def minhash_signatures(sets: list[set[int]], num_perm: int = 128, seed: int = 42) -> np.ndarray:
    """MinHash signature: for each random hash h_k(x) = (a_k·x + b_k) mod p, keep min over the set.

    a_k, b_k < p < 2^33 and x < 2^32, so a_k·x + b_k < 2^65 would overflow;
    a_k is therefore drawn below 2^31, which keeps every product below 2^63.
    """
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 1 << 31, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, _PRIME, size=num_perm, dtype=np.uint64)
    sigs = np.full((len(sets), num_perm), np.iinfo(np.uint64).max, dtype=np.uint64)
    for i, s in enumerate(sets):
        if not s:
            continue
        x = np.fromiter(s, dtype=np.uint64)[None, :]
        sigs[i] = ((a[:, None] * x + b[:, None]) % np.uint64(_PRIME)).min(axis=1)
    return sigs


def find_near_duplicates(texts: dict[str, str], threshold: float = 0.5, num_perm: int = 128
                         ) -> list[tuple[str, str, float]]:
    """Return (id_a, id_b, estimated Jaccard) for pairs above ``threshold``."""
    ids = list(texts)
    sets = [shingles(texts[i]) for i in ids]
    sigs = minhash_signatures(sets, num_perm)
    pairs = []
    for i, j in combinations(range(len(ids)), 2):
        if not sets[i] or not sets[j]:
            continue
        est = float((sigs[i] == sigs[j]).mean())
        if est >= threshold:
            exact = len(sets[i] & sets[j]) / len(sets[i] | sets[j])   # confirm with the exact Jaccard
            if exact >= threshold:
                pairs.append((ids[i], ids[j], exact))
    return pairs


def stratified_sample(docs: list[dict[str, Any]], per_group: dict[tuple[str, str], int], seed: int = 42
                      ) -> list[dict[str, Any]]:
    """Reproducible sample: ``per_group[(source, file_format)]`` documents from each group."""
    rng = random.Random(seed)
    out = []
    for (source, fmt), k in per_group.items():
        group = sorted((d for d in docs if d["source"] == source and d["file_format"] == fmt),
                       key=lambda d: d["document_id"])
        out.extend(rng.sample(group, min(k, len(group))))
    return out


def automatic_checks(doc: dict[str, Any]) -> dict[str, Any]:
    """Indicators reviewed for every sampled document (see notebook 06)."""
    text = doc["text"]
    blocks = doc["blocks"]
    q = doc["quality"]
    pages = [b["page"] for b in blocks if b.get("page")]
    sections = {tuple(b["section_path"]) for b in blocks if b["section_path"]}
    para_texts = [b["text"] for b in blocks if b["kind"] == "paragraph"]
    repeated = len(para_texts) - len(set(para_texts))
    return {
        "document_id": doc["document_id"],
        "source": doc["source"],
        "file_format": doc["file_format"],
        "n_words": q["n_words"],
        "headings_preserved": q["n_headings"],
        "distinct_sections": len(sections),
        "tables_extracted": q["n_tables"],
        "captions": q["n_captions"],
        "pages_monotonic": pages == sorted(pages) if pages else None,
        "page_refs_available": bool(pages) or any(b.get("anchor") for b in blocks),
        "replacement_chars": q["replacement_chars"],
        "non_ascii_share": q["non_ascii_share"],
        "hyphen_residue": q["broken_hyphen_residue"],
        "repeated_paragraphs": repeated,
        "language": doc["language_detected"],
        "medical_terms_found": ";".join(sorted({m.lower() for m in re.findall(
            r"\b(?:IL-\d+|TNF-?α?|mg/kg|µg|ciclosporin|methotrexate|corticosteroids?|biologics?|keratinocytes?|"
            r"melanocytes?|dermis|epidermis|erythema|pruritus|NB-UVB|PUVA)\b", text, re.I)}))[:200],
        "extraction_errors": "; ".join(doc["extraction"].get("errors", [])),
    }


# --------------------------------------------------------------------------- #
# Missing-content check: lexical coverage of the original document
# --------------------------------------------------------------------------- #
_WORD = re.compile(r"[a-z]{4,}")
_BIBLIO_HEADING = re.compile(r"\n\s*(?:\d+\.?\s*)?(?:References|REFERENCES|Literature|Bibliography)\s*\n")


def original_body_text(path: Path) -> str:
    """Reference text of the original file, independent of our parser.

    PDF: PyMuPDF plain-text layer (no layout analysis), cut at the last bibliography
    heading found in the last 60 % of the text. HTML: text of the chapter container.
    """
    if path.suffix.lower() == ".pdf":
        import pymupdf
        with pymupdf.open(path) as doc:
            raw = " ".join(page.get_text() for page in doc)
        cuts = [m.start() for m in _BIBLIO_HEADING.finditer(raw)]
        return raw[:cuts[-1]] if cuts and cuts[-1] > 0.4 * len(raw) else raw
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    body = soup.select_one("div.reader-body")
    if body is None:
        return ""
    for ref in body.select("div.references, section.references, ol.references"):
        ref.decompose()
    return body.get_text(" ")


def lexical_coverage(extracted: str, original: str) -> dict[str, float]:
    """Bag-of-words overlap (words of >= 4 letters) between our text and the original.

    recall    = share of the original's words found in the extraction (missing content);
    precision = share of extracted words present in the original (added noise).
    Glued words (lost spaces) and removed boilerplate lower the recall.
    """
    ow, ew = Counter(_WORD.findall(original.lower())), Counter(_WORD.findall(extracted.lower()))
    inter = sum((ow & ew).values())
    return {"original_words": sum(ow.values()), "extracted_words": sum(ew.values()),
            "coverage_recall": round(inter / max(1, sum(ow.values())), 3),
            "coverage_precision": round(inter / max(1, sum(ew.values())), 3)}
