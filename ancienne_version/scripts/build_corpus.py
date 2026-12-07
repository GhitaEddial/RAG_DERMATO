"""Phases A-C: inventory -> parsing/preprocessing -> passages.

Usage (from the project root):
    python scripts/build_corpus.py            # full rebuild
    python scripts/build_corpus.py --workers 4

Outputs
    data/raw/metadata.jsonl                     global metadata (derived)
    reports/week1/corpus_inventory.csv          inventory incl. excluded documents
    data/processed/documents.jsonl              processed documents (blocks + text)
    data/processed/extraction_log.jsonl         per-document extraction report
    reports/week1/duplicates.csv                exact / near-duplicate documents
    data/processed/passages.jsonl               final passages (section-aware chunking)
    data/processed/passage_duplicates.jsonl     exact duplicate passages removed
    reports/week1/corpus_stats.json             summary statistics
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401  (sets OpenMP env vars)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.chunking import TokenCounter, chunk_document, deduplicate_passages  # noqa: E402
from src.inventory import EXCLUDED_CANDIDATES, LICENCE_NOTES, build_global_metadata  # noqa: E402
from src.preprocessing import process_document  # noqa: E402
from src.quality import find_near_duplicates  # noqa: E402
from src.utils import (DOCUMENTS_PATH, PASSAGES_PATH, PROCESSED, REPORTS, get_logger, load_config,  # noqa: E402
                       sha256_text, write_json, write_jsonl)

log = get_logger("build_corpus")


def _title_match(title: str, opening: str) -> float:
    words = {w for w in re.findall(r"[a-z]{4,}", title.lower()) if w not in {"european", "guideline", "section"}}
    return sum(w in opening.lower() for w in words) / max(1, len(words))


def _process(record):
    try:
        return process_document(record), None
    except Exception as exc:  # reported, never silently dropped
        return None, {"document_id": record["document_id"], "error": repr(exc)}


def main(workers: int) -> None:
    t0 = time.time()
    cfg = load_config()
    REPORTS.mkdir(parents=True, exist_ok=True)

    # ---------------- Phase A: inventory
    meta = build_global_metadata()
    by_id = {r["document_id"]: r for r in meta}

    # ---------------- Phase B: parsing + preprocessing
    docs, failures = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_process, r): r["document_id"] for r in meta}
        for n, fut in enumerate(as_completed(futures), 1):
            doc, err = fut.result()
            if err:
                failures.append(err)
                log.error("FAILED %s: %s", err["document_id"], err["error"])
            else:
                docs.append(doc)
            if n % 50 == 0:
                log.info("parsed %d/%d documents", n, len(meta))
    order = {r["document_id"]: i for i, r in enumerate(meta)}
    docs.sort(key=lambda d: order[d["document_id"]])

    # exact duplicates (normalised text) and near-duplicates (MinHash on 5-word shingles).
    # Documents too short to be meaningful are excluded for quality first and never counted as duplicates.
    excluded_quality = {d["document_id"]: f"only {d['n_words']} words after extraction"
                        for d in docs if d["n_words"] < 300}
    groups: dict[str, list[dict]] = {}
    for d in docs:
        if d["document_id"] not in excluded_quality:
            groups.setdefault(sha256_text(" ".join(d["text"].lower().split())), []).append(d)
    dup_rows = []
    for group in groups.values():
        if len(group) < 2:
            continue
        # keep the record whose title best matches the opening of the text (a mislabelled copy is dropped)
        keep = max(group, key=lambda d: _title_match(d["title"], d["text"][:600]))
        for d in group:
            if d is not keep:
                dup_rows.append({"document_id": d["document_id"], "duplicate_of": keep["document_id"],
                                 "type": "exact", "jaccard": 1.0})
    for a, b, j in find_near_duplicates({d["document_id"]: d["text"] for d in docs
                                         if d["document_id"] not in excluded_quality}, threshold=0.5):
        dup_rows.append({"document_id": b, "duplicate_of": a, "type": "near", "jaccard": round(j, 3)})
    pd.DataFrame(dup_rows, columns=["document_id", "duplicate_of", "type", "jaccard"]).to_csv(
        REPORTS / "duplicates.csv", index=False)
    excluded_dup = {r["document_id"] for r in dup_rows if r["type"] == "exact"}

    keep_docs = [d for d in docs if d["document_id"] not in excluded_dup and d["document_id"] not in excluded_quality]
    for d in keep_docs:
        d["license_status"] = by_id[d["document_id"]]["license_status"]
    write_jsonl(DOCUMENTS_PATH, keep_docs)
    write_jsonl(PROCESSED / "extraction_log.jsonl", [
        {"document_id": d["document_id"], "file_format": d["file_format"], "n_words": d["n_words"],
         "language_detected": d["language_detected"], **d["extraction"], **d["quality"]} for d in docs] + failures)

    # ---------------- Phase C: passages (final strategy)
    counter = TokenCounter(cfg["chunking"]["tokenizer"])
    strategy = cfg["chunking"]["strategy"]
    passages = []
    for d in keep_docs:
        passages.extend(chunk_document(d, counter, cfg, strategy))
    passages, pdups = deduplicate_passages(passages)
    for p in passages:
        p["source_organization"] = by_id[p["document_id"]].get("issuing_organization")
        p["medical_topic"] = by_id[p["document_id"]].get("medical_topic")
    ids = [p["passage_id"] for p in passages]
    assert len(ids) == len(set(ids)), "passage ids are not unique"
    assert all(p["document_id"] in by_id for p in passages)
    write_jsonl(PASSAGES_PATH, passages)
    write_jsonl(PROCESSED / "passage_duplicates.jsonl", pdups)

    # ---------------- Inventory CSV (all candidates, incl. excluded)
    parsed = {d["document_id"]: d for d in docs}
    n_pass = pd.Series([p["document_id"] for p in passages]).value_counts()
    inv = []
    for r in meta:
        d = parsed.get(r["document_id"])
        status = "included"
        reason = ""
        if r["document_id"] in excluded_dup:
            status, reason = "excluded", "exact duplicate"
        elif r["document_id"] in excluded_quality:
            status, reason = "excluded", excluded_quality[r["document_id"]]
        elif d is None:
            status, reason = "excluded", "parsing failed"
        inv.append({
            "document_id": r["document_id"], "title": r["title"], "source": r["source"],
            "issuing_organization": r.get("issuing_organization"), "document_type": r["document_type"],
            "book_title": r.get("book_title"), "medical_topic": r.get("medical_topic"),
            "file_format": r["file_format"], "publication_date": r.get("publication_date"),
            "authors": "; ".join(r.get("authors") or []), "doi": r.get("doi"), "language": r.get("language"),
            "source_url": r["source_url"], "local_path": r["local_path"], "page_count": r.get("page_count"),
            "license_name": r.get("license_name"), "license_url": r.get("license_url"),
            "license_status": r["license_status"], "license_note": LICENCE_NOTES[r["license_status"]],
            "parsed": d is not None, "n_words": d["n_words"] if d else None,
            "n_passages": int(n_pass.get(r["document_id"], 0)), "corpus_status": status, "exclusion_reason": reason,
            "sha256": r.get("fulltext_sha256") or r.get("sha256"),
        })
    for c in EXCLUDED_CANDIDATES:
        inv.append({**{k: c.get(k) for k in ["document_id", "title", "source", "document_type", "file_format",
                                             "publication_date", "source_url", "local_path", "license_status"]},
                    "license_note": LICENCE_NOTES[c["license_status"]], "parsed": False, "n_passages": 0,
                    "corpus_status": "excluded", "exclusion_reason": c["exclusion_reason"]})
    pd.DataFrame(inv).to_csv(REPORTS / "corpus_inventory.csv", index=False)

    # ---------------- Summary statistics
    tok = np.array([p["token_count"] for p in passages])
    stats = {
        "documents_in_metadata": len(meta),
        "documents_parsed": len(docs),
        "parsing_failures": failures,
        "documents_excluded_duplicates": sorted(excluded_dup),
        "documents_excluded_quality": excluded_quality,
        "documents_in_corpus": len(keep_docs),
        "near_duplicate_pairs": sum(r["type"] == "near" for r in dup_rows),
        "words_in_corpus": int(sum(d["n_words"] for d in keep_docs)),
        "passages": len(passages),
        "passage_exact_duplicates_removed": len(pdups),
        "passage_tokens": {"min": int(tok.min()), "p5": float(np.percentile(tok, 5)), "median": float(np.median(tok)),
                           "mean": round(float(tok.mean()), 1), "p95": float(np.percentile(tok, 95)),
                           "max": int(tok.max())},
        "chunking": cfg["chunking"],
        "build_seconds": round(time.time() - t0, 1),
    }
    write_json(REPORTS / "corpus_stats.json", stats)
    log.info("Done: %d docs, %d passages, median %.0f tokens, max %d tokens (%.0fs)",
             len(keep_docs), len(passages), stats["passage_tokens"]["median"], tok.max(), time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    main(ap.parse_args().workers)
