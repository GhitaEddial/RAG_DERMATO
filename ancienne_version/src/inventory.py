"""Unified document inventory and global metadata (Phase A).

``data/raw/metadata.jsonl`` is a *derived* file, rebuilt from the per-source
manifests written by the collection notebooks/scripts:

* ``data/raw/intechopen/metadata.jsonl``            (notebook 01)
* ``data/raw/intechopen/chapter_pdfs/metadata.jsonl`` (PDF full text of legacy chapters)
* ``data/raw/bad/metadata.jsonl``                   (notebook 02)
* ``data/raw/edf_guidelines/metadata.jsonl``        (notebook 03 / scripts/collect_sources.py)

Each record is enriched with: chapter licence read from the HTML page, licence
status, medical topic, and — for PDF-only IntechOpen chapters — the PDF path
that holds the full text. Every entry must reference an existing local file.
Documents that were considered but not collected (100 Cases in Dermatology)
appear only in the CSV inventory, with the reason.
"""
from __future__ import annotations

import re
from typing import Any

from bs4 import BeautifulSoup

from .utils import GLOBAL_METADATA, RAW, ROOT, get_logger, read_jsonl, write_jsonl

log = get_logger("inventory")

LICENCE_STATUS = {
    "open": "open_licence_reuse_permitted",
    "tdm": "public_free_access_no_explicit_licence_tdm_research_use",
    "excluded": "excluded_reuse_not_established",
}

LICENCE_NOTES = {
    "open_licence_reuse_permitted":
        "Creative Commons licence stated on the document: reuse permitted with attribution.",
    "public_free_access_no_explicit_licence_tdm_research_use":
        "Freely distributed by the issuing organisation for education/clinical use, no explicit open licence. "
        "Included for local, non-commercial research indexing under text-and-data-mining exceptions "
        "(UK CDPA s.29A, EU Directive 2019/790 art. 3); passages are not redistributed. Further review required "
        "before any public deployment.",
    "excluded_reuse_not_established":
        "Not collected: authorisation of the hosting site to distribute the copyrighted book could not be established.",
}

TOPIC_RULES = [
    (r"psoria", "psoriasis"),
    (r"atopic", "atopic dermatitis / eczema"),
    (r"contact dermatitis", "contact dermatitis"),
    (r"acne", "acne"),
    (r"alopecia|hair", "hair and scalp disorders"),
    (r"vitiligo|pigment|depigment", "pigmentary disorders"),
    (r"urticaria", "urticaria"),
    (r"bullous|pemphig", "autoimmune bullous diseases"),
    (r"biopsy|dermatopathology", "skin biopsy / dermatopathology"),
    (r"dermatoscop", "dermatoscopy"),
    (r"scar|keloid", "scars"),
    (r"genetic", "genetics in dermatology"),
    (r"surgery|procedure", "dermatologic surgery"),
    (r"cosmetic", "cosmetic dermatology"),
    (r"keratinocyte", "skin biology"),
    (r"abscess", "skin infections"),
    (r"lupus|scleroderma|morphea|lichen", "inflammatory / autoimmune dermatoses"),
    (r"zoster|scabies|pediculosis", "skin infections / infestations"),
    (r"carcinoma|melanoma|keratosis|dermatofibrosarcoma|merkel", "skin cancer"),
    (r"photo|porphyria", "photodermatology"),
    (r"pruritus", "pruritus"),
    (r"ulcer", "leg ulcers"),
    (r"hidradenitis", "hidradenitis suppurativa"),
]


def medical_topic(*texts: str | None) -> str:
    joined = " ".join(t for t in texts if t).lower()
    for pattern, topic in TOPIC_RULES:
        if re.search(pattern, joined):
            return topic
    return "general dermatology"


def intechopen_chapter_licence(html: str) -> tuple[str | None, str | None]:
    """Licence of the chapter itself (the 'Licensee IntechOpen' statement).

    Some chapters also link to other licences for third-party figures; those
    links are ignored here.
    """
    soup = BeautifulSoup(html, "html.parser")
    fallback = None
    for a in soup.find_all("a", href=re.compile(r"creativecommons\.org/licenses")):
        context = a.parent.get_text(" ", strip=True) if a.parent else ""
        url = a["href"]
        if re.search(r"licensee intechopen|this chapter is distributed", context, re.I):
            m = re.search(r"licenses/([a-z\-]+)/(\d\.\d)", url)
            return url, (f"CC {m.group(1).upper()} {m.group(2)}" if m else "Creative Commons")
        fallback = fallback or url
    if fallback:
        m = re.search(r"licenses/([a-z\-]+)/(\d\.\d)", fallback)
        return fallback, (f"CC {m.group(1).upper()} {m.group(2)}" if m else "Creative Commons")
    return None, None


def build_global_metadata(write: bool = True) -> list[dict[str, Any]]:
    """Merge and enrich all source manifests into ``data/raw/metadata.jsonl``."""
    records: dict[str, dict[str, Any]] = {}

    # --- IntechOpen chapters (HTML) + PDF full text for legacy chapters
    pdf_by_id = {r["document_id"]: r for r in read_jsonl(RAW / "intechopen" / "chapter_pdfs" / "metadata.jsonl")}
    for r in read_jsonl(RAW / "intechopen" / "metadata.jsonl"):
        rec = dict(r)
        html = (ROOT / r["local_path"]).read_text(encoding="utf-8")
        lic_url, lic_name = intechopen_chapter_licence(html)
        rec["license_url"] = lic_url
        rec["license_name"] = lic_name
        rec["license_status"] = LICENCE_STATUS["open"] if lic_url and "creativecommons" in lic_url else LICENCE_STATUS["tdm"]
        rec["license_review_required"] = rec["license_status"] != LICENCE_STATUS["open"]
        rec["issuing_organization"] = "IntechOpen (open access publisher)"
        rec["language"] = "en"
        rec["medical_topic"] = medical_topic(r.get("book_title"), r.get("title"))
        rec["html_page_path"] = r["local_path"]
        if r["document_id"] in pdf_by_id:
            p = pdf_by_id[r["document_id"]]
            rec.update({"local_path": p["pdf_local_path"], "file_format": "pdf", "fulltext_url": p["pdf_url"],
                        "page_count": p["page_count"], "fulltext_sha256": p["sha256"],
                        "fulltext_note": "HTML page has metadata only; full text from publisher PDF"})
        records[rec["document_id"]] = rec

    # --- BAD handbook
    for r in read_jsonl(RAW / "bad" / "metadata.jsonl"):
        rec = dict(r)
        rec.update({"license_name": "© British Association of Dermatologists (free educational distribution)",
                    "license_status": LICENCE_STATUS["tdm"], "license_review_required": True,
                    "issuing_organization": "British Association of Dermatologists",
                    "medical_topic": "general dermatology"})
        records[rec["document_id"]] = rec

    # --- EDF guidelines
    for r in read_jsonl(RAW / "edf_guidelines" / "metadata.jsonl"):
        rec = dict(r)
        detected = r.get("license_detected_in_pdf")
        if detected and detected.lower().startswith("cc"):
            rec["license_name"] = detected
            rec["license_status"] = LICENCE_STATUS["open"]
        else:
            rec["license_name"] = detected or "© issuing societies (freely downloadable from EDF)"
            rec["license_status"] = LICENCE_STATUS["tdm"]
        rec["license_review_required"] = rec["license_status"] != LICENCE_STATUS["open"]
        rec["medical_topic"] = medical_topic(r.get("disease"), r.get("title"))
        records[rec["document_id"]] = rec

    rows = list(records.values())
    validate_metadata(rows)
    if write:
        write_jsonl(GLOBAL_METADATA, rows)
        log.info("Global metadata: %d documents -> %s", len(rows), GLOBAL_METADATA)
    return rows


REQUIRED_FIELDS = ["document_id", "title", "source", "source_url", "file_format", "local_path",
                   "document_type", "license_status"]


def validate_metadata(rows: list[dict[str, Any]]) -> None:
    """Fail loudly on duplicate ids, missing required fields or missing files."""
    ids = [r["document_id"] for r in rows]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"Duplicate document ids: {sorted(dup)[:5]}")
    for r in rows:
        missing = [f for f in REQUIRED_FIELDS if not r.get(f)]
        if missing:
            raise ValueError(f"{r.get('document_id')}: missing required fields {missing}")
        if not (ROOT / r["local_path"]).is_file():
            raise FileNotFoundError(f"{r['document_id']}: local file not found {r['local_path']}")
        if not (r.get("publication_date") or r.get("version")):
            log.warning("%s: no publication date/version", r["document_id"])


EXCLUDED_CANDIDATES = [
    {
        "document_id": "cases100_dermatology",
        "title": "100 Cases in Dermatology",
        "source": "CRC Press / Hodder Arnold (commercial textbook), hosted by NamDU library server",
        "source_url": "https://namdu.uz/media/Books/pdf/2024/12/02/NamDU-ARM-14650-100_CASES_in_Dermatology.pdf",
        "file_format": "pdf",
        "document_type": "clinical_cases_book",
        "publication_date": "2011",
        "local_path": "",
        "license_status": LICENCE_STATUS["excluded"],
        "included_in_corpus": False,
        "exclusion_reason": "Commercial copyrighted textbook; no evidence that the hosting university server "
                            "is authorised to redistribute it. Not downloaded.",
    }
]
