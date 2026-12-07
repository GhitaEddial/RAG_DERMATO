"""Polite, auditable collection of the remaining raw documents.

Two collectors complete the corpus started in notebooks 01 and 02:

1. ``collect_edf_guidelines`` — European Dermatology Forum clinical guidelines.
   The public listing page is parsed, every row is classified (guideline,
   appendix, methods report, ...), and only *actual clinical guidelines* hosted
   by the EDF are downloaded. Every decision (kept or excluded, and why) is
   written to ``data/raw/edf_guidelines/selection_log.jsonl``.

2. ``collect_intechopen_chapter_pdfs`` — 83 older IntechOpen chapters
   (2011-2013 books) are published as "PDF-only": their HTML page contains the
   metadata and the CC BY 3.0 licence but not the full text. The full text is
   the publisher's PDF at ``https://cdn.intechopen.com/pdfs/<id>.pdf``.

Rules applied by both collectors: robots.txt is checked, a delay separates
requests, HTTP 401/403/429 stops the run (never bypassed), downloads are
validated (PDF magic bytes, page count) before being written atomically, and
already-downloaded valid files are reused.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import pymupdf
import requests
from bs4 import BeautifulSoup

from .utils import RAW, ROOT, get_logger, read_jsonl, rel, sha256_file, write_jsonl

log = get_logger("collection")

USER_AGENT = "DermatologyResearchIndexer/1.0 (academic retrieval project)"
DELAY_S = 2.0

EDF_BASE = "https://www.guidelines.edf.one"
EDF_LISTING = EDF_BASE + "/edf-guidelines-and-consensus-statements"
EDF_DIR = RAW / "edf_guidelines"
INTECH_DIR = RAW / "intechopen"
INTECH_PDF_DIR = INTECH_DIR / "chapter_pdfs"


class AccessBlocked(RuntimeError):
    """Raised when a server refuses access; the collection must stop."""


class PoliteSession:
    """requests.Session with robots.txt checks and a minimum delay between calls."""

    def __init__(self, delay: float = DELAY_S):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.delay = delay
        self._last = 0.0
        self._robots: dict[str, RobotFileParser] = {}

    def _allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            parser = RobotFileParser(origin + "/robots.txt")
            res = self.session.get(origin + "/robots.txt", timeout=30)
            if res.status_code in (404, 410):
                parser.parse(["User-agent: *", "Disallow:"])
            elif res.ok:
                parser.parse(res.text.splitlines())
            else:
                raise AccessBlocked(f"Cannot read robots.txt for {origin} (HTTP {res.status_code})")
            self._robots[origin] = parser
        return self._robots[origin].can_fetch(USER_AGENT, url)

    def get(self, url: str, **kwargs) -> requests.Response:
        if not self._allowed(url):
            raise AccessBlocked(f"robots.txt disallows {url}")
        time.sleep(max(0.0, self.delay - (time.monotonic() - self._last)))
        try:
            res = self.session.get(url, timeout=(20, 120), **kwargs)
        finally:
            self._last = time.monotonic()
        if res.status_code in (401, 403, 429):
            raise AccessBlocked(f"HTTP {res.status_code} for {url}: stop and review access rules")
        res.raise_for_status()
        return res


def validate_pdf_bytes(content: bytes) -> int:
    """Return the page count of a valid, unencrypted PDF, otherwise raise."""
    if not content.startswith(b"%PDF-"):
        raise ValueError("not a PDF (missing %PDF- header)")
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        if doc.needs_pass:
            raise ValueError("encrypted PDF")
        if doc.page_count < 1:
            raise ValueError("PDF without pages")
        return doc.page_count


def download_pdf(session: PoliteSession, url: str, dest) -> tuple[int, bool]:
    """Download ``url`` to ``dest`` unless a valid copy exists. Returns (pages, downloaded)."""
    if dest.exists():
        try:
            return validate_pdf_bytes(dest.read_bytes()), False
        except ValueError:
            log.warning("Existing file %s is invalid; downloading again", dest.name)
    content = session.get(url).content
    pages = validate_pdf_bytes(content)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(content)
    tmp.replace(dest)
    return pages, True


def detect_pdf_licence(path) -> str | None:
    """Look for an explicit Creative Commons statement in the first/last pages."""
    with pymupdf.open(path) as doc:
        pages = list(range(min(2, doc.page_count))) + list(range(max(0, doc.page_count - 1), doc.page_count))
        text = " ".join(doc[i].get_text() for i in sorted(set(pages)))
    text = re.sub(r"\s+", " ", text)
    url = re.search(r"creativecommons\.org/licenses/([a-z\- ]+?)/ ?(\d\.\d)", text, re.I)
    if url:
        return "CC " + url.group(1).replace(" ", "").upper() + " " + url.group(2)
    m = re.search(r"Creative Commons (Attribution[\w\s\-]*?)(?:License|Licence)", text, re.I)
    if m:
        return "CC " + re.sub(r"\s+", " ", m.group(1)).strip()
    if re.search(r"open access article", text, re.I):
        return "open access (statement in PDF)"
    return None


# --------------------------------------------------------------------------- #
# EDF guidelines
# --------------------------------------------------------------------------- #
EXCLUDE_PATTERNS = [
    (r"appendix", "appendix"),
    (r"methods? report", "methods report"),
    (r"evidence report", "evidence report"),
    (r"abbreviation", "list of abbreviations"),
    (r"^table|table s\d", "supplementary table"),
    (r"slides", "implementation slides"),
    (r"title page", "title page"),
]
# STI management guidelines issued by IUSTI fall outside general clinical dermatology.
IUSTI_STI_TOPICS = re.compile(
    r"chancroid|chlamydia|genital herpes|gonorrh|hiv|lymphogranuloma|partners of persons|"
    r"mycoplasma|proctitis|syphilis|balanoposthitis|anogenital warts|molluscum", re.I)
# Documents superseded by a newer complete guideline on the same page.
SUPERSEDED = {
    ("Actinic Keratosis", "Guideline", "2015"): "superseded by the 2023 EADO/EDF/EADV/UEMS actinic keratosis guideline",
}
ISSUER_RE = re.compile(r"\(([^)]+)\)\s*$")


def parse_edf_listing(html: str) -> list[dict]:
    """Parse every document row of the EDF listing page (no network access)."""
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for item in soup.select(".guidelines-list__item"):
        collapse = item.find_parent(class_="accordion-collapse")
        section = "edf" if collapse and collapse.get("id", "").endswith("category-0-collapse") else "approved_by_edf"
        label = item.select_one(".guidelines-list__item-label")
        topic = label.get_text(" ", strip=True) if label else "?"
        for row in item.select(".guidelines-list__row--item"):
            cols = [c.get_text(" ", strip=True) for c in row.find_all("div", recursive=False)]
            link = row.find("a", href=True)
            year = re.search(r"(19|20)\d{2}", cols[1]).group(0) if len(cols) > 1 and re.search(r"(19|20)\d{2}", cols[1]) else None
            rows.append({
                "listing_section": section,
                "topic": topic,
                "document_label": cols[0] if cols else "",
                "year": year,
                "href": urljoin(EDF_BASE, link["href"]) if link else None,
                "edf_document_id": row.get("data-document-id"),
            })
    return rows


def classify_edf_row(row: dict) -> tuple[bool, str]:
    """Return (keep, reason) for one listing row, following the project rules."""
    label = row["document_label"].lower()
    href = row["href"] or ""
    for pattern, reason in EXCLUDE_PATTERNS:
        if re.search(pattern, label):
            return False, f"excluded: {reason}"
    key = (row["topic"], row["document_label"], row["year"])
    if key in SUPERSEDED:
        return False, f"excluded: {SUPERSEDED[key]}"
    if row["listing_section"] == "approved_by_edf" and IUSTI_STI_TOPICS.search(row["topic"]):
        return False, "excluded: IUSTI sexually-transmitted-infection guideline (outside general dermatology scope)"
    is_guideline = label.startswith("guideline") or "consensus" in label or "guideline" in label
    if not is_guideline:
        return False, "excluded: not a clinical guideline"
    if not href.startswith(EDF_BASE + "/files/") or not href.lower().endswith(".pdf"):
        return False, "excluded: external link (living guideline / journal article not hosted by EDF)"
    return True, "kept: clinical guideline PDF hosted by EDF"


def _edf_document_id(row: dict) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", f"{row['topic']} {row['document_label']}".lower()).strip("_")
    slug = re.sub(r"_+", "_", slug)[:80]
    return f"edf_{slug}_{row['year']}"


def collect_edf_guidelines(session: PoliteSession | None = None) -> list[dict]:
    """Download the selected EDF guidelines and write the source manifest."""
    session = session or PoliteSession()
    EDF_DIR.mkdir(parents=True, exist_ok=True)
    pdf_dir = EDF_DIR / "pdfs"
    pdf_dir.mkdir(exist_ok=True)

    listing_path = EDF_DIR / "listing.html"
    if listing_path.exists():
        html = listing_path.read_text(encoding="utf-8")
    else:
        html = session.get(EDF_LISTING).text
        listing_path.write_text(html, encoding="utf-8")

    rows = parse_edf_listing(html)
    log.info("EDF listing rows: %d", len(rows))
    selection, records, errors = [], [], []
    previous = {r["document_id"]: r for r in read_jsonl(EDF_DIR / "metadata.jsonl")}

    for row in rows:
        keep, reason = classify_edf_row(row)
        selection.append({**row, "kept": keep, "reason": reason})
        if not keep:
            continue
        doc_id = _edf_document_id(row)
        dest = pdf_dir / (doc_id + ".pdf")
        try:
            pages, downloaded = download_pdf(session, row["href"], dest)
        except AccessBlocked:
            raise
        except Exception as exc:  # recorded, not ignored
            errors.append({"document_id": doc_id, "url": row["href"], "error": str(exc)})
            log.error("EDF download failed %s: %s", row["href"], exc)
            continue
        sha = sha256_file(dest)
        old = previous.get(doc_id, {})
        issuer = ISSUER_RE.search(row["topic"])
        topic_clean = ISSUER_RE.sub("", row["topic"]).strip()
        title = topic_clean if row["document_label"].lower() == "guideline" else f"{topic_clean} — {row['document_label']}"
        licence = detect_pdf_licence(dest)
        records.append({
            "document_id": doc_id,
            "source": "European Dermatology Forum",
            "issuing_organization": issuer.group(1) if issuer else "EDF",
            "document_type": "clinical_guideline",
            "title": f"European guideline: {title}",
            "disease": topic_clean,
            "guideline_part": row["document_label"],
            "authors": [],
            "publication_date": row["year"],
            "version": row["year"],
            "doi": None,
            "license_url": None,
            "license_detected_in_pdf": licence,
            "license_review_required": licence is None,
            "language": "en",
            "page_count": pages,
            "source_url": row["href"],
            "listing_url": EDF_LISTING,
            "local_path": rel(dest),
            "file_format": "pdf",
            "collected_at": old.get("collected_at") if old.get("sha256") == sha else datetime.now(timezone.utc).isoformat(),
            "sha256": sha,
        })
        log.info("%s %s (%d pages)", "downloaded" if downloaded else "reused", doc_id, pages)

    write_jsonl(EDF_DIR / "selection_log.jsonl", selection)
    write_jsonl(EDF_DIR / "metadata.jsonl", records)
    write_jsonl(EDF_DIR / "errors.jsonl", errors)
    log.info("EDF: %d kept / %d rows, %d errors", len(records), len(rows), len(errors))
    return records


# --------------------------------------------------------------------------- #
# IntechOpen PDF-only chapters
# --------------------------------------------------------------------------- #
def intechopen_html_has_fulltext(html: str) -> bool:
    """A chapter page has full text when it contains numbered section headings."""
    soup = BeautifulSoup(html, "html.parser")
    return bool(soup.select("div.section h2.heading, div.section h3.heading"))


def collect_intechopen_chapter_pdfs(session: PoliteSession | None = None) -> list[dict]:
    """Download the publisher PDF of chapters whose HTML page has no full text."""
    session = session or PoliteSession()
    INTECH_PDF_DIR.mkdir(parents=True, exist_ok=True)
    chapters = read_jsonl(INTECH_DIR / "metadata.jsonl")
    previous = {r["document_id"]: r for r in read_jsonl(INTECH_PDF_DIR / "metadata.jsonl")}
    records, errors = [], []
    for ch in chapters:
        html_path = ROOT / ch["local_path"]
        html = html_path.read_text(encoding="utf-8")
        if intechopen_html_has_fulltext(html):
            continue
        soup = BeautifulSoup(html, "html.parser")
        link = soup.find("a", href=re.compile(r"cdn\.intechopen\.com%2Fpdfs%2F\d+\.pdf|cdn\.intechopen\.com/pdfs/\d+\.pdf"))
        chapter_num = ch["document_id"].split("_", 1)[1]
        url = f"https://cdn.intechopen.com/pdfs/{chapter_num}.pdf"
        if link is None:
            log.warning("%s: no PDF link in HTML; trying canonical CDN URL", ch["document_id"])
        dest = INTECH_PDF_DIR / f"{chapter_num}.pdf"
        try:
            pages, downloaded = download_pdf(session, url, dest)
        except AccessBlocked:
            raise
        except Exception as exc:
            errors.append({"document_id": ch["document_id"], "url": url, "error": str(exc)})
            log.error("IntechOpen PDF failed %s: %s", url, exc)
            continue
        sha = sha256_file(dest)
        old = previous.get(ch["document_id"], {})
        records.append({
            "document_id": ch["document_id"],
            "pdf_url": url,
            "pdf_local_path": rel(dest),
            "page_count": pages,
            "reason": "HTML chapter page contains metadata only (PDF-only legacy chapter)",
            "collected_at": old.get("collected_at") if old.get("sha256") == sha else datetime.now(timezone.utc).isoformat(),
            "sha256": sha,
        })
        log.info("%s chapter PDF %s (%d pages)", "downloaded" if downloaded else "reused", chapter_num, pages)
    write_jsonl(INTECH_PDF_DIR / "metadata.jsonl", records)
    write_jsonl(INTECH_PDF_DIR / "errors.jsonl", errors)
    log.info("IntechOpen PDF-only chapters: %d collected, %d errors", len(records), len(errors))
    return records
