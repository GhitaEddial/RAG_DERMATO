"""Document parsing (HTML + PDF) and conservative text preprocessing.

Representation produced for every document (``data/processed/documents.jsonl``)::

    {
      "document_id": ..., "title": ..., ...source metadata...,
      "blocks": [
         {"kind": "heading"|"paragraph"|"list"|"table"|"caption",
          "text": "...", "level": 1 (headings only),
          "section_path": ["2. Clinical features", "2.1 Morphology"],
          "page": 12 (PDF) or None (HTML), "anchor": "sec_2" (HTML) or None}
      ],
      "text": "full cleaned text", "n_words": ..., "quality": {...}
    }

Design principles (medical text):
* Never strip punctuation, digits, units (mg, %, µg/kg), negations or abbreviations.
* No stemming/lemmatisation: the embedding model receives natural text.
* Every removal is rule-based, logged in the per-document quality report and
  limited to non-medical boilerplate (menus, licence banners, running headers,
  page numbers, bibliographies, bracketed citation numbers).
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, NavigableString, Tag

from .utils import ROOT, get_logger

log = get_logger("preprocessing")

# --------------------------------------------------------------------------- #
# 1. Unicode / whitespace normalisation
# --------------------------------------------------------------------------- #
_CHAR_MAP = {
    " ": " ", " ": " ", " ": " ", " ": " ", " ": " ",
    "­": "", "​": "", "‌": "", "‍": "", "﻿": "",
    "‐": "-", "‑": "-",
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
    "‘": "'", "’": "'", "“": '"', "”": '"',
}
# Glyphs of the Adobe "Symbol" font extracted as Private Use Area code points (U+F0xx).
# They encode Greek letters and math signs that matter clinically (TNF-α, IFN-γ, µg, ≥, ±).
_SYMBOL_PUA = {
    0xF061: "α", 0xF062: "β", 0xF063: "χ", 0xF064: "δ", 0xF065: "ε", 0xF066: "φ", 0xF067: "γ", 0xF068: "η",
    0xF069: "ι", 0xF06B: "κ", 0xF06C: "λ", 0xF06D: "µ", 0xF06E: "ν", 0xF070: "π", 0xF071: "θ", 0xF072: "ρ",
    0xF073: "σ", 0xF074: "τ", 0xF075: "υ", 0xF077: "ω", 0xF078: "ξ", 0xF079: "ψ", 0xF07A: "ζ", 0xF044: "Δ",
    0xF0B0: "°", 0xF0B1: "±", 0xF0B3: "≥", 0xF0A3: "≤", 0xF0B4: "×", 0xF0AE: "→", 0xF0B7: "-", 0xF02D: "-",
    0xF0BB: "≈", 0xF03C: "<", 0xF03E: ">", 0xF03D: "=", 0xF02B: "+", 0xF0A7: "-", 0xF0D8: "-", 0xF0FC: "-",
    0xF046: "Φ", 0xF0AD: "↑", 0xF0AF: "↓", 0xF0AC: "←", 0xF0E0: "◊",
    0xF0D2: "®", 0xF0E2: "®", 0xF8E8: "®", 0xF0D3: "©", 0xF0E3: "©", 0xF0D4: "™", 0xF0E4: "™", 0xF8EA: "™",
    # bracket-building pieces carry no meaning once linearised
    0xF0E6: "", 0xF0E7: "", 0xF0E8: "", 0xF0E9: "", 0xF0EA: "", 0xF0EB: "", 0xF0F6: "", 0xF0F7: "", 0xF0F8: "",
}
# Remaining Symbol-font code points U+F020-U+F03F are plain ASCII punctuation and digits.
_SYMBOL_PUA.update({0xF000 + c: chr(c) for c in range(0x20, 0x40) if 0xF000 + c not in _SYMBOL_PUA})
_CHAR_MAP.update({chr(k): v for k, v in _SYMBOL_PUA.items()})
_CHAR_TABLE = str.maketrans(_CHAR_MAP)
_UMLAUT = {"a": "ä", "o": "ö", "u": "ü", "A": "Ä", "O": "Ö", "U": "Ü"}
_BULLETS = "●▪•◦■□➢►▸–‣⁃∙·"


def normalize_unicode(text: str) -> str:
    """NFC normalisation + targeted character fixes.

    NFKC is *not* used on purpose: it would turn "m²" into "m2" or "½" into
    "1⁄2" and alter some medical symbols. Only ligatures, invisible characters,
    exotic spaces and typographic quotes are mapped explicitly; µ, ±, ≥, ° are kept.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_CHAR_TABLE)
    # Wiley PDFs encode the diaeresis as a separate "€" glyph: "Universit€atsklinik" -> "Universitätsklinik"
    return re.sub(r"€([aouAOU])", lambda m: _UMLAUT[m.group(1)], text)


def normalize_whitespace(text: str) -> str:
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_CITATION_RE = re.compile(r"\s?\[\s*\d{1,3}(?:\s*[,;–\-]\s*\d{1,3})*\s*\]")


def remove_citation_markers(text: str) -> str:
    """Remove bibliographic call-outs such as "[12]" or "[3–5, 9]".

    They carry no medical meaning, would be matched as numbers by lexical
    models, and the bibliography itself is excluded from the corpus.
    """
    return _CITATION_RE.sub("", text)


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def clean_text(text: str) -> str:
    """Full conservative cleaning chain used for every extracted block."""
    text = normalize_unicode(text)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)        # converter markers ("Start of picture text")
    text = _EMAIL.sub("[email]", text)                          # no personal contact data in passages
    text = remove_citation_markers(text)
    text = re.sub(r"\s+([,.;:)])", r"\1", text)   # spaces left before punctuation
    text = re.sub(r"\(\s*\)", "", text)           # "( )" left by removed citations
    return normalize_whitespace(text)


# Back-matter / non-medical sections excluded from the searchable corpus.
EXCLUDED_SECTION_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s*|[IVXL]+\.?\s+)?("
    r"(general\s+|further\s+|uncategori[sz]ed\s+)?references?|bibliography|literature( cited)?|how to (reference|cite)|"
    r"intech (europe|china)|credit authorship contribution statement|corresponding author|"
    r"the work under consideration for publication|(table\s+of\s+)?contents|acknowledg(e)?ments?|conflicts? of interests?|"
    r"declaration of interests?|disclosures?|funding|author(s)?'? contributions?|author details|"
    r"abbreviations|list of abbreviations|nomenclature|notes|thanks|additional information|"
    r"author information|ethics statement|competing interests?|disclaimer|funding sources?|"
    r"conflicts? of interests? statements?|declarations? of interests?|financial disclosures?"
    r")\s*:?\s*$", re.I)


def is_excluded_section(heading: str) -> bool:
    return bool(EXCLUDED_SECTION_RE.match(heading.strip().strip("*_# ")))


# --------------------------------------------------------------------------- #
# 2. HTML parsing (IntechOpen chapters)
# --------------------------------------------------------------------------- #
_HEADING_LEVEL = {"h2": 1, "h3": 2, "h4": 3, "h5": 4}


def _text_of(node: Tag) -> str:
    """Inline HTML text: source line breaks are not meaningful, so all whitespace collapses to one space."""
    return clean_text(" ".join(node.get_text(" ", strip=True).split()))


def _table_to_text(table: Tag) -> str:
    """Render an HTML table row by row ("cell | cell"), keeping every value."""
    lines = []
    for tr in table.find_all("tr"):
        cells = [_text_of(c) for c in tr.find_all(["th", "td"])]
        cells = [c for c in cells if c]
        if cells:
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def parse_intechopen_html(html: str) -> list[dict[str, Any]]:
    """Extract the scientific content of an IntechOpen chapter page as blocks.

    Kept: abstract, keywords, section headings (3 levels), paragraphs, lists,
    tables (with captions) and figure captions, in reading order.
    Removed: navigation, cookie dialogs, ads (div.ads), author boxes, sidebars,
    related chapters, references and back-matter sections.
    """
    soup = BeautifulSoup(html, "html.parser")
    for junk in soup(["script", "style", "noscript", "svg", "iframe", "form"]):
        junk.decompose()
    blocks: list[dict[str, Any]] = []

    # Abstract + keywords live outside the reader body.
    for intro in soup.select("div.intro"):
        h = intro.find("h2")
        if h and h.get_text(strip=True).lower() == "abstract":
            for p in intro.select("div.body p"):
                t = _text_of(p)
                if t:
                    blocks.append(_block("paragraph", t, ["Abstract"], anchor=p.get("id")))
    kw = soup.select_one("div.keywords")
    if kw:
        words = [_text_of(x) for x in kw.find_all(["a", "span", "li"])]
        words = [w for w in dict.fromkeys(words) if w and w.lower() != "keywords"]
        if words:
            blocks.append(_block("paragraph", "Keywords: " + "; ".join(words), ["Abstract"]))

    body = soup.select_one("div.reader-body")
    if body is None:
        return blocks

    stack: list[str] = []
    excluded_level: list[int | None] = [None]   # level at which an excluded section started
    anchor_stack: list[str | None] = []

    def visit(node: Tag) -> None:
        for child in node.children:
            if isinstance(child, NavigableString) or not isinstance(child, Tag):
                continue
            classes = set(child.get("class") or [])
            if "ads" in classes:
                continue
            if child.name in _HEADING_LEVEL and "heading" in classes:
                level = _HEADING_LEVEL[child.name]
                title = _text_of(child)
                del stack[level - 1:]
                del anchor_stack[level - 1:]
                stack.extend([""] * (level - 1 - len(stack)))
                anchor_stack.extend([None] * (level - 1 - len(anchor_stack)))
                stack.append(title)
                parent_section = child.find_parent("div", class_="section")
                anchor_stack.append(parent_section.get("id") if parent_section else None)
                if excluded_level[0] is not None and level <= excluded_level[0]:
                    excluded_level[0] = None
                if excluded_level[0] is None and is_excluded_section(title):
                    excluded_level[0] = level
                if excluded_level[0] is None:
                    blocks.append(_block("heading", title, [s for s in stack if s], level=level,
                                         anchor=anchor_stack[-1]))
                continue
            if excluded_level[0] is not None:
                if child.name == "div":
                    visit(child)       # still need to see the next heading
                continue
            path = [s for s in stack if s]
            anchor = next((a for a in reversed(anchor_stack) if a), None)
            if child.name == "p":
                t = _text_of(child)
                if t:
                    blocks.append(_block("paragraph", t, path, anchor=child.get("id") or anchor))
            elif child.name in ("ul", "ol"):
                items = [_text_of(li) for li in child.find_all("li", recursive=False)]
                items = [i for i in items if i]
                if items:
                    blocks.append(_block("list", "\n".join("- " + i for i in items), path, anchor=anchor))
            elif "table-wrap" in classes:
                cap = child.select_one(".table-caption")
                table = child.find("table")
                parts = [_text_of(cap)] if cap else []
                if table is not None:
                    parts.append(_table_to_text(table))
                t = "\n".join(p for p in parts if p)
                if t:
                    blocks.append(_block("table", t, path, anchor=child.get("id") or anchor))
            elif child.name == "figure":
                cap = child.find("figcaption")
                if cap:
                    t = _text_of(cap)
                    if t:
                        blocks.append(_block("caption", t, path, anchor=child.get("id") or anchor))
            elif child.name in ("div", "section", "span", "blockquote", "article"):
                visit(child)

    visit(body)
    return blocks


def _block(kind: str, text: str, section_path: list[str], *, level: int | None = None,
           page: int | None = None, anchor: str | None = None) -> dict[str, Any]:
    b = {"kind": kind, "text": text, "section_path": list(section_path), "page": page, "anchor": anchor}
    if level is not None:
        b["level"] = level
    return b


# --------------------------------------------------------------------------- #
# 3. PDF parsing
# --------------------------------------------------------------------------- #
def extract_pdf_pages(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Return per-page Markdown produced by PyMuPDF's layout-aware converter.

    ``pymupdf4llm`` (built on PyMuPDF) restores the reading order of multi-column
    pages, detects headings from font sizes and converts ruled tables to
    Markdown. Pages that fail are re-extracted with plain ``page.get_text()``
    and the error is reported (never silently ignored).
    """
    import pymupdf
    import pymupdf4llm

    errors: list[str] = []
    doc = pymupdf.open(path)
    try:
        chunks = pymupdf4llm.to_markdown(doc, page_chunks=True, ignore_images=True,
                                         ignore_graphics=False, show_progress=False)
        pages = [{"page": c["metadata"]["page_number"], "markdown": c["text"]} for c in chunks]
    except Exception as exc:  # fall back page by page
        errors.append(f"pymupdf4llm failed on whole document: {exc!r}; using plain text extraction")
        pages = []
        for i, page in enumerate(doc, 1):
            pages.append({"page": i, "markdown": page.get_text("text", flags=pymupdf.TEXT_DEHYPHENATE)})
    repaired = 0
    for p in pages:
        if "\ufffd" in p["markdown"] and 1 <= p["page"] <= doc.page_count:
            plain = doc[p["page"] - 1].get_text("text")
            p["markdown"], n = repair_replacement_chars(p["markdown"], plain)
            repaired += n
    if repaired:
        errors.append(f"info: {repaired} U+FFFD characters restored from the plain-text layer")
    if len(pages) != doc.page_count:
        errors.append(f"page count mismatch: {len(pages)} extracted vs {doc.page_count}")
    for p in pages:
        if not p["markdown"].strip():
            errors.append(f"page {p['page']}: no extractable text (scanned page or figure only)")
    doc.close()
    return pages, errors


def repair_replacement_chars(markdown: str, plain: str) -> tuple[str, int]:
    """Restore characters that the Markdown converter replaced by U+FFFD.

    The plain PyMuPDF text layer still contains the original glyph (often a
    Symbol-font code point such as U+F061 = α). For each U+FFFD we look up its
    left context in the plain text and copy the character that follows it,
    after the Symbol-font mapping. Unresolved cases are left as U+FFFD and are
    counted by the quality report.
    """
    plain = normalize_unicode(plain)
    out, last, cursor, repaired = [], 0, 0, 0
    for m in re.finditer("\ufffd", markdown):
        i = m.start()
        ctx = re.sub(r"[*_`#|>\s]+", " ", markdown[max(0, i - 25):i]).strip()[-10:]
        replacement = "\ufffd"
        if len(ctx) >= 3:
            pattern = r"\s*".join(re.escape(ch) for ch in ctx.replace(" ", ""))
            found = re.compile(pattern).search(plain, cursor) or re.compile(pattern).search(plain)
            if found and found.end() < len(plain):
                ch = plain[found.end()]
                if not ch.isspace() and ch != "\ufffd":
                    replacement, cursor = ch, found.end()
                    repaired += 1
        out.append(markdown[last:i] + replacement)
        last = i + 1
    out.append(markdown[last:])
    return "".join(out), repaired


_DIGITS = re.compile(r"\d+")


def _line_key(line: str) -> str:
    return _DIGITS.sub("#", re.sub(r"[*_#`|]", "", line)).strip().lower()


def find_repeated_lines(pages: list[dict[str, Any]], min_share: float = 0.3) -> set[str]:
    """Detect running headers/footers: short lines repeated on >= min_share of pages."""
    if len(pages) < 4:
        return set()
    counts: Counter[str] = Counter()
    for p in pages:
        lines = [l for l in p["markdown"].splitlines() if l.strip()]
        keys = {_line_key(l) for l in lines[:4] + lines[-4:] if len(l) < 300}
        counts.update(k for k in keys if k)
    threshold = max(3, int(min_share * len(pages)))
    return {k for k, n in counts.items() if n >= threshold}


_PAGE_NUMBER = re.compile(r"^\W*(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?\W*$", re.I)
_PDF_BOILERPLATE = re.compile(
    r"licensee intech|distributed under the terms of the creative commons|"
    r"additional information is available at the end of the chapter|"
    r"^https?://dx\.doi\.org/10\.5772|permits unrestricted use, distribution|"
    r"intentionally omitted|^\W*©\s*[\w\s.,&-]{0,80}$|this article is protected by copyright", re.I)
_MD_TABLE_SEP = re.compile(r"^\|?\s*:?-{2,}")


def _strip_md(text: str) -> str:
    text = re.sub(r"\*\*|__|(?<!\w)_(?!\s)|(?<!\s)_(?!\w)|`", "", text)
    text = text.replace("<br>", "\n")
    text = re.sub(r"</?(u|b|i|em|strong|sup|sub|span|mark)\b[^>]*>", "", text)
    return text


_INLINE_TITLE = re.compile(r"^\s*(?:[-*+]\s*)?(?:(?:\*\*)?<u>([^<]{3,80})</u>|\|?\s*\*\*([^*|<]{3,80})\*\*<br>)")


_GENERIC_SUBHEADING = re.compile(r"^(description|presentation|management|complications|prognosis|causes?|types|investigations?|epidemiology|treatment|diagnosis|clinical features|learning (outcomes|objectives))\s*:?$", re.I)


def _inline_title(para_first_line: str) -> str | None:
    """Disease titles typeset as underlined text or as a bold first table cell (BAD handbook)."""
    m = _INLINE_TITLE.match(para_first_line)
    if not m:
        return None
    title = clean_text(_strip_md(m.group(1) or m.group(2)))
    return title if title and not title.endswith((".", ",", ":")) else None


def merge_continuations(blocks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Re-attach wrapped lines that the PDF converter emitted as separate blocks.

    A list item or paragraph that starts with a lower-case word (or a closing
    fragment) and follows a block not ending a sentence is a continuation line.
    """
    out: list[dict[str, Any]] = []
    merged = 0
    for b in blocks:
        body = re.sub(r"^(?:[-*+]|\d+\.)\s+", "", b["text"]) if b["kind"] in ("list", "paragraph") else ""
        prev = out[-1] if out else None
        if (prev is not None and b["kind"] in ("list", "paragraph") and prev["kind"] in ("list", "paragraph")
                and body and (body[0].islower() or body[0] in ")],;")
                and not prev["text"].rstrip().endswith((".", "!", "?", ":"))
                and prev.get("section_path") == b.get("section_path")):
            prev["text"] = prev["text"].rstrip() + " " + body
            if b.get("page") and b.get("page") != prev.get("page"):
                prev["page_end"] = b["page"]
            merged += 1
            continue
        out.append(dict(b))
    return out, merged


def _dehyphenate(text: str, vocab: set[str]) -> str:
    """Join words broken at line ends: "inflam-\\nmation" -> "inflammation".

    The hyphen is removed only if the joined word occurs elsewhere in the same
    document, which keeps genuine compounds such as "anti-inflammatory".
    """
    def repl(m: re.Match) -> str:
        a, b = m.group(1), m.group(2)
        return a + b if (a + b).lower() in vocab else a + "-" + b
    return re.sub(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})", repl, text)


_TOC_ENTRY = re.compile(r"[^.]{0,120}?(?:\.\s?){5,}\s*\d{1,3}\b")


def _is_dotted_toc(text: str) -> bool:
    """Contents lines with dotted leaders ("Introduction ........ 5"): nothing left once entries are removed."""
    if not _TOC_ENTRY.search(text):
        return False
    return len(_TOC_ENTRY.sub(" ", text).split()) < 8


def _is_table_of_contents(rows: list[str], page: int | None) -> bool:
    """A front-matter "Title | page" table: >= 5 two-cell rows whose page numbers increase."""
    if page is None or page > 10 or len(rows) < 5:
        return False
    nums = []
    for r in rows:
        m = re.fullmatch(r"[^|]+\|\s*(\d{1,3})", r)
        if m:
            nums.append(int(m.group(1)))
    return (len(nums) >= 0.8 * len(rows) and all(a <= b for a, b in zip(nums, nums[1:]))
            and nums[-1] - nums[0] >= 5)


def markdown_pages_to_blocks(pages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Convert per-page Markdown to typed blocks with page numbers and section paths."""
    repeated = find_repeated_lines(pages)
    vocab = set(re.findall(r"[a-z]{4,}", " ".join(p["markdown"] for p in pages).lower()))
    stats = Counter()
    blocks: list[dict[str, Any]] = []
    stack: list[str] = []
    under_inline_title = False

    for p in pages:
        md = normalize_unicode(p["markdown"])
        md = re.sub(r"<!--.*?-->", " ", md, flags=re.S)
        md = _dehyphenate(md, vocab)
        # Underlined disease titles may be emitted in the middle of a long line (BAD handbook):
        # start a new paragraph there so that the title is detected as a section heading.
        md = "\n".join(line if line.lstrip().startswith("|") else
                        re.sub(r"(?<=\S)[ \t]+(\*\*<u>[^<\n]{3,80}</u>\*\*)", r"\n\n\1", line)
                        for line in md.splitlines())
        # split into raw paragraphs (blank-line separated), keep tables contiguous
        raw_lines = md.splitlines()
        kept_lines = []
        for line in raw_lines:
            key = _line_key(line)
            if key and key in repeated:
                stats["repeated_header_footer_lines"] += 1
                continue
            if _PAGE_NUMBER.match(line.strip()) and line.strip():
                stats["page_number_lines"] += 1
                continue
            kept_lines.append(line)
        paragraphs: list[list[str]] = [[]]
        for line in kept_lines:
            stripped = line.strip()
            in_table = paragraphs[-1] and paragraphs[-1][-1].lstrip().startswith("|")
            if not stripped:
                paragraphs.append([])
            elif stripped.startswith("|") != bool(in_table) and paragraphs[-1]:
                paragraphs.append([line])
            elif stripped.startswith("#") or re.match(r"^[-*+]\s|^\d+\.\s", stripped):
                paragraphs.append([line])
            else:
                paragraphs[-1].append(line)

        for para in paragraphs:
            if not para:
                continue
            first = para[0].strip()
            inline = _inline_title(first)
            if inline and not first.startswith("#"):
                # generic sub-headings (Management, Complications...) nest under the disease title
                level = 4 if _GENERIC_SUBHEADING.match(inline) else 3
                del stack[level - 1:]
                stack.extend([""] * (level - 1 - len(stack)))
                stack.append(inline)
                blocks.append(_block("heading", inline, [s for s in stack if s], level=level, page=p["page"]))
                stats["inline_titles"] += 1
                under_inline_title = under_inline_title or level == 3
            if first.startswith("#"):
                level = min(len(first) - len(first.lstrip("#")), 4)
                title = clean_text(_strip_md(first.lstrip("#")))
                if under_inline_title and level == 3 and _GENERIC_SUBHEADING.match(title):
                    level = 4          # "Complications" of the disease introduced by the inline title
                elif level <= 3:
                    under_inline_title = False
                rest = para[1:]
                if title and len(title) < 200:
                    del stack[level - 1:]
                    stack.extend([""] * (level - 1 - len(stack)))
                    stack.append(title)
                    blocks.append(_block("heading", title, [s for s in stack if s], level=level, page=p["page"]))
                if not rest:
                    continue
                para = rest
                first = para[0].strip()
            path = [s for s in stack if s]
            if first.startswith("|"):
                rows = []
                for line in para:
                    s = line.strip()
                    if _MD_TABLE_SEP.match(s.strip("|").strip()):
                        continue
                    cells = [clean_text(_strip_md(c)) for c in s.strip("|").split("|")]
                    cells = [re.sub(r"\s*[●▪•■►]\s*", " - ", c.replace("\n", " ")).strip(" -") for c in cells if c]
                    cells = [c for c in cells if c]
                    if cells:
                        rows.append(" | ".join(cells))
                toc_rows = [r for r in rows if _is_dotted_toc(r)]
                if toc_rows:
                    stats["table_of_contents_lines"] += len(toc_rows)
                    rows = [r for r in rows if not _is_dotted_toc(r)]
                if _is_table_of_contents(rows, p["page"]):
                    stats["table_of_contents_tables"] += 1        # "Chapter | page" rows: navigation, not content
                    continue
                if rows:
                    stats["tables"] += 1
                    blocks.append(_block("table", "\n".join(rows), path, page=p["page"]))
                continue
            text = clean_text(_strip_md(" ".join(l.strip() for l in para)))
            text = re.sub(r"^[" + _BULLETS + r"]\s*", "- ", text)
            text = re.sub(r"\s*[●▪•■►]\s*", " - ", text).strip()
            if _is_dotted_toc(text):
                stats["table_of_contents_lines"] += 1
                continue
            if not text or _PDF_BOILERPLATE.search(text):
                if text:
                    stats["boilerplate_paragraphs"] += 1
                continue
            kind = "list" if re.match(r"^([-*+]|\d+\.)\s", text) else "paragraph"
            if kind == "list":
                text = re.sub(r"^[*+]\s", "- ", text)
            if re.match(r"^(figure|fig\.|table)\s*\d+", text, re.I) and len(text) < 400:
                kind = "caption"
            blocks.append(_block(kind, text, path, page=p["page"]))
    return blocks, dict(stats)


def drop_excluded_sections(blocks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Remove references and back-matter sections (and everything nested under them).

    Heading levels inferred from PDF font sizes are unreliable (a "CONTENTS"
    heading may be detected as level 1 and every later heading as level 2), so
    an excluded section ends at the next non-excluded heading of *any* level.
    A bibliography heading in the last 40 % of the document cuts all following
    blocks, because reference lists are rarely followed by a new heading.
    """
    out, removed, skip_level = [], 0, None
    n = len(blocks)
    for i, b in enumerate(blocks):
        if b["kind"] == "heading":
            lvl = b.get("level", 1)
            if skip_level is not None and not is_excluded_section(b["text"]):
                skip_level = None
            if skip_level is None and is_excluded_section(b["text"]):
                if re.match(r"^\W*(\d+\.?\s*|[IVXL]+\.?\s+)?((general\s+|uncategori[sz]ed\s+)?references?|bibliography|literature( cited)?)\W*$", b["text"], re.I) \
                        and b.get("page") is not None and i > 0.6 * n:
                    removed += n - i
                    return out, removed
                skip_level = lvl
        if skip_level is not None:
            removed += 1
            continue
        out.append(b)
    return out, removed


def parse_pdf_document(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Full PDF chain: layout-aware extraction -> blocks -> back-matter removal."""
    pages, errors = extract_pdf_pages(path)
    blocks, stats = markdown_pages_to_blocks(pages)
    blocks, stats["continuation_lines_merged"] = merge_continuations(blocks)
    blocks, removed = drop_excluded_sections(blocks)
    stats["backmatter_blocks_removed"] = removed
    stats["pages"] = len(pages)
    stats["empty_pages"] = sum(1 for p in pages if not p["markdown"].strip())
    return blocks, {"errors": errors, **stats}


def trim_front_matter(blocks: list[dict[str, Any]], max_page: int = 3) -> tuple[list[dict[str, Any]], int]:
    """Drop author/affiliation lines that precede the first real section of a chapter PDF."""
    for i, b in enumerate(blocks):
        if b.get("page") and b["page"] > max_page:
            break
        if b["kind"] == "heading" and re.match(r"^\W*(abstract|summary|1\.?\s+\w|introduction)", b["text"], re.I):
            return blocks[i:], i
    return blocks, 0


# --------------------------------------------------------------------------- #
# 4. Document assembly, language check, quality indicators
# --------------------------------------------------------------------------- #
_EN_STOP = {"the", "of", "and", "in", "to", "is", "a", "with", "for", "are", "by", "or", "be", "as", "on", "that", "this", "which", "from", "may"}
_FR_STOP = {"le", "la", "les", "des", "et", "est", "une", "du", "dans", "pour", "par", "sur", "que", "qui"}
_DE_STOP = {"der", "die", "und", "das", "ist", "mit", "von", "den", "nicht", "zu", "ein", "eine"}


def guess_language(text: str) -> tuple[str, float]:
    """Stop-word profile language check (en / fr / de); returns (lang, en_share)."""
    toks = re.findall(r"[a-zà-ÿ]+", text.lower()[:200_000])
    if not toks:
        return "unknown", 0.0
    en = sum(t in _EN_STOP for t in toks) / len(toks)
    fr = sum(t in _FR_STOP for t in toks) / len(toks)
    de = sum(t in _DE_STOP for t in toks) / len(toks)
    lang = max((en, "en"), (fr, "fr"), (de, "de"))[1] if max(en, fr, de) > 0.05 else "unknown"
    return lang, round(en, 3)


def blocks_to_text(blocks: list[dict[str, Any]]) -> str:
    parts = []
    for b in blocks:
        parts.append(("#" * b.get("level", 1) + " " + b["text"]) if b["kind"] == "heading" else b["text"])
    return "\n\n".join(parts)


def quality_indicators(blocks: list[dict[str, Any]], text: str) -> dict[str, Any]:
    words = text.split()
    kinds = Counter(b["kind"] for b in blocks)
    return {
        "n_blocks": len(blocks),
        "n_headings": kinds.get("heading", 0),
        "n_paragraphs": kinds.get("paragraph", 0),
        "n_lists": kinds.get("list", 0),
        "n_tables": kinds.get("table", 0),
        "n_captions": kinds.get("caption", 0),
        "n_words": len(words),
        "n_chars": len(text),
        "replacement_chars": text.count("�"),
        "non_ascii_share": round(sum(ord(c) > 127 for c in text) / max(1, len(text)), 4),
        "short_line_share": round(sum(len(b["text"]) < 40 for b in blocks if b["kind"] == "paragraph")
                                  / max(1, kinds.get("paragraph", 0)), 3),
        "broken_hyphen_residue": len(re.findall(r"[a-z]- [a-z]", text)),
    }


def process_document(record: dict[str, Any]) -> dict[str, Any]:
    """Parse one inventory record (HTML or PDF) into a processed document."""
    path = ROOT / record["local_path"]
    if not path.is_file():
        raise FileNotFoundError(f"{record['document_id']}: missing file {record['local_path']}")
    fmt = record["file_format"]
    if fmt == "html":
        blocks = parse_intechopen_html(path.read_text(encoding="utf-8"))
        extraction = {"errors": [], "method": "beautifulsoup:intechopen-reader-body"}
    elif fmt == "pdf":
        blocks, extraction = parse_pdf_document(path)
        extraction["method"] = "pymupdf4llm(layout)+rules"
        if record.get("document_type") in ("book_chapter", "clinical_guideline"):
            blocks, n = trim_front_matter(blocks)
            extraction["front_matter_blocks_removed"] = n
    else:
        raise ValueError(f"{record['document_id']}: unsupported format {fmt}")

    # Drop empty/duplicate-in-a-row blocks
    clean_blocks, prev = [], None
    for b in blocks:
        if b["text"] and b["text"] != prev:
            clean_blocks.append(b)
        prev = b["text"]
    text = blocks_to_text(clean_blocks)
    lang, en_share = guess_language(text)
    quality = quality_indicators(clean_blocks, text)
    quality.update({"language_detected": lang, "en_stopword_share": en_share})
    if quality["n_words"] < 300:
        extraction.setdefault("errors", []).append(f"very short document after extraction ({quality['n_words']} words)")
    keep = ["document_id", "title", "source", "issuing_organization", "document_type", "book_title", "authors",
            "publication_date", "version", "doi", "disease", "source_url", "file_format", "local_path",
            "license_status", "language"]
    doc = {k: record.get(k) for k in keep if k in record}
    doc.update({"blocks": clean_blocks, "text": text, "n_words": quality["n_words"],
                "language_detected": lang, "extraction": extraction, "quality": quality})
    return doc
