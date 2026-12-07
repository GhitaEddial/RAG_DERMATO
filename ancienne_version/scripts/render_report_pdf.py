"""Render reports/week1/etat_avancement.md to a printable A4 PDF (max. 2 pages).

Usage:
    python scripts/render_report_pdf.py

Markdown -> HTML (markdown-it-py) -> PDF (headless Chromium via Playwright).
The script fails if the PDF exceeds two pages.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pymupdf  # noqa: E402
from markdown_it import MarkdownIt  # noqa: E402

from src.utils import REPORTS  # noqa: E402

CSS = """
@page { size: A4; margin: 13mm 14mm 12mm 14mm; }
body { font-family: "Helvetica Neue", Arial, sans-serif; font-size: 9.1pt; line-height: 1.32; color: #111; }
h1 { font-size: 14pt; margin: 0 0 3px 0; color: #0b3c5d; }
h2 { font-size: 10.6pt; margin: 8px 0 3px 0; color: #0b3c5d; border-bottom: 1px solid #c9d6e3; padding-bottom: 1px; }
p { margin: 2px 0 4px 0; text-align: justify; }
ul { margin: 1px 0 4px 16px; padding: 0; } li { margin: 0 0 1px 0; }
table { border-collapse: collapse; width: 100%; margin: 3px 0 5px 0; font-size: 8.3pt; }
th, td { border: 1px solid #b8c4d0; padding: 1.5px 4px; text-align: left; vertical-align: top; }
th { background: #e8eff6; }
code { font-size: 8.2pt; background: #f3f5f7; padding: 0 2px; }
em { color: #333; }
"""


def main() -> int:
    md_path = REPORTS / "etat_avancement.md"
    pdf_path = REPORTS / "etat_avancement.pdf"
    body = MarkdownIt("commonmark").enable("table").render(md_path.read_text(encoding="utf-8"))
    html = f"<!doctype html><html lang='fr'><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content(html, wait_until="load")
        page.pdf(path=str(pdf_path), format="A4", print_background=True, prefer_css_page_size=True)
        browser.close()
    with pymupdf.open(pdf_path) as doc:
        n = doc.page_count
    print(f"{pdf_path} : {n} page(s)")
    if n > 2:
        print("ERROR: the progress report must not exceed two pages")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
