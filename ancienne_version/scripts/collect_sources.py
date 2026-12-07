"""Complete the raw corpus: EDF guidelines + IntechOpen PDF-only chapters.

Usage (from the project root):
    python scripts/collect_sources.py

Already-downloaded valid files are reused, so the script is safe to rerun.
The 100 Cases in Dermatology book is deliberately NOT collected (see
reports/week1/licence_assessment.md).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.collection import PoliteSession, collect_edf_guidelines, collect_intechopen_chapter_pdfs  # noqa: E402

if __name__ == "__main__":
    session = PoliteSession()
    collect_edf_guidelines(session)
    collect_intechopen_chapter_pdfs(session)
