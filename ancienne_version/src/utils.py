"""Shared utilities: project paths, configuration, JSONL I/O, hashing and logging.

Every other module imports its paths from here so that the whole project works
from any working directory (project root, ``notebooks/`` or ``scripts/``).
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Iterator

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "retrieval_config.json"

DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
INDEXES = DATA / "indexes"
EVALUATION = DATA / "evaluation"
REPORTS = ROOT / "reports" / "week1"
FIGURES = REPORTS / "figures"

GLOBAL_METADATA = RAW / "metadata.jsonl"
DOCUMENTS_PATH = PROCESSED / "documents.jsonl"
PASSAGES_PATH = PROCESSED / "passages.jsonl"


def rel(path: Path | str) -> str:
    """Return a POSIX path relative to the project root (portable in metadata)."""
    return Path(path).resolve().relative_to(ROOT).as_posix()


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load the single JSON configuration file shared by scripts and notebooks."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# JSONL
# --------------------------------------------------------------------------- #
def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSON-Lines file. A missing file returns an empty list."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:  # never silently skip corrupt lines
                raise ValueError(f"{path}:{n}: invalid JSON ({exc})") from exc
    return rows


def iter_jsonl(path: Path | str) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path | str, rows: Iterable[dict[str, Any]]) -> int:
    """Atomically write rows to a JSONL file and return the number of rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def write_json(path: Path | str, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_logger(name: str) -> logging.Logger:
    """Small logging helper with a consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
