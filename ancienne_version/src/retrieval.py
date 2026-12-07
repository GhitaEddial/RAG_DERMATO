"""High-level retrieval API used by scripts and notebooks.

    >>> from src.retrieval import DenseRetriever
    >>> r = DenseRetriever.from_disk()          # reloads FAISS + mapping, no re-embedding
    >>> r.search("What is vitiligo?", k=3)      # list of hits with score and metadata
"""
from __future__ import annotations

import textwrap
from typing import Any

from .embeddings import Encoder, primary_encoder
from .utils import INDEXES, load_config, read_jsonl
from .vector_index import LoadedIndex, load_index


class DenseRetriever:
    """Encode the question with the query instruction, search the saved FAISS index."""

    def __init__(self, loaded: LoadedIndex, encoder: Encoder):
        if loaded.config.get("embedding_model") != encoder.model_name:
            raise ValueError(f"index built with {loaded.config.get('embedding_model')}, encoder is {encoder.model_name}")
        self.loaded = loaded
        self.encoder = encoder

    @classmethod
    def from_disk(cls, directory=INDEXES, cfg: dict[str, Any] | None = None) -> "DenseRetriever":
        cfg = cfg or load_config()
        return cls(load_index(directory), primary_encoder(cfg))

    def search(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if k < 1:
            raise ValueError("k must be >= 1")
        q = self.encoder.encode_queries([query])
        return self.loaded.search(q, k)[0]


def load_mapping(directory=INDEXES) -> list[dict[str, Any]]:
    return read_jsonl(directory / "passage_mapping.jsonl")


def format_hit(hit: dict[str, Any], width: int = 110, max_chars: int = 600) -> str:
    text = hit["text"] if len(hit["text"]) <= max_chars else hit["text"][:max_chars] + " [...]"
    lines = [
        f"#{hit['rank']}  score={hit['score']:.4f}  passage_id={hit['passage_id']}",
        f"    title   : {hit.get('title')}",
        f"    source  : {hit.get('source')} — {hit.get('source_url')}",
        f"    location: {hit.get('location')}",
        textwrap.indent(textwrap.fill(text.replace('\n', ' '), width), "    > "),
    ]
    return "\n".join(lines)
