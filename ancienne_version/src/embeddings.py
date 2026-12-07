"""Dense representations: pretrained sentence-embedding models (no training).

An embedding model maps a text to a vector e ∈ R^d such that semantically
similar texts have a high cosine similarity. Here, a BERT-style encoder produces
one contextual vector per token; the sentence vector is the [CLS] vector (BGE)
or the mean of token vectors (PubMedBERT), followed by L2 normalisation.

Asymmetric retrieval: questions are short and passages are long. BGE was
trained with an instruction prepended to *queries only*
("Represent this sentence for searching relevant passages: "), which places
questions and passages in a compatible region of the same vector space.
Passages are encoded without instruction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .utils import get_logger

log = get_logger("embeddings")


def pick_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class Encoder:
    """Thin wrapper around SentenceTransformer that applies the right prefixes."""

    model_name: str
    query_prefix: str = ""
    passage_prefix: str = ""
    normalize: bool = True
    batch_size: int = 64
    max_seq_length: int = 512
    device: str | None = None
    _model: Any = field(default=None, init=False, repr=False)

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self.device = self.device or pick_device()
            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._model.max_seq_length = min(self.max_seq_length, self._model.max_seq_length or self.max_seq_length)
            log.info("Loaded %s on %s (dim=%d, max_seq_length=%d)", self.model_name, self.device,
                     self.dimension, self._model.max_seq_length)
        return self._model

    @property
    def dimension(self) -> int:
        m = self.model
        getter = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
        return int(getter())

    @property
    def revision(self) -> str | None:
        """Hugging Face commit hash of the loaded snapshot (for reproducibility)."""
        try:
            from huggingface_hub import scan_cache_dir
            for repo in scan_cache_dir().repos:
                if repo.repo_id == self.model_name:
                    revs = sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
                    return revs[0].commit_hash if revs else None
        except Exception:  # cache scan is best effort
            return None
        return None

    def _encode(self, texts: list[str], show_progress: bool) -> np.ndarray:
        emb = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=self.normalize,
                                convert_to_numpy=True, show_progress_bar=show_progress)
        return emb.astype(np.float32)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        for q in queries:
            if not q or not q.strip():
                raise ValueError("empty query")
        return self._encode([self.query_prefix + q.strip() for q in queries], show_progress=False)

    def encode_passages(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        return self._encode([self.passage_prefix + t for t in texts], show_progress=show_progress)

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer(text, add_special_tokens=True)["input_ids"])


def primary_encoder(cfg: dict[str, Any]) -> Encoder:
    e = cfg["embedding"]
    return Encoder(e["primary_model"], query_prefix=e["query_instruction"], passage_prefix=e["passage_prefix"],
                   normalize=e["normalize"], batch_size=e["batch_size"], max_seq_length=e["max_seq_length"])
