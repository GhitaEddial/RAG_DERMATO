"""Vector search: NumPy exact search (educational) and persisted FAISS index.

With L2-normalised vectors, cosine similarity equals the inner product:

    cos(q, p) = q·p / (||q|| ||p||) = q·p      when ||q|| = ||p|| = 1

so ``faiss.IndexFlatIP`` (exact, brute-force inner product) returns exactly
the cosine top-k. Row i of the index <-> line i of passage_mapping.jsonl
<-> row i of embeddings.npy: this positional contract is checked on load.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from .utils import INDEXES, get_logger, read_jsonl, sha256_file, write_json, write_jsonl

log = get_logger("vector_index")

# FAISS parallelises search with OpenMP. In this conda environment a second
# OpenMP runtime (torch / scikit-learn) is already loaded, and a multithreaded
# FAISS search then crashes (segmentation fault, reproduced). Exact search over
# ~10^4 vectors takes a few milliseconds on one thread, so one thread is used.
faiss.omp_set_num_threads(1)

MAPPING_FIELDS = ["passage_id", "document_id", "text", "title", "source", "source_url", "document_type",
                  "book_title", "section", "page_start", "page_end", "anchor", "location", "position",
                  "token_count", "publication_date", "license_status"]


# --------------------------------------------------------------------------- #
# Educational exact search with NumPy
# --------------------------------------------------------------------------- #
def numpy_search(query_vecs: np.ndarray, passage_vecs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k by cosine similarity: S = Q · Pᵀ, then sort each row.

    Complexity: O(n·d) per query (n passages, d dimensions) — the same work
    IndexFlatIP performs, with SIMD and multithreading.
    Ties are broken by passage position to make results deterministic.
    """
    q = query_vecs / np.linalg.norm(query_vecs, axis=1, keepdims=True)
    p = passage_vecs / np.linalg.norm(passage_vecs, axis=1, keepdims=True)
    scores = q @ p.T
    k = min(k, p.shape[0])
    idx = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(scores, idx, axis=1), idx


# --------------------------------------------------------------------------- #
# FAISS index + persistence
# --------------------------------------------------------------------------- #
def build_faiss_index(embeddings: np.ndarray):
    if embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("embeddings must be L2-normalised for IndexFlatIP to compute cosine similarity")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


@dataclass
class LoadedIndex:
    index: Any
    embeddings: np.ndarray
    mapping: list[dict[str, Any]]
    config: dict[str, Any]

    def search(self, query_vecs: np.ndarray, k: int) -> list[list[dict[str, Any]]]:
        """Return, for every query, the k best passages with their metadata and score."""
        scores, ids = self.index.search(np.ascontiguousarray(query_vecs, dtype=np.float32), k)
        results = []
        for row_s, row_i in zip(scores, ids):
            hits = []
            for rank, (s, i) in enumerate(zip(row_s, row_i), 1):
                if i < 0:
                    continue
                hits.append({"rank": rank, "score": float(s), "vector_id": int(i), **self.mapping[i]})
            results.append(hits)
        return results


def save_index(index, embeddings: np.ndarray, passages: list[dict[str, Any]], config: dict[str, Any],
               directory: Path = INDEXES) -> dict[str, Any]:
    """Persist index, raw embeddings, positional mapping and configuration."""
    directory.mkdir(parents=True, exist_ok=True)
    if index.ntotal != len(passages) or embeddings.shape[0] != len(passages):
        raise ValueError("index / embeddings / passages size mismatch")
    faiss.write_index(index, str(directory / "faiss.index"))
    np.save(directory / "embeddings.npy", embeddings.astype(np.float32))
    mapping = [{"vector_id": i, **{f: p.get(f) for f in MAPPING_FIELDS}} for i, p in enumerate(passages)]
    write_jsonl(directory / "passage_mapping.jsonl", mapping)
    full = {
        **config,
        "passage_count": len(passages),
        "embedding_dimension": int(embeddings.shape[1]),
        "faiss_ntotal": int(index.ntotal),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": {
            "faiss.index": sha256_file(directory / "faiss.index"),
            "embeddings.npy": sha256_file(directory / "embeddings.npy"),
            "passage_mapping.jsonl": sha256_file(directory / "passage_mapping.jsonl"),
        },
    }
    write_json(directory / "index_config.json", full)
    log.info("Saved index with %d vectors (dim=%d) to %s", index.ntotal, embeddings.shape[1], directory)
    return full


def load_index(directory: Path = INDEXES, verify_hashes: bool = True) -> LoadedIndex:
    """Reload every artifact and check that they are mutually consistent.

    Checks: files exist, SHA-256 match the values recorded at build time,
    index size == number of embeddings == number of mapping lines, vector_id
    of line i equals i, unique passage ids, and the stored vectors are those in
    the FAISS index (reconstruction of a sample).
    """
    directory = Path(directory)
    for name in ("faiss.index", "embeddings.npy", "passage_mapping.jsonl", "index_config.json"):
        if not (directory / name).is_file():
            raise FileNotFoundError(f"missing index artifact: {directory / name}")
    config = json.loads((directory / "index_config.json").read_text(encoding="utf-8"))
    if verify_hashes:
        for name, digest in config.get("files", {}).items():
            if sha256_file(directory / name) != digest:
                raise ValueError(f"checksum mismatch for {name}: artifact modified after build")
    index = faiss.read_index(str(directory / "faiss.index"))
    embeddings = np.load(directory / "embeddings.npy")
    mapping = read_jsonl(directory / "passage_mapping.jsonl")
    n = config["passage_count"]
    if not (index.ntotal == embeddings.shape[0] == len(mapping) == n):
        raise ValueError(f"size mismatch: index={index.ntotal} emb={embeddings.shape[0]} map={len(mapping)} cfg={n}")
    if index.d != embeddings.shape[1] or index.d != config["embedding_dimension"]:
        raise ValueError("dimension mismatch")
    if any(m["vector_id"] != i for i, m in enumerate(mapping)):
        raise ValueError("passage_mapping.jsonl is not in vector order")
    if len({m["passage_id"] for m in mapping}) != n:
        raise ValueError("duplicate passage ids in mapping")
    sample = np.linspace(0, n - 1, num=min(n, 25), dtype=int)
    rec = np.vstack([index.reconstruct(int(i)) for i in sample])
    if not np.allclose(rec, embeddings[sample], atol=1e-6):
        raise ValueError("FAISS vectors differ from embeddings.npy")
    return LoadedIndex(index, embeddings, mapping, config)
