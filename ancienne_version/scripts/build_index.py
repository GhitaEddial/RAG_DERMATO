"""Embed passages, build the FAISS index, persist every artifact.

Usage (from the project root):
    python scripts/build_index.py

Outputs (data/indexes/):
    faiss.index, embeddings.npy, passage_mapping.jsonl, index_config.json,
    build_probe_results.json (top-k of probe queries computed *before* saving,
    used by scripts/verify_index.py to prove reload consistency)
"""
from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401
import numpy as np  # noqa: E402

from src.chunking import embedding_input  # noqa: E402
from src.embeddings import Encoder, primary_encoder  # noqa: E402
from src.utils import INDEXES, PASSAGES_PATH, get_logger, load_config, read_jsonl, sha256_file, write_json  # noqa: E402
from src.vector_index import build_faiss_index, numpy_search, save_index  # noqa: E402

log = get_logger("build_index")

PROBE_QUERIES = [
    "What is psoriasis?",
    "first-line treatment of scabies",
    "Which cells produce melanin in the epidermis?",
    "How is herpes zoster pain managed?",
    "risk factors for squamous cell carcinoma of the skin",
]


def build(encoder: Encoder, passages: list[dict], cfg: dict, directory: Path, probes: bool) -> dict:
    import faiss
    import sentence_transformers
    import torch

    inputs = [embedding_input(p) for p in passages]
    # model token limit: every input must fit, otherwise the end of the passage would be silently truncated
    tok = encoder.model.tokenizer
    lengths = np.array([len(ids) for ids in tok(inputs, add_special_tokens=True)["input_ids"]])
    over = int((lengths > encoder.model.max_seq_length).sum())
    log.info("%s: input tokens median=%d max=%d, over limit=%d", encoder.model_name, np.median(lengths),
             lengths.max(), over)

    t0 = time.time()
    emb = encoder.encode_passages(inputs)
    secs = time.time() - t0
    log.info("Encoded %d passages in %.1fs (%.0f passages/s)", len(inputs), secs, len(inputs) / secs)

    index = build_faiss_index(emb)
    k = cfg["index"]["top_k"]
    probe_out = []
    if probes:
        qv = encoder.encode_queries(PROBE_QUERIES)
        f_scores, f_ids = index.search(qv, 10)
        n_scores, n_ids = numpy_search(qv, emb, 10)
        agree = bool(np.allclose(f_scores, n_scores, atol=1e-5))
        log.info("FAISS vs NumPy exact search: scores equal=%s, top-%d ids equal=%s", agree, k,
                 bool((f_ids[:, :k] == n_ids[:, :k]).all()))
        if not agree:
            raise RuntimeError("FAISS and NumPy exact search disagree")
        probe_out = [{"query": q, "ids": f_ids[i].tolist(), "scores": f_scores[i].tolist(),
                      "passage_ids": [passages[j]["passage_id"] for j in f_ids[i]]}
                     for i, q in enumerate(PROBE_QUERIES)]

    config = {
        "embedding_model": encoder.model_name,
        "model_revision": encoder.revision,
        "embedding_dimension": int(emb.shape[1]),
        "max_seq_length": int(encoder.model.max_seq_length),
        "query_prefix": encoder.query_prefix,
        "passage_prefix": encoder.passage_prefix,
        "embedding_input_template": "{title} | {section}\\n{text}",
        "normalization": "L2 (normalize_embeddings=True)",
        "similarity_metric": "cosine = inner product on unit vectors",
        "index_type": "faiss.IndexFlatIP (exact search)",
        "input_tokens": {"median": int(np.median(lengths)), "max": int(lengths.max()), "over_limit": over},
        "encode_seconds": round(secs, 1),
        "device": encoder.device,
        "chunking": cfg["chunking"],
        "passages_file_sha256": sha256_file(PASSAGES_PATH),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "faiss": faiss.__version__,
                     "sentence_transformers": sentence_transformers.__version__, "numpy": np.__version__},
    }
    saved = save_index(index, emb, passages, config, directory)
    if probes:
        write_json(directory / "build_probe_results.json", {"top_k": 10, "results": probe_out})
    return saved


def main() -> None:
    cfg = load_config()
    passages = read_jsonl(PASSAGES_PATH)
    if not passages:
        raise SystemExit("data/processed/passages.jsonl is empty: run scripts/build_corpus.py first")
    build(primary_encoder(cfg), passages, cfg, INDEXES, probes=True)


if __name__ == "__main__":
    main()
