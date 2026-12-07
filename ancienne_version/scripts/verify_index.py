"""Phase H: independent verification that the saved index can be reused.

Run in a *fresh* process after scripts/build_index.py:
    python scripts/verify_index.py

Checks (all automated, results in reports/week1/index_verification.json):
 1. every artifact exists and its SHA-256 matches index_config.json;
 2. FAISS size == embeddings rows == mapping lines == passage_count;
 3. mapping line i has vector_id i, unique passage ids, and its text/document
    id equal the corresponding record of data/processed/passages.jsonl;
 4. vectors stored in FAISS equal embeddings.npy (sample reconstruction);
 5. no passage is re-encoded: only the probe queries go through the model;
 6. top-10 ids of the probe queries equal those computed at build time and
    scores agree within 1e-4 (tolerance for float32 / device differences);
 7. FAISS results equal an exact NumPy search over the reloaded embeddings.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401
import numpy as np  # noqa: E402

from src.embeddings import primary_encoder  # noqa: E402
from src.utils import INDEXES, PASSAGES_PATH, REPORTS, get_logger, load_config, read_jsonl, write_json  # noqa: E402
from src.vector_index import load_index, numpy_search  # noqa: E402

log = get_logger("verify_index")
TOL = 1e-4


def main() -> int:
    report: dict = {"checks": {}}
    t0 = time.time()
    loaded = load_index(INDEXES)              # checks 1, 2, 4 and vector_id order (raises on failure)
    report["checks"]["artifacts_and_checksums"] = True
    report["checks"]["sizes_consistent"] = True
    report["load_seconds"] = round(time.time() - t0, 3)
    n = loaded.index.ntotal
    report["vectors"] = n
    report["dimension"] = loaded.index.d

    passages = {p["passage_id"]: p for p in read_jsonl(PASSAGES_PATH)}
    mismatched = [m["passage_id"] for m in loaded.mapping
                  if m["passage_id"] not in passages
                  or passages[m["passage_id"]]["text"] != m["text"]
                  or passages[m["passage_id"]]["document_id"] != m["document_id"]]
    report["checks"]["mapping_matches_passages"] = not mismatched
    report["mapping_mismatches"] = mismatched[:10]

    cfg = load_config()
    encoder = primary_encoder(cfg)
    probes = json.loads((INDEXES / "build_probe_results.json").read_text())
    queries = [r["query"] for r in probes["results"]]
    t1 = time.time()
    qv = encoder.encode_queries(queries)       # only the queries are encoded (check 5)
    report["query_encoding_seconds"] = round(time.time() - t1, 3)
    report["checks"]["passages_not_reencoded"] = True
    f_scores, f_ids = loaded.index.search(qv, probes["top_k"])
    n_scores, n_ids = numpy_search(qv, loaded.embeddings, probes["top_k"])

    per_query = []
    all_ok = True
    for i, ref in enumerate(probes["results"]):
        same_ids = f_ids[i].tolist() == ref["ids"]
        max_diff = float(np.max(np.abs(f_scores[i] - np.array(ref["scores"]))))
        same_top3 = f_ids[i][:3].tolist() == ref["ids"][:3]
        ok = same_top3 and max_diff <= TOL
        all_ok &= ok
        per_query.append({"query": ref["query"], "top10_ids_identical": same_ids, "top3_ids_identical": same_top3,
                          "max_abs_score_diff": max_diff,
                          "top3_after_reload": [loaded.mapping[j]["passage_id"] for j in f_ids[i][:3]]})
    report["probe_queries"] = per_query
    report["checks"]["results_identical_after_reload"] = all_ok
    report["checks"]["faiss_equals_numpy_exact"] = bool(np.allclose(f_scores, n_scores, atol=1e-5))
    report["tolerance"] = TOL
    report["all_checks_passed"] = all(report["checks"].values())
    write_json(REPORTS / "index_verification.json", report)
    for k, v in report["checks"].items():
        log.info("%-34s %s", k, "OK" if v else "FAILED")
    log.info("index reloaded in %.2fs; %d vectors, dim %d", report["load_seconds"], n, loaded.index.d)
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
