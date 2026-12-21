"""Reconstruction des artefacts finaux de la semaine 2 (une seule fois).

Les fichiers .cache/chunking_v4/sentence_complete_passages.jsonl et
.cache/chunking_v4/sentence.index ne sont pas versionnés (dossier .cache).
Ce script réexécute le code EXACT des notebooks 09 (nettoyage V3) et 10
(nettoyage V4 + sentence-based chunking) puis encode les passages avec
BGE-small-en-v1.5 original (aucun fine-tuning) dans un index FAISS exact.

Usage : python rebuild_week2_index.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # évite le conflit OpenMP faiss/torch sous macOS
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / ".cache" / "chunking_v4"
if (OUT / "sentence.index").exists():
    print("Artefacts déjà présents :", OUT); sys.exit(0)

os.chdir(ROOT)
ns = {"display": print, "__name__": "__rebuild__"}

def run_cells(nb, idx):
    cells = json.load(open(ROOT / "notebooks" / nb, encoding="utf-8"))["cells"]
    for i in idx:
        src = "".join(cells[i]["source"])
        print(f"[{nb} cell {i}]", flush=True)
        exec(compile(src, f"{nb}:{i}", "exec"), ns)

# Notebook 09 : corpus nettoyé V3 (toutes les cellules sauf les tests de retrieval)
run_cells("09_corpus_cleaning.ipynb", [i for i in range(1, 41)
          if i not in (2, 5, 7, 9, 11, 15, 19, 24, 26, 29, 31, 33, 35, 37)])
# Notebook 10 : corpus V4 + passages sentence complets adaptés à 512 tokens
run_cells("10_chunking_comparison.ipynb",
          [1, 3, 6, 8, 10, 12, 14, 18, 21, 22, 24, 27, 28, 30, 34, 35])
sent = ns["sentence_complete_final"]
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "sentence_complete_passages.jsonl", "w", encoding="utf-8") as f:
    for p in sent:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
print("Sentence passages:", len(sent))

import numpy as np, faiss, torch
from sentence_transformers import SentenceTransformer
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=dev)
t0 = time.time()
vecs = model.encode([ns["embedding_text"](p) for p in sent], batch_size=32,
                    normalize_embeddings=True, show_progress_bar=True).astype("float32")
index = faiss.IndexFlatIP(384); index.add(vecs)
faiss.write_index(index, str(OUT / "sentence.index"))
print("Index:", index.ntotal, "vectors | minutes:", round((time.time()-t0)/60, 2), "| device:", dev)
