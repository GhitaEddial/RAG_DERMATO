"""RAG_DERMATO — Week 1 Information Retrieval pipeline for dermatological knowledge.

macOS/conda note: torch, faiss, scikit-learn and MKL each ship their own OpenMP
runtime (libomp / libiomp5). Loading two of them aborts the interpreter with
"OMP: Error #15". ``KMP_DUPLICATE_LIB_OK`` is the documented workaround; its
risk (silently wrong numerics) is controlled in this project by an automated
check that FAISS results equal an exact NumPy search (scripts/verify_index.py,
tests/test_vector_index.py).
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
