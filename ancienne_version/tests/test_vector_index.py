import numpy as np
import pytest

from src.vector_index import build_faiss_index, load_index, numpy_search, save_index


def _random_unit(n, d, seed=0):
    x = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _passages(n):
    return [{"passage_id": f"p{i}", "document_id": f"d{i % 3}", "text": f"text {i}"} for i in range(n)]


def test_faiss_flat_ip_equals_numpy_cosine():
    emb, q = _random_unit(500, 32), _random_unit(7, 32, seed=1)
    index = build_faiss_index(emb)
    fs, fi = index.search(q, 5)
    ns, ni = numpy_search(q, emb, 5)
    assert np.allclose(fs, ns, atol=1e-5) and (fi == ni).all()


def test_cosine_equals_inner_product_for_unit_vectors():
    a, b = _random_unit(1, 16)[0], _random_unit(1, 16, seed=3)[0]
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    assert np.isclose(cos, a @ b)


def test_non_normalised_embeddings_rejected():
    with pytest.raises(ValueError):
        build_faiss_index(np.ones((3, 4), dtype=np.float32))


def test_save_load_roundtrip_and_tamper_detection(tmp_path):
    emb = _random_unit(50, 16)
    index = build_faiss_index(emb)
    save_index(index, emb, _passages(50), {"embedding_model": "toy"}, tmp_path)
    loaded = load_index(tmp_path)
    q = _random_unit(2, 16, seed=5)
    before = index.search(q, 3)
    after = loaded.index.search(q, 3)
    assert (before[1] == after[1]).all() and np.allclose(before[0], after[0])
    hits = loaded.search(q, 3)[0]
    assert hits[0]["passage_id"] == f"p{hits[0]['vector_id']}"          # position <-> passage mapping
    # tampering with the mapping must be detected
    (tmp_path / "passage_mapping.jsonl").write_text("{}\n")
    with pytest.raises(ValueError):
        load_index(tmp_path)


def test_missing_artifact_and_size_mismatch(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_index(tmp_path / "does_not_exist")
    emb = _random_unit(5, 8)
    with pytest.raises(ValueError):
        save_index(build_faiss_index(emb), emb, _passages(4), {}, tmp_path)


def test_dense_retriever_rejects_empty_query_and_bad_k():
    from src.retrieval import DenseRetriever
    r = DenseRetriever.__new__(DenseRetriever)       # no model needed: validation happens before encoding
    for bad in ("", "   ", None):
        with pytest.raises(ValueError):
            r.search(bad)
    with pytest.raises(ValueError):
        r.search("vitiligo", k=0)
