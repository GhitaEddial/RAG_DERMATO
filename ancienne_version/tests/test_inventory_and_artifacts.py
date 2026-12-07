"""Metadata validation + integration checks on the generated artifacts.

Integration tests are skipped if the pipeline has not been run yet.
"""
import json

import pytest

from src.inventory import validate_metadata
from src.utils import DOCUMENTS_PATH, GLOBAL_METADATA, INDEXES, PASSAGES_PATH, ROOT, load_config, read_jsonl

GOOD = {"document_id": "bad_dermatology_handbook_2020", "title": "t", "source": "s", "source_url": "u",
        "file_format": "pdf", "local_path": "data/raw/bad/dermatology_handbook_2020.pdf",
        "document_type": "medical_textbook", "license_status": "x", "publication_date": "2020"}


def test_validate_metadata_rejects_duplicates_missing_fields_and_paths():
    validate_metadata([GOOD])
    with pytest.raises(ValueError):
        validate_metadata([GOOD, dict(GOOD)])
    with pytest.raises(ValueError):
        validate_metadata([{**GOOD, "title": None}])
    with pytest.raises(FileNotFoundError):
        validate_metadata([{**GOOD, "local_path": "data/raw/nope.pdf"}])


needs_build = pytest.mark.skipif(not PASSAGES_PATH.exists(), reason="run scripts/build_corpus.py first")
needs_index = pytest.mark.skipif(not (INDEXES / "faiss.index").exists(), reason="run scripts/build_index.py first")


@needs_build
def test_global_metadata_consistent():
    meta = read_jsonl(GLOBAL_METADATA)
    ids = [m["document_id"] for m in meta]
    assert len(ids) == len(set(ids))
    assert all((ROOT / m["local_path"]).is_file() for m in meta)


@needs_build
def test_passages_unique_linked_and_within_limits():
    cfg = load_config()["chunking"]
    meta_ids = {m["document_id"] for m in read_jsonl(GLOBAL_METADATA)}
    doc_ids = {d["document_id"] for d in read_jsonl(DOCUMENTS_PATH)}
    passages = read_jsonl(PASSAGES_PATH)
    ids = [p["passage_id"] for p in passages]
    assert len(ids) == len(set(ids))
    for p in passages:
        assert p["text"].strip()
        assert p["document_id"] in doc_ids and p["document_id"] in meta_ids
        assert p["location"]
        assert p["token_count"] <= cfg["max_tokens"]
    assert not any("image" in k for p in passages[:50] for k in p)       # no image component


@needs_index
def test_index_matches_passages():
    conf = json.loads((INDEXES / "index_config.json").read_text())
    mapping = read_jsonl(INDEXES / "passage_mapping.jsonl")
    passages = read_jsonl(PASSAGES_PATH)
    assert conf["passage_count"] == len(mapping) == len(passages)
    assert [m["passage_id"] for m in mapping] == [p["passage_id"] for p in passages]
    assert conf["input_tokens"]["over_limit"] == 0
