import pytest

from src.chunking import (TokenCounter, chunk_document, deduplicate_passages, section_aware_chunks,
                          sliding_window_chunks, split_sentences)
from src.utils import load_config


@pytest.fixture(scope="module")
def counter():
    return TokenCounter(load_config()["chunking"]["tokenizer"])


def test_sentence_split_protects_abbreviations_and_decimals():
    s = split_sentences("Use e.g. tacrolimus 0.1% twice daily. Smith et al. reported 2.5 mg doses. Fig. 2 shows it.")
    assert s == ["Use e.g. tacrolimus 0.1% twice daily.", "Smith et al. reported 2.5 mg doses.", "Fig. 2 shows it."]


def test_sliding_window_overlap(counter):
    text = " ".join(f"word{i}" for i in range(300))
    chunks = sliding_window_chunks(text, counter, size=100, overlap=20)
    assert all(counter.count(c) <= 100 for c in chunks)
    assert len(chunks) >= 3
    tail = chunks[0].split()[-3:]
    assert all(w in chunks[1] for w in tail)          # overlap region is repeated
    with pytest.raises(ValueError):
        sliding_window_chunks(text, counter, size=10, overlap=10)


def _blocks():
    long_par = " ".join(["Psoriasis is a chronic immune-mediated disease of the skin."] * 60)
    return [
        {"kind": "heading", "text": "1. Intro", "section_path": ["1. Intro"], "page": 1, "level": 1},
        {"kind": "paragraph", "text": "Short intro sentence about eczema.", "section_path": ["1. Intro"], "page": 1},
        {"kind": "paragraph", "text": long_par, "section_path": ["1. Intro"], "page": 1},
        {"kind": "heading", "text": "2. Treatment", "section_path": ["2. Treatment"], "page": 2, "level": 1},
        {"kind": "paragraph", "text": "Topical corticosteroids are first line.", "section_path": ["2. Treatment"], "page": 2},
        {"kind": "paragraph", "text": "Emollients are used daily.", "section_path": ["2. Treatment"], "page": 3},
    ]


def test_section_aware_respects_limits_and_sections(counter):
    chunks = section_aware_chunks(_blocks(), counter, target_tokens=120, max_tokens=150, min_tokens=20)
    assert all(c.tokens <= 150 for c in chunks)
    assert all(abs(c.tokens - counter.count(c.text)) <= len(c.text.split("\n")) + 1 for c in chunks)
    treat = [c for c in chunks if c.section_path == ["2. Treatment"]]
    assert len(treat) == 1 and "Emollients" in treat[0].text and sorted(set(treat[0].pages)) == [2, 3]
    assert not any("Emollients" in c.text and "Psoriasis" in c.text for c in chunks)   # no cross-section chunk


def test_chunk_document_ids_and_required_fields(counter):
    doc = {"document_id": "doc1", "title": "T", "source": "S", "source_url": "u", "blocks": _blocks()}
    cfg = load_config()
    for strategy in ("section_aware", "paragraph", "fixed", "sliding"):
        ps = chunk_document(doc, counter, cfg, strategy)
        assert ps and len({p["passage_id"] for p in ps}) == len(ps)
        for p in ps:
            for field in ("passage_id", "text", "document_id", "location"):
                assert field in p
            assert p["token_count"] <= cfg["chunking"]["max_tokens"] or strategy in ("fixed", "sliding")


def test_empty_document_gives_no_passages(counter):
    doc = {"document_id": "empty", "blocks": []}
    assert chunk_document(doc, counter, load_config(), "section_aware") == []


def test_deduplicate_passages():
    ps = [{"passage_id": "a", "text": "Same text."}, {"passage_id": "b", "text": "same   TEXT"},
          {"passage_id": "c", "text": "Other"}]
    kept, dups = deduplicate_passages(ps)
    assert [p["passage_id"] for p in kept] == ["a", "c"] and dups[0]["duplicate_of"] == "a"
