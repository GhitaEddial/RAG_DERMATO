"""Les cinq questions de test : recherche dans l'index sauvegardé, top-3 avec sources.

Lancement (depuis la racine du projet) :
    python scripts/run_retrieval_tests.py

Entrée  : data/evaluation/week1_test_queries.jsonl (questions, information et passages attendus, observations)
Sorties : reports/week1/retrieval_tests.csv, retrieval_tests.md (tableau des 5 tests), retrieval_results.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401
import pandas as pd  # noqa: E402

from src.retrieval import DenseRetriever  # noqa: E402
from src.utils import EVALUATION, REPORTS, read_jsonl, write_json  # noqa: E402

K = 3


def short(text: str, n: int = 160) -> str:
    t = " ".join(text.split())
    return t if len(t) <= n else t[:n] + "…"


def main() -> None:
    queries = read_jsonl(EVALUATION / "week1_test_queries.jsonl")
    retriever = DenseRetriever.from_disk()  # recharge l'index, pas de recalcul des embeddings

    results, rows = [], []
    for q in queries:
        hits = retriever.search(q["question"], k=K)
        top = [{"rank": h["rank"], "score": round(h["score"], 4), "passage_id": h["passage_id"],
                "title": h["title"], "source": h["source"], "source_url": h["source_url"],
                "location": h["location"], "text": h["text"],
                "attendu": h["passage_id"] in q["expected_passage_ids"]} for h in hits]
        results.append({**q, "top3": top})
        rows.append({
            "Test ID": q["test_id"],
            "Question": q["question"],
            "Passages attendus": "; ".join(q["expected_passage_ids"]) + " — " + q["expected_information"],
            "Top-3 retrouvés": " || ".join(f"#{t['rank']} [{t['score']:.3f}] {t['passage_id']}: {short(t['text'])}"
                                           for t in top),
            "Sources": " || ".join(f"#{t['rank']} {t['title']} ({t['source']}; {t['location']}; {t['source_url']})"
                                   for t in top),
            "Observations": q.get("observations", ""),
        })

    write_json(REPORTS / "retrieval_results.json", {"k": K, "model": retriever.loaded.config["embedding_model"],
                                                    "queries": results})
    pd.DataFrame(rows).to_csv(REPORTS / "retrieval_tests.csv", index=False)

    md = ["# Tableau des cinq tests\n",
          f"Modèle `{retriever.loaded.config['embedding_model']}`, index FAISS `IndexFlatIP` "
          f"({retriever.loaded.config['passage_count']} passages), similarité cosinus, top-3.\n",
          "| Test ID | Question | Passages attendus | Top-3 retrouvés (score) | Sources | Observations |",
          "|---|---|---|---|---|---|"]
    for e in results:
        expected = "<br>".join(f"`{p}`" for p in e["expected_passage_ids"]) + "<br>" + e["expected_information"]
        retrieved = "<br>".join(f"#{t['rank']} `{t['passage_id']}` ({t['score']:.3f})" for t in e["top3"])
        sources = "<br>".join(f"#{t['rank']} {t['title']} — {t['source']}, {t['location'].replace(' | ', ' · ')}"
                              for t in e["top3"])
        md.append(f"| {e['test_id']} | {e['question']} | {expected} | {retrieved} | {sources} | {e.get('observations', '')} |")
    md.append("\n## Texte des passages retrouvés\n")
    for e in results:
        md.append(f"### {e['test_id']} — {e['question']}\n")
        for t in e["top3"]:
            md.append(f"**#{t['rank']} — score {t['score']:.4f}** — `{t['passage_id']}` — *{t['title']}* "
                      f"({t['source']})  \nLocalisation : {t['location']}  \nURL : {t['source_url']}\n")
            md.append("> " + short(t["text"], 700) + "\n")
    (REPORTS / "retrieval_tests.md").write_text("\n".join(md), encoding="utf-8")
    print(pd.DataFrame(rows)[["Test ID", "Question"]].to_string(index=False))
    print("-> reports/week1/retrieval_tests.md")


if __name__ == "__main__":
    main()
