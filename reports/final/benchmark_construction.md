# Construction du benchmark étendu

**Projet RAG Dermato, semaine 4, personne 2.** Notebook : `notebooks/22_extended_benchmark.ipynb`.

## Résultat

Le benchmark contient **500 questions** en anglais, construites à partir du corpus V4 (15 530 passages, 327 documents) et différentes des questions déjà utilisées dans le projet.

| Catégorie | Candidats générés | Questions finales |
|---|---:|---:|
| Factuelles | 545 | 300 |
| Multi-hop | 576 | 150 |
| Sans réponse | 115 | 50 |
| **Total** | **1236** | **500** |

Devenir des 1236 candidats :

| Étape | Questions |
|---|---:|
| Rejetées par les contrôles automatiques | 331 |
| Écartées lors de la revue assistée par IA | 347 |
| Doublons supprimés (0 exacts, 40 sémantiques) | 40 |
| Valides mais au-delà du quota | 18 |
| **Retenues** | **500** |

Les preuves viennent de 201 documents :

| Source | Passages de preuve |
|---|---:|
| IntechOpen | 490 |
| European Dermatology Forum | 99 |
| British Association of Dermatologists | 11 |

## Méthode

1. **Échantillonnage** : tirage aléatoire (seed 42) équilibré par source, document, maladie et aspect. Le Knowledge Graph n'est pas utilisé, pour ne pas avantager une architecture.
2. **Génération** : `qwen2.5:3b` en local avec Ollama.
   - Factuelles : un passage, une question.
   - Multi-hop : deux passages de deux documents différents, une question en deux volets (71 comparaisons, 79 combinaisons).
   - Sans réponse : 45 avec absence vérifiée en plein texte, 5 avec absence seulement présumée.
3. **Contrôles automatiques** : question autonome, maladie nommée, réponse ancrée dans le passage. Pour une multi-hop, chaque moitié de la réponse doit être dans son passage et absente de l'autre.
4. **Déduplication** : texte normalisé, puis similarité BGE (seuil 0.85), avec les anciennes questions et entre les nouvelles.
5. **Revue assistée par IA (Claude)** : décisions et motifs dans `ai_review.csv`.

## Fichiers (`data/evaluation_extended/`)

| Fichier | Contenu |
|---|---|
| `questions.jsonl` | `question_id, question, category, split, answerable, answerability_status` |
| `expected_answers.jsonl` | `question_id, expected_answer, relevant_passage_ids, validation_status` |
| `statistics.json` | paramètres, effectifs, rejets, répartition |
| `ai_review.csv` | décisions de la revue |

Aucun passage du corpus n'est copié dans ces fichiers.

## Limites

- **Aucune validation humaine ou clinique.** Les réponses sont générées automatiquement, puis relues par une IA.
- **`relevant_passage_ids` n'est pas un jeu de Qrels.** Il contient les passages sources ; d'autres passages peuvent aussi répondre.
- Les multi-hop demandent deux informations, mais rarement un raisonnement en chaîne. La nécessité des deux passages est vérifiée entre eux, pas dans tout le corpus.
- Certaines questions sont générales et peuvent avoir plusieurs réponses correctes.
- Une absence présumée n'est pas prouvée.
- Le psoriasis et les maladies fréquentes dominent les multi-hop ; le manuel BAD est peu représenté.

## Pour la personne 3

- Joindre les deux fichiers JSONL avec `question_id`.
- Construire les Qrels en réunissant les premiers résultats des quatre architectures, puis en les jugeant ; ne pas se limiter à `relevant_passage_ids`.
- Analyser les questions sans réponse séparément (abstention), et distinguer les deux statuts.

**Relancer le notebook** : environnement `ri-tp2`, Ollama avec `qwen2.5:3b`, corpus V4 local. Les générations sont conservées dans `.cache/extended_benchmark/`, non versionné. Sans ce cache, il faut plusieurs heures et les textes peuvent différer : les décisions de la revue ne s'appliqueraient plus à toutes les questions. **Les fichiers exportés sont donc la référence.**

L'empreinte SHA-256 du corpus correspond au snapshot après conversion des fins de ligne en CRLF : le contenu est identique.
