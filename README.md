# Dermatology RAG Assistant

Prototype académique d’assistance documentaire en dermatologie, développé en Python sans framework d’orchestration RAG. Il compare trois configurations : Vector RAG, Hybrid RAG (vecteur + graphe) et Hybrid Corrective RAG. Les réponses sont accompagnées de sources consultables ; le système peut s’abstenir lorsque le contexte est insuffisant.

**Version finale du projet : semaine 4 — évaluation comparative.**

- [Semaine 1 : constitution du corpus](#semaine-1---recherche-de-passages-en-dermatologie)
- [Semaine 2 : optimisation du retrieval et RAG](#semaine-2---optimisation-et-construction-du-rag)
- [Semaine 3 : graphe de connaissances et architectures hybrides](#semaine-3--knowledge-graph-hybrid-rag-et-corrective-rag)
- [Semaine 4 : benchmark et évaluation](#semaine-4--benchmark-et-évaluation-comparative)

Les sections hebdomadaires décrivent les étapes historiques du projet. La configuration V4 et les résultats de la semaine 4 constituent le référentiel final.

## Semaine 1 - Recherche de passages en dermatologie

Objectif : définir le cas d'usage, constituer un corpus, préparer les passages, construire un index vectoriel et tester les premières recherches.

## Organisation

```text
RAG_DERMATO/
├── notebooks/
│   ├── 01_scrape_intechopen.ipynb        collecte des chapitres IntechOpen
│   ├── 02_download_bad_handbook.ipynb    téléchargement du manuel BAD
│   ├── 03_collect_edf_guidelines.ipynb   collecte des guidelines EDF
│   ├── 04_preparation_corpus.ipynb       inventaire + extraction + nettoyage + contrôle qualité
│   ├── 05_passages.ipynb                 découpage en passages
│   ├── 06_index.ipynb                    embeddings + index FAISS + sauvegarde + rechargement
│   └── 07_recherches.ipynb               les 5 questions de test
├── data/raw/          documents originaux (HTML, PDF) + metadata.jsonl
├── data/processed/    inventaire_corpus.csv, documents.jsonl, passages.jsonl
├── data/index/        faiss.index, index_config.json
├── reports/           état d'avancement + tableau des 5 tests
└── ancienne_version/  première version plus compliquée (pas utilisée)
```

## Livrables

| Livrable | Fichier |
|---|---|
| État d'avancement (2 pages) | `reports/etat_avancement.md` / `.pdf` |
| Inventaire du corpus | `data/processed/inventaire_corpus.csv` |
| Passages préparés | `data/processed/passages.jsonl` |
| Notebooks exécutables | `notebooks/04` à `07` |
| Tableau des 5 tests | `reports/tableau_5_tests.md` / `.csv` |

## 1. Cas d'usage

- **Besoin** : retrouver des passages fiables qui répondent à une question de dermatologie, avec leur source.
- **Utilisateurs** : étudiants en médecine et en dermatologie, professionnels de santé.
- **Domaine** : dermatologie clinique (maladies, causes, signes, traitements, recommandations), en anglais.
- **Limites** : outil éducatif, pas de diagnostic, pas de génération de réponse cette semaine.
- **5 questions** : voir le tableau du §5.

## 2. Corpus (notebooks 01 à 04)

| Source | Documents | Format |
|---|---|---|
| IntechOpen (rubrique Dermatologie, licence CC BY) | 292 chapitres | 211 HTML + 81 PDF |
| European Dermatology Forum (guidelines) | 34 | PDF |
| British Association of Dermatologists (manuel 2020) | 1 | PDF |

- **Total** : 330 documents collectés, **327 gardés** (environ 2 millions de mots).
- **Exclus** : 2 chapitres presque vides (40 mots), 1 guideline en double, et le livre *100 Cases in Dermatology*, faute d'autorisation de réutilisation.
- **Taille** : ça couvre les grandes maladies de peau et les recommandations européennes, et ça reste assez petit pour tourner sur un portable (index calculé en 5 min).

**Extraction et nettoyage** :
- HTML : BeautifulSoup, texte des sections sans les références.
- PDF : PyMuPDF, page par page ; on s'arrête à « References ».
- Les lignes qui reviennent sur plus de 30 % des pages (en-têtes, pieds de page) sont retirées.
- Les mots coupés sont recollés et les espaces normalisés.

**Contrôle qualité** : sur 7 documents (2 par source et par format), on a vérifié :
- l'ordre du texte ;
- les caractères bizarres (aucun) ;
- les blocs répétés ;
- les sections et les pages.

Ce qui reste : les pages de titre et d'auteurs des PDF ne sont pas retirées (on le voit au test T4), et le sommaire du manuel BAD reste dans le texte.

## 3. Passages (notebook 05)

- **Découpage** : morceaux de **200 mots** avec **40 mots de chevauchement**, page par page pour les PDF et section par section pour le HTML. C'est simple, chaque passage garde sa page ou sa section, et 200 mots tiennent dans la limite du modèle (512 tokens).
- **14 658 passages**. Chacun contient : `passage_id`, `text`, `document_id`, `page` ou `section`, `title`, `source`, `source_url`.

## 4. Index (notebook 06)

- **Modèle** : `BAAI/bge-small-en-v1.5`, qui est en anglais comme le corpus, gratuit, léger (384 dimensions) et fait pour la recherche.
- **Index** : FAISS `IndexFlatIP` sur des vecteurs normalisés, ce qui revient à une similarité cosinus et une recherche exacte.
- **Lien vecteur ↔ passage** : le vecteur *i* correspond à la ligne *i* de `passages.jsonl`.
- **Sauvegarde** : `data/index/`. Le rechargement a été vérifié : mêmes résultats avant et après, sans recalculer les embeddings.

## 5. Premières recherches (notebook 07)

Le tableau complet (passages, scores, sources) est dans `reports/tableau_5_tests.md`.

| Test | Question | Résultat |
|---|---|---|
| T1 | What is vitiligo? | Réussi : 3/3 sur le vitiligo, dont la définition de la guideline EDF |
| T2 | What are the clinical features of bullous pemphigoid? | Réussi : 3/3 pertinents (sujet âgé, prurit, bulles) |
| T3 | What is the role of the IL-23/Th17 axis in the pathogenesis of psoriasis? | Réussi : 3/3 pertinents, mais 2 viennent du même chapitre |
| T4 | Recommended treatments for scabies according to European guidelines? | Échec partiel : bon document, mais les passages sont la page de titre et la liste des auteurs |
| T5 | Creams or gels for a teenager with blackheads and red spots? | Faible : 1/3 (gel contre l'acné), les 2 autres sont hors sujet |

**À améliorer** :
- retirer les pages de titre et d'auteurs des PDF ;
- éviter plusieurs résultats du même chapitre ;
- tester plus de questions.

## Lancement

```bash
pip install -r requirements.txt
```

Ouvrir les notebooks **04 → 05 → 06 → 07** dans l'ordre (environ 6 min au total, dont 5 min pour les embeddings). La collecte (01 à 03) est déjà faite et n'est pas à relancer : les notebooks 02 et 03 utilisent du code qui est maintenant dans `ancienne_version/src`.

---

## Semaine 2 - Optimisation et construction du RAG

### Objectifs

- Ameliorer la qualite du corpus documentaire.
- Comparer les strategies de chunking.
- Comparer les modeles d'embedding.
- Experimenter le fine-tuning du modele BGE.
- Selectionner la configuration finale du Retrieval.
- Construire un pipeline RAG avec citations et sources.
- Evaluer les reponses et le mecanisme d'abstention.

### Organisation des notebooks

| Notebook | Description |
|---|---|
| 08_baseline_validation.ipynb | Reproduction des resultats de reference |
| 09_corpus_cleaning.ipynb | Amelioration du nettoyage documentaire |
| 10_chunking_comparison.ipynb | Comparaison des strategies de chunking |
| 11_medical_embeddings.ipynb | Comparaison de BGE et MedEmbed |
| 12_dermatology_finetuning.ipynb | Fine-tuning et selection du Top-K |
| 13_rag_pipeline.ipynb | Construction et evaluation du RAG |

### Configuration finale

| Composant | Configuration retenue |
|---|---|
| Corpus | V4 - 327 documents |
| Chunking | Sentence-based |
| Nombre de passages | 15 530 |
| Embedding | BAAI/bge-small-en-v1.5 |
| Dimension | 384 |
| Index vectoriel | FAISS |
| Top-K | 5 |
| Fine-tuning | Experimente, mais non retenu |
| LLM | Qwen2.5-3B |
| Execution | Ollama, CPU local |
| Seuil de similarite | 0.62 |
| Generation | JSON structure |
| Citations | Validation et normalisation |
| Abstention | Activee |

### Principaux resultats

Le chunking sentence-based a ete retenu apres comparaison
avec le chunking a taille fixe.

Le modele BGE original a presente de meilleures performances
que MedEmbed sur les questions de reference.

Le fine-tuning a ete realise sur un dataset de 235 questions
generees avec assistance IA, mais n'a pas apporte de gain
sur les metriques du test realise.

Le modele BGE original a donc ete conserve.

### Evaluation du pipeline RAG

| Indicateur | V1 | V2 | V3 |
|---|---:|---:|---:|
| Questions dermatologiques traitees | 5/5 | 0/5 | 5/5 |
| Reponses avec references existantes | 5/5 | 0/5 | 5/5 |
| Abstentions correctes | 0/2 | 2/2 | 2/2 |
| Temps moyen global (s) | 65.16 | 38.36 | 52.89 |

La version V3, associant generation structuree,
normalisation des citations et abstention,
est retenue comme version finale du prototype.

### Fichiers de reference

- `reports/final_retrieval_config.json`
- `reports/final_rag_config.json`
- `reports/rag_versions_comparison.csv`
- `data/finetuning/train_questions.jsonl`
- `data/finetuning/validation_questions.jsonl`
- `data/finetuning/test_questions.jsonl`
- `data/finetuning/document_attribution.csv`

### Installation du LLM

Installer Ollama depuis https://ollama.com/download.

Telecharger le modele avec la commande :

    ollama pull qwen2.5:3b

Le modele est utilise localement, sans cle API.

### Reproductibilite

Les notebooks 08 a 13 documentent les experimentations
dans leur ordre de realisation.

Les caches, les modeles entraines, les nouveaux corpus
intermediaires et les resultats RAG detailles sont
conserves localement.

Une execution depuis un nouveau clone necessite la
reconstruction des ressources locales manquantes,
l'adaptation des chemins et la remise en place des
questions generees dans les emplacements attendus.

### Licences et attribution

Les 44 documents effectivement utilises pour la generation
des questions de fine-tuning disposent de licences CC BY
confirmees dans les rapports de verification.

Les informations d'attribution sont disponibles dans
`data/finetuning/document_attribution.csv`.

Les droits de redistribution du corpus complet doivent
etre verifies separement.

### Limites

- Evaluation exploratoire sur un nombre limite de questions.
- Seuil de similarite empirique.
- Absence de validation semantique automatique des citations.
- Possibilite d'erreurs ou d'extrapolations du LLM.
- Anciennete potentielle de certaines sources medicales.
- Temps de generation relativement eleve sur CPU.
- Absence de validation clinique.

Ce projet constitue un prototype academique d'assistance
documentaire en dermatologie, et non un outil de diagnostic
ou de prescription medicale.

---

## Semaine 3 — Knowledge Graph, Hybrid RAG et Corrective RAG

### Architecture

```text
Question ──► BGE-small + FAISS (top-20) ──┐
        │                                  ├─► RRF (k=60) ─► top-5 ─► [Corrective : évaluation
        └─► entités ─► Knowledge Graph ────┘                         cosinus + couverture d'entités
             (lexique)  BFS 1-2 niveaux                              → 1 reformulation max → abstention]
                        (top-20 passages justificatifs)                       │
                                                                             ▼
                                         Qwen2.5-3B (Ollama, JSON, T=0, 4096 ctx) ─► réponse + citations [S1..S5]
```

Trois configurations partagent le même code (`rag_core.py`) :

| Configuration | Description |
|---|---|
| Vector RAG — baseline Week 2 | identique au `rag_final` du notebook 13 (top-5, seuil cosinus 0,62) |
| Hybrid RAG — Vector + Graph | fusion RRF des listes vectorielle et graphe, même budget top-5 |
| Hybrid Corrective RAG | variante corrective inspirée de CRAG : évaluation à règles, 1 correction max, abstention |

### Nouveaux notebooks

| Notebook | Rôle |
|---|---|
| `14_knowledge_graph.ipynb` | schéma, extraction par règles (négation / incertitude), normalisation, graphe NetworkX, PyVis, inspection d'un échantillon |
| `15_graph_retrieval.ipynb` | détection d'entités, BFS limité à 1–2 niveaux, classement des passages justificatifs |
| `16_hybrid_retrieval.ipynb` | Reciprocal Rank Fusion, origine des passages, contrôle du budget de 4 096 tokens |
| `17_corrective_rag.ipynb` | critères de décision, correction, abstention, traces, différences avec CRAG |
| `18_week3_tests.ipynb` | 8 questions × 3 configurations (24 exécutions), tableau comparatif, traces |

### Choix technologiques

- **NetworkX `MultiDiGraph`** + GraphML : suffisant pour ~100 entités, aucun serveur (pas de Neo4j / GraphRAG).
- **Extraction à règles** (lexique de synonymes + déclencheurs entre deux entités d'une même phrase) plutôt que
  Qwen : instantanée, déterministe, chaque triplet est vérifiable dans sa phrase source.
- **RRF** : combine des rangs, donc pas besoin de comparer un cosinus et un score de graphe.
- **Évaluateur à règles** : pas d'appel LLM supplémentaire ; le seuil 0,62 est appliqué au cosinus, jamais au score RRF.

### Installation et lancement

```bash
conda activate ri-tp2
pip install -r requirements.txt

# 1. Artefacts finaux de la semaine 2 (dossier .cache non versionné) — une seule fois, ~10 min
python rebuild_week2_index.py

# 2. LLM local
ollama serve              # dans un terminal séparé, si Ollama n'est pas déjà lancé
ollama pull qwen2.5:3b

# 3. Notebooks de la semaine 3 (dans l'ordre)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ri-tp2 \
  notebooks/14_knowledge_graph.ipynb notebooks/15_graph_retrieval.ipynb \
  notebooks/16_hybrid_retrieval.ipynb notebooks/17_corrective_rag.ipynb notebooks/18_week3_tests.ipynb

# 4. Interface
streamlit run app.py
```

Sous macOS, `rag_core.py` fixe `OMP_NUM_THREADS=1` et `KMP_DUPLICATE_LIB_OK=TRUE` pour éviter
un crash silencieux dû au conflit OpenMP entre faiss et torch.

### Fichiers générés

| Fichier | Contenu |
|---|---|
| `rag_core.py` | code commun (retrieval vectoriel, graphe, RRF, corrective, génération) |
| `app.py` | interface Streamlit |
| `rebuild_week2_index.py` | reconstruction des passages sentence V4 et de l'index FAISS (code des notebooks 09–10) |
| `data/kg/lexicon.json` | schéma : 7 types d'entités, synonymes, 7 relations |
| `data/kg/dermatology_kg.graphml` | Knowledge Graph |
| `data/kg/entities.csv`, `relations.csv`, `relation_evidence.jsonl` | entités, relations fusionnées, preuves (passage, document, source, URL, section, page, phrase) |
| `data/kg/graph_stats.json` | statistiques |
| `reports/week3/kg_subgraph.html` | visualisation interactive PyVis |
| `reports/week3/kg_validation_grid.csv` | grille d'inspection (colonne `verdict_humain` à remplir) |
| `reports/week3/tests/*.json` | 24 résultats de tests avec traces |
| `reports/week3/week3_tests_table.csv`, `week3_tests_summary.csv` | tableaux comparatifs |
| `reports/Etat_avancement_RAG_Semaine_3.pdf` | rapport d'avancement (2 pages) |

### Principales observations (résultats réels, `notebooks/18_week3_tests.ipynb`)

- Graphe : 131 entités, 225 relations, 526 preuves, sur 2 712 passages cliniques (EDF + BAD).
- 24 exécutions : les 3 configurations répondent aux 7 questions médicales, s'abstiennent sur T6, aucune citation invalide.
- La correction s'est déclenchée une fois (T6, 2 tentatives puis abstention).
- Échec observé (N1, Hybrid) : des relations mal extraites ont injecté des passages hors sujet (Herpes Zoster, Lupus).

### Limitations

- Graphe dépendant du lexique, incomplet (2 relations seulement pour la gale) et bruité (tableaux, références).
- Inspection documentaire d'un échantillon uniquement : aucune validation clinique.
- 8 questions seulement lors des tests fonctionnels de semaine 3 : l’évaluation comparative est documentée dans la section semaine 4.
- `rebuild_week2_index.py` réexécute aussi le nettoyage du notebook 09, qui écrit `data/processed/documents_cleaned_v2.jsonl`.

---

## Semaine 4 — Benchmark et évaluation comparative

### Objectif

Évaluer les trois architectures à corpus, LLM et paramètres de génération constants, mesurer la qualité du retrieval et des réponses, analyser les erreurs et documenter la reproductibilité de l'expérimentation. Les pipelines de la semaine 3 ne sont pas modifiés après leur évaluation.

### Notebooks et organisation

| Notebook | Contenu |
|---|---|
| `19_benchmark_construction.ipynb` | Gel du corpus V4, constitution de 30 questions, contrôle de redondance, pooling lexical et vectoriel, intégration des jugements initiaux |
| `20_rag_evaluation.ipynb` | Évaluation des trois pipelines, extension et correction des Qrels, métriques de retrieval, génération, abstention, citations, temps de réponse et graphiques |

```text
RAG_DERMATO/
├── app.py
├── rag_core.py
├── rebuild_week2_index.py
├── requirements.txt
├── notebooks/
│   ├── 01 à 18 ...                  # semaines 1 à 3
│   ├── 19_benchmark_construction.ipynb
│   └── 20_rag_evaluation.ipynb
├── data/
│   ├── evaluation/                  # benchmark, annotations et journaux
│   │   └── results/                 # résultats calculés par le notebook 20
│   ├── finetuning/
│   ├── kg/
│   └── processed/
├── reports/
│   └── Etat_avancement_RAG_Semaine_4.pdf
└── .cache/                          # corpus V4 et index, ressources locales
```

### Protocole

- Corpus V4 : 327 documents et 15 530 passages ; empreinte SHA-256 pour contrôler l'intégrité.
- 30 questions : 15 factuelles, 10 combinant plusieurs informations et 5 présumées non répondables. Deux questions sont remplacées après le contrôle sémantique (seuil heuristique 0,85).
- Pool initial : union des top-10 TF-IDF et top-10 FAISS, soit 557 couples uniques. Ajout de 28 couples issus des résultats hybrides et correction ciblée de trois jugements.
- Qrels : 585 jugements de pertinence (313 non pertinents, 131 partiellement pertinents, 141 directement pertinents).
- 22 questions répondables avec des références suffisamment documentées : 66 expériences de retrieval, évaluées à K = 1, 3 et 5. Trois questions (F08, F09, M02) sont exclues pour couverture insuffisante.
- 27 questions soumises aux trois pipelines pour la génération : 81 expériences, dont 15 concernant des questions présumées non répondables.
- Les annotations et réponses attendues sont établies à partir des passages du corpus. L'équipe a confirmé le 01/01/2027 avoir vérifié manuellement les 585 jugements de pertinence, les références et les évaluations de génération (81 expériences, 189 affirmations), sans correction supplémentaire. Les champs finaux sont utilisés dans les notebooks ; les colonnes `suggested_*` et les journaux d'origine restent disponibles pour la traçabilité. Cette confirmation est déclarée par l'équipe et ne constitue pas une validation clinique. Trois références à couverture insuffisante restent exclues des mesures.

### Résultats du retrieval (K = 5)

| Architecture | Precision@5 | Recall@5 | MRR@5 | MAP@5 | nDCG@5 | JudgedRate@5 |
|---|---:|---:|---:|---:|---:|---:|
| Vector RAG | **0,8455** | **0,3668** | 0,8864 | **0,7659** | **0,6891** | 1,0000 |
| Hybrid RAG | 0,7455 | 0,3184 | **0,9242** | 0,6918 | 0,6043 | 1,0000 |
| Hybrid Corrective RAG | 0,7455 | 0,3184 | **0,9242** | 0,6918 | 0,6043 | 1,0000 |

Scores corrigés reproduits sur les passages ordonnés des expériences enregistrées. HitRate@5 = 1 pour les trois configurations. Le JudgedRate indique la couverture des résultats retournés à K = 5, et non celle de l'ensemble du corpus.

| Catégorie | Vector P@5 / nDCG@5 | Hybrid P@5 / nDCG@5 | Corrective P@5 / nDCG@5 |
|---|---:|---:|---:|
| Factuelles (13) | 0,8308 / 0,6477 | 0,7538 / 0,5656 | 0,7538 / 0,5656 |
| Multi-hop (9) | 0,8667 / 0,7489 | 0,7333 / 0,6602 | 0,7333 / 0,6602 |

### Résultats de la génération

| Indicateur | Vector | Hybrid | Corrective |
|---|---:|---:|---:|
| Réponses produites / 27 | 21 | 22 | 23 |
| Abstentions | 3 | 3 | 3 |
| Rejets techniques | 3 | 2 | 1 |
| Support documentaire des citations | **0,6587** | 0,6061 | 0,5652 |
| Taux d'affirmations insuffisamment justifiées | **0,3413** | 0,3939 | 0,4348 |
| Concordance avec la référence | **0,5714** | 0,4773 | 0,4783 |
| Pertinence de la réponse | **0,9286** | 0,7955 | 0,8043 |
| Temps moyen total (s) | 55,63 | 39,60 | 19,69 |

Les mesures qualitatives sont macro-moyennées sur les réponses produites, pas sur l'ensemble des 81 expériences. 118 des 189 affirmations examinées sont jugées justifiées par leur citation ; 71 sont insuffisamment justifiées. La validité structurelle des citations (66 réponses sur 66) ne garantit pas leur fidélité sémantique. Chaque système s'abstient sur 3 des 5 questions présumées non répondables, produit une réponse non justifiée sur U03 et un rejet technique sur U04.

### Analyse comparative

- Le Vector RAG obtient la meilleure qualité documentaire globale sur ce benchmark.
- Le graphe améliore le MRR, mais introduit également du bruit et réduit la précision et la couverture par rapport à la recherche vectorielle seule.
- Le mécanisme correctif n'est pas déclenché sur les 22 questions de retrieval ; il intervient sur U05, qui aboutit à une abstention.
- Les temps moyens observés ne démontrent pas un gain causal de vitesse : ordre fixe, cache et longueur des sorties influencent les durées.
- Exemples d'échecs : U03 (extrapolation sur un patient fictif), U04 (structure JSON invalide), F04 (réponse tronquée pour Vector et Hybrid).

### Reproduction de l'évaluation

Depuis la racine du projet, installer les dépendances dans l'environnement Python utilisé et disposer du corpus local autorisé ainsi que des artefacts V4 :

```bash
conda activate ri-tp2  # si cet environnement est utilisé
pip install -r requirements.txt
python rebuild_week2_index.py
```

Si le graphe n'est pas présent, reconstruire les ressources de semaine 3 en exécutant le notebook 14 avant l'évaluation. Voir les instructions de la semaine 3 pour Ollama et l'interface.

Prérequis dans `data/evaluation/` :

| Fichier | Rôle |
|---|---|
| `passage_annotations_complete_draft.csv` | Jugements initiaux et justifications |
| `expected_answers_complete_draft.jsonl` | Questions, éléments de référence et preuves |
| `additional_annotations_draft.csv` | Jugements complémentaires |
| `qrels_review_corrections.csv` | Trois corrections ciblées |
| `generation_annotations_draft.csv` | Évaluation qualitative des réponses |
| `generation_claims_draft.csv` | Jugements au niveau des affirmations |
| `generation_runs_draft.jsonl` | Journal des 81 générations, à conserver pour éviter de les relancer |
| `retrieval_runs_draft.jsonl` | Journal des expériences de retrieval, réutilisable |

Dans Jupyter ou VS Code, sélectionner le noyau de l'environnement et exécuter :

1. `notebooks/19_benchmark_construction.ipynb` : produit notamment `candidate_passages.csv`, `corpus_snapshot.json`, `previous_questions.csv` et `question_replacement_log.csv`.
2. `notebooks/20_rag_evaluation.ipynb` : vérifie le benchmark et le corpus, enrichit les Qrels, calcule les métriques et exporte les résultats.

Le notebook 20 peut être exécuté dans un nouveau noyau si les fichiers du notebook 19 et les annotations sont présents. Par défaut, `REUSE_RETRIEVAL = True` et `REUSE_GENERATION = True`. Si les journaux complets sont disponibles, les expériences sont réutilisées ; Ollama n'est interrogé que si des générations manquent. De nouvelles réponses exigent de nouveaux jugements qualitatifs correspondants. Ne pas effacer les journaux sans les archiver.

Les résultats finaux sont regroupés dans `data/evaluation/results/` :

- `qrels_reviewed_draft.csv`
- `retrieval_metrics.csv`, `retrieval_comparison.csv`, `retrieval_by_category.csv`
- `generation_comparison.csv`, `abstention_comparison.csv`, `citation_comparison.csv`
- `performance_comparison.csv`, `final_comparison.csv`

### Lancement de l'application

Avec le corpus V4, l'index FAISS et le graphe disponibles, démarrer Ollama (modèle `qwen2.5:3b`) puis :

```bash
streamlit run app.py
```

L'interface permet de choisir une configuration, comparer les trois, consulter les réponses et leurs passages sources, et inspecter les décisions du mécanisme correctif. Les métriques de l'évaluation sont séparées de l'application, dans le notebook 20.

### Traçabilité, droits et limites

Le corpus brut, les caches et les index ne sont pas destinés à être publiés. Les journaux de génération, candidats et annotations peuvent contenir des extraits de sources médicales ; ils doivent rester locaux ou être transmis dans un cadre autorisé si les droits de redistribution ne sont pas établis. Un nouveau clone nécessite donc les ressources locales autorisées et les fichiers d'annotation correspondants. Le rapport PDF peut être remis séparément si son extension est ignorée par Git.

Le benchmark reste de taille limitée, les Qrels ne sont pas exhaustifs, et les mesures qualitatives évaluent la qualité documentaire, sans constituer une validation clinique. Le système est un prototype pédagogique et ne constitue ni un outil de diagnostic ni un outil de prescription.

### Conclusion générale

Le projet réunit un corpus spécialisé, un pipeline RAG modulaire, trois architectures comparables, un benchmark dermatologique, une évaluation expérimentale et une interface interactive. Dans les conditions étudiées, le Vector RAG offre la meilleure qualité documentaire globale, montrant que l'ajout de composants avancés doit être évalué plutôt que présumé bénéfique.

### Traçabilité de la revue documentaire

Voir `data/evaluation/human_review_confirmation.json`. Les noms historiques `*_draft` restent inchangés pour compatibilité ; les statuts et champs finaux déterminent l'usage des données. La confirmation de l'équipe ne modifie pas les scores antérieurs ni les réponses produites.

## Reproduire l’évaluation Graph-only

Depuis la racine du dépôt, créer un environnement Python 3.11.9. Sous Windows avec PowerShell :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install numpy==2.4.6 requests==2.34.2 pandas==3.1.2 networkx==3.6.1 matplotlib==3.11.2 nbformat==5.11.1 ipykernel==7.4.0
```

Ouvrir [le notebook 21](notebooks/21_graph_only_evaluation.ipynb) dans VS Code ou Jupyter, sélectionner le noyau de `.venv` et exécuter toutes les cellules. Le notebook utilise le graphe et le lexique versionnés, les listes de passages historiques et les 23 jugements confirmés dans `data/evaluation/graph_only/qrels_validated.csv`. Le corpus V4 est facultatif. Si le fichier local des passages est présent, le notebook vérifie son empreinte SHA-256. L’exécution ne requiert ni index vectoriel, ni BGE, ni PyTorch, ni Ollama.

Les tableaux, les graphiques et l’analyse sont écrits dans `data/evaluation/graph_only/final/`. La comparaison utilise les mêmes 22 questions et 608 Qrels pour les quatre configurations, à K = 1, 3 et 5. La grille finale du graphe, dans `reports/week3/kg_validation_review_final.csv`, est reproduite à partir de la grille historique et de `reports/week3/kg_validation_proposals.csv`, qui contient les propositions et justifications sans les extraits sources.

La colonne `annotation_origin` identifie les propositions assistées par IA. Les colonnes `review_status` et `review_provenance` distinguent la revue historique rapportée par l’équipe de la confirmation explicite des 23 nouveaux jugements et des 20 verdicts dans la conversation. La grille finale conserve le verdict proposé et la correction humaine de KG11. Les caches, l’environnement virtuel et les brouillons contenant des passages ou des extraits sont réservés à l’usage local.
