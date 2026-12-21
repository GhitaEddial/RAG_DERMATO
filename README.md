# Dermatology RAG Assistant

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
ollama serve              # si Ollama n'est pas déjà lancé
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
- 8 questions seulement : l'évaluation quantitative est prévue en semaine 4.
- `rebuild_week2_index.py` réexécute aussi le nettoyage du notebook 09, qui écrit `data/processed/documents_cleaned_v2.jsonl`.
