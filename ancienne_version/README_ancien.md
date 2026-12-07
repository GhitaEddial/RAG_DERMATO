# Projet RAG – Semaine 1 : recherche de passages en dermatologie

Objectif de la semaine 1 (énoncé `RAG-Semaine1.pdf`) : définir le cas d'usage, constituer un premier corpus, préparer les passages, construire et sauvegarder un index vectoriel, puis tester les premières recherches. Pas de génération par LLM cette semaine.

## Livrables

| Livrable demandé | Fichier |
|---|---|
| État d'avancement (2 pages max) | [`reports/week1/etat_avancement.md`](reports/week1/etat_avancement.md) / [PDF](reports/week1/etat_avancement.pdf) |
| Inventaire du corpus | [`reports/week1/corpus_inventory.csv`](reports/week1/corpus_inventory.csv) |
| Passages préparés | `data/processed/passages.jsonl` |
| Notebook / script exécutable | `scripts/` et `notebooks/` (voir « Lancement » plus bas) |
| Tableau des cinq tests | [`reports/week1/retrieval_tests.md`](reports/week1/retrieval_tests.md) (et `.csv`) |

## 1. Cas d'usage

- **Besoin** : retrouver rapidement des passages fiables sur une question de dermatologie, avec la source (document, page ou section, URL).
- **Utilisateurs** : étudiants en médecine et en dermatologie, professionnels de santé qui cherchent une info documentaire.
- **Domaine** : dermatologie clinique générale (maladies, causes, signes cliniques, diagnostic, traitements, recommandations). Textes en anglais.
- **Limites** : outil éducatif, il ne fait pas de diagnostic et ne remplace pas un médecin. Pas d'images, pas de génération de réponse.
- **Cinq exemples de questions** :
  1. What is vitiligo?
  2. What are the clinical features of bullous pemphigoid?
  3. What is the role of the IL-23/Th17 axis in the pathogenesis of psoriasis?
  4. What are the recommended treatments for classical scabies according to European guidelines?
  5. Which creams or gels are used for a teenager with blackheads and red inflamed spots on the face?

## 2. Corpus

| Source | Documents gardés | Format | Licence |
|---|---|---|---|
| IntechOpen (rubrique Dermatologie) | 292 chapitres | 211 HTML + 81 PDF | CC BY |
| European Dermatology Forum (EDF) | 34 guidelines cliniques | PDF | accès libre (2 en CC BY-NC), indexation locale seulement |
| British Association of Dermatologists (BAD) | 1 manuel (2020) | PDF | accès libre, indexation locale seulement |

**Total : 327 documents, environ 1,8 million de mots.**
- Exclus : 2 chapitres vides, 1 guideline en double, et le livre *100 Cases in Dermatology*, parce qu'on n'a pas trouvé d'autorisation de réutilisation.
- Pourquoi cette taille : ça couvre les grandes maladies et les recommandations européennes, et ça reste léger. L'encodage prend environ 5 min sur un portable et l'index fait 22 Mo, donc on peut refaire les étapes pendant les 4 semaines.
- Pour chaque document, l'inventaire donne : identifiant, titre, source, URL, format, date ou version, chemin local et licence.

**Extraction** (`src/preprocessing.py`) :
- HTML : BeautifulSoup. On garde titres, paragraphes, listes et tableaux ; on enlève menus, pubs et bibliographie.
- PDF : PyMuPDF. On garde les numéros de page ; on enlève les en-têtes et pieds de page répétés et on recolle les mots coupés.
- Le texte est nettoyé sans enlever les chiffres, les unités ni les abréviations médicales.

**Contrôle qualité sur un échantillon** (notebook 06, [`extraction_quality.csv`](reports/week1/extraction_quality.csv)) :
- 12 documents de toutes les sources et de tous les formats.
- Vérifiés : ordre du texte, caractères, tableaux, éléments manquants ou répétés, avec des relectures à la main.
- Résultat : le HTML est quasi parfait. Certains PDF EDF ont des pages scannées (texte manquant, pas d'OCR) et quelques mots collés.

## 3. Passages et métadonnées

- **Découpage par section** (`src/chunking.py`) : on regroupe les paragraphes d'une même section jusqu'à environ 256 tokens (max 350), et on coupe toujours entre deux phrases.
- **Pourquoi** : les documents sont bien structurés (titres, sections). Chaque passage parle donc d'un seul sujet, reste compréhensible et peut être cité avec sa page ou sa section. Une fenêtre de taille fixe couperait au milieu des phrases.
- **Contexte** : le titre du document et la section sont ajoutés devant le passage au moment du calcul de l'embedding. Un passage « Treatment » reste ainsi lié à sa maladie.
- **Résultat : 14 411 passages** (médiane 197 tokens), tous sous la limite de 512 tokens du modèle.

Exemple de passage (champs principaux) :

```json
{"passage_id": "edf_scabies_iusti_guideline_2017::sec0009",
 "document_id": "edf_scabies_iusti_guideline_2017",
 "text": "-Permethrin 5% cream applied head to toe and washed off after 8-12 hours. ...",
 "title": "European guideline: Scabies", "source": "European Dermatology Forum",
 "source_url": "https://www.guidelines.edf.one/files/guideline-22.pdf",
 "location": "p. 5 | section: Developed by the IUSTI-Europe Guideline Editorial Board > Recommended treatments",
 "page_start": 5, "page_end": 5, "token_count": 117}
```

Chaque passage a les 4 champs demandés : identifiant unique, texte, identifiant du document source, et repère (page pour les PDF, section et ancre pour le HTML).

## 4. Index vectoriel

- **Modèle d'embeddings** : `BAAI/bge-small-en-v1.5`.
  - Pourquoi : le corpus est en anglais ; le modèle est gratuit, léger (384 dimensions, 512 tokens max) et tourne en local ; il est fait pour la recherche question → passage.
  - Les questions sont encodées avec l'instruction du modèle, les passages sans.
- **Index** : FAISS `IndexFlatIP` sur des vecteurs normalisés (le produit scalaire est donc égal au cosinus).
  - Pourquoi : la recherche est exacte, et avec 14 411 passages elle prend environ 1 ms, donc pas besoin d'un index approché ni d'une base vectorielle.
- **Sauvegarde** (`data/indexes/`) :
  - `faiss.index` : les vecteurs ;
  - `embeddings.npy` : une copie des vecteurs ;
  - `passage_mapping.jsonl` : la ligne i correspond au vecteur i, avec l'identifiant, le texte et les métadonnées ;
  - `index_config.json` : modèle, dimension, nombre de passages.
- **Rechargement vérifié** (`scripts/verify_index.py`) : l'index se recharge en 0,16 s sans recalculer les embeddings, et on obtient les mêmes résultats avant et après ([`index_verification.json`](reports/week1/index_verification.json)).

## 5. Premières recherches : tableau des cinq tests

La question est encodée avec le même modèle, puis on cherche les 3 passages les plus proches dans l'index sauvegardé. Le tableau complet (passages attendus, textes et URL) est dans [`retrieval_tests.md`](reports/week1/retrieval_tests.md).

| Test | Question | Top-3 retrouvés (score) | Observation |
|---|---|---|---|
| T1 | What is vitiligo? | 0,831 / 0,830 / 0,814 (chapitres IntechOpen sur le vitiligo) | 2/3 pertinents. Le 1er parle de l'impact psychologique, pas de la définition |
| T2 | Clinical features of bullous pemphigoid? | 0,816 / 0,809 / 0,799 (chapitre *Bullous Pemphigoid*) | 3/3 pertinents, mais les 3 viennent du même chapitre |
| T3 | IL-23/Th17 axis in psoriasis? | 0,920 / 0,913 / 0,909 | 3/3 pertinents ; les rangs 2 et 3 se répètent presque |
| T4 | Treatments for scabies (European guidelines)? | 0,857 / 0,786 / 0,783 (guideline EDF gale 2017) | 2/3 : bon document, mais le passage « Recommended treatments » n'est pas dans le top-3 |
| T5 | Creams for a teenager with blackheads and red spots? | 0,669 / 0,667 / 0,666 | 2/3 : trouve l'acné sans le mot « acne » ; le 2e parle du psoriasis |

**Ce qu'on retient** :
- Ça marche bien sur les questions médicales précises, et même sur une question formulée en langage courant (T5).
- Les problèmes vus : plusieurs résultats du même chapitre (redondance), des passages qui ressemblent à la question sans y répondre, et des scores très proches quand la question est vague.
- Ce sont 5 questions seulement : ce sont des observations, pas une évaluation chiffrée. Les Qrels viendront dans les semaines suivantes.

## Lancement

Environnement : Python 3.11 (conda `ri-tp2`).

```bash
pip install -r requirements.txt
```

Tout est déjà calculé. Pour juste relancer les tests de recherche (environ 1 min, sans recalculer les embeddings) :

```bash
python scripts/run_retrieval_tests.py
```

Pour tout refaire depuis le début, dans cet ordre :

| Étape | Commande | Durée (M2) |
|---|---|---|
| Collecte EDF + PDF IntechOpen | `python scripts/collect_sources.py` | ~5 min |
| Inventaire, extraction, passages | `python scripts/build_corpus.py` | ~8 min |
| Embeddings + index FAISS | `python scripts/build_index.py` | ~5 min |
| Vérifier le rechargement | `python scripts/verify_index.py` | < 1 min |
| Les cinq tests | `python scripts/run_retrieval_tests.py` | ~1 min |
| Tests unitaires | `python -m pytest -q` | quelques s |

## Organisation du projet

```text
RAG_DERMATO/
├── config/retrieval_config.json   paramètres (découpage, modèle, index)
├── data/raw/                      documents originaux + metadata.jsonl
├── data/processed/                documents.jsonl, passages.jsonl
├── data/indexes/                  index FAISS sauvegardé
├── data/evaluation/               les 5 questions de test
├── notebooks/                     01-02 collecte, 03 EDF, 05 corpus, 06 extraction, 07 passages, 09 index, 10 tests
├── src/                           le code (collecte, extraction, découpage, embeddings, index, recherche)
├── scripts/                       les scripts à lancer
├── tests/                         tests unitaires
├── reports/week1/                 livrables et figures
└── archive/extras/                essais en plus, non demandés (TF-IDF/BM25, 2e modèle, ancien README)
```

## Sources

- IntechOpen, rubrique Dermatology : https://www.intechopen.com/subjects/175
- British Association of Dermatologists, *Dermatology: Handbook for medical students*, 3e éd., 2020
- European Dermatology Forum, guidelines : https://www.guidelines.edf.one/edf-guidelines-and-consensus-statements
- Modèle : BAAI/bge-small-en-v1.5 (Hugging Face) ; FAISS (Meta) ; PyMuPDF ; BeautifulSoup
