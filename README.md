# Projet RAG – Semaine 1 : recherche de passages en dermatologie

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
