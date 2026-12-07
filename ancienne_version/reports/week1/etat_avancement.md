# État d'avancement — Semaine 1 : recherche d'information en dermatologie

**Projet :** Conception et implémentation d'un système de RI et de RAG pour les connaissances dermatologiques · **Période :** semaine 1 / 4 · **Rapport détaillé :** `README.md`

## 1. Cas d'usage

**Besoin.** Retrouver rapidement, dans une base documentaire dermatologique fiable, les passages qui répondent à une question (définition, signes cliniques, physiopathologie, traitement, recommandations), **avec leur source exacte** (document, page ou section, URL). Ce composant de recherche sera le « R » du futur assistant RAG.

**Utilisateurs cibles.** Étudiants en médecine et en dermatologie ; professionnels de santé en recherche documentaire ; public cherchant une information éducative.

**Périmètre.** Dermatologie clinique générale, textes en anglais. Semaine 1 : recherche uniquement (Top-3 passages + scores + sources). **Hors périmètre** : génération par LLM, chat, images/multimodal, OCR. L'outil est éducatif : il ne pose pas de diagnostic et ne remplace pas le jugement clinique.

## 2. Corpus

| Source | Documents retenus | Format | Licence |
|---|---|---|---|
| IntechOpen (sujet Dermatologie) | 292 chapitres (211 HTML + 81 PDF) | HTML / PDF | CC BY 3.0/4.0 (vérifiée par chapitre) |
| European Dermatology Forum | 34 guidelines cliniques (annexes, rapports de méthode, versions remplacées exclus) | PDF | accès libre ; 2 sous CC BY-NC 4.0, les autres sans licence ouverte → indexation locale de recherche (exception TDM), revue avant toute diffusion |
| British Association of Dermatologists | 1 manuel (*Dermatology Handbook*, 3ᵉ éd., 2020) | PDF | accès libre sans licence explicite → indexation locale de recherche, revue avant toute diffusion |
| *100 Cases in Dermatology* | **exclu** | — | autorisation de réutilisation non établie |

**Total : 327 documents, 1,8 M de mots, 14 411 passages.** Exclus : 2 chapitres vides, 1 doublon exact. Taille justifiée : couverture de toutes les grandes familles de pathologies, sources fiables (comité de lecture, sociétés savantes), encodage complet en ≈ 5 min et index de 22 Mo sur un portable, ce qui permet d'itérer pendant 4 semaines. Les images ont été retirées de la chaîne de traitement (archivées hors pipeline) ; les fichiers HTML/PDF originaux sont conservés intacts.

## 3. Choix techniques justifiés

* **Extraction** : BeautifulSoup (contenu principal des chapitres, titres, listes, tableaux ; menus et pied de page supprimés) ; PyMuPDF (ordre de lecture, numéros de page, en-têtes/pieds répétés, césures, colonnes). Contrôle qualité sur 12 documents de toutes les sources (couverture lexicale ≈ 0,99 en HTML, 0,73–0,98 en PDF ; écarts expliqués).
* **Prétraitement prudent** : NFC, espaces, artefacts ; chiffres, unités, négations et abréviations médicales conservés ; aucune racinisation pour le dense.
* **Découpage *section-aware*** (implémenté sans LangChain) : ~256 tokens (max 350, min 50) mesurés avec le tokenizer du modèle, coupure aux frontières de phrase et de section. Choisi parce que les documents sont structurés en sections : chaque passage parle d'un seul sujet et peut être cité (page ou section), alors qu'une fenêtre fixe coupe les phrases. Entrée maximale 417 tokens < 512 : aucune troncature.
* **Modèle dense** : `BAAI/bge-small-en-v1.5` (anglais, 384 dim., 512 tokens, licence MIT, instruction de requête asymétrique, exécutable localement).
* **Index** : FAISS `IndexFlatIP` sur vecteurs normalisés L2 (produit scalaire = cosinus), recherche **exacte** : avec 14 411 vecteurs, une requête prend ≈ 1 ms ; un index approché n'apporterait rien. Correspondance vecteur i ↔ ligne i de `passage_mapping.jsonl`.

## 4. Avancement

| Étape | État | Résultat |
|---|---|---|
| 1. Cas d'usage | ✔ | défini ci-dessus |
| 2. Corpus collecté et préparé | ✔ | `metadata.jsonl`, `corpus_inventory.csv`, `documents.jsonl` |
| 3. Passages + métadonnées | ✔ | `passages.jsonl` (identifiant, texte, document, page/section, URL) |
| 4. Index sauvegardé | ✔ | `data/indexes/` ; rechargement en 0,16 s, 6/6 contrôles OK, résultats identiques |
| 5. Premières expériences | ✔ | 5 questions, Top-3, sources, observations (`retrieval_tests.md`) |

**Premiers résultats (5 questions).** Pour les 5 questions, au moins un passage pertinent est dans le top-3 (T2 et T3 : 3/3 ; T1, T4, T5 : 2/3), y compris pour la question en langage courant sur l'acné. Ce sont des observations sur 5 questions, pas une évaluation chiffrée.

**Limites observées** : redondance (passages d'un même chapitre), sur-représentation d'IntechOpen (78 % des passages), pages scannées sans OCR, contexte parfois coupé entre deux passages.

**Semaine 2** : jeu de questions et Qrels élargis, recherche hybride et re-classement, diversification des résultats, puis génération de réponses citant leurs sources.
