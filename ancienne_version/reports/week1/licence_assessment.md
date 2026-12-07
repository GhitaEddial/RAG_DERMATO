# Évaluation des conditions d'accès et de réutilisation des sources

*Semaine 1 — vérifiée le 6 décembre 2026. Ce document n'est pas un avis juridique ; il documente les décisions prises pour un usage académique, local et non commercial.*

Principe appliqué : **la disponibilité publique d'un document n'implique pas une autorisation de réutilisation.** Chaque source a été classée dans l'une des trois catégories suivantes (champ `license_status` de `data/raw/metadata.jsonl` et de `corpus_inventory.csv`).

| Statut | Signification | Décision |
|---|---|---|
| `open_licence_reuse_permitted` | Licence Creative Commons explicite sur le document | Inclus |
| `public_free_access_no_explicit_licence_tdm_research_use` | Distribué gratuitement par l'organisme émetteur, sans licence ouverte explicite | Inclus pour l'indexation locale à des fins de recherche non commerciale (exceptions de fouille de textes et de données : UK CDPA s.29A, directive UE 2019/790 art. 3). Aucune redistribution des passages ; **revue requise avant tout déploiement public** |
| `excluded_reuse_not_established` | Autorisation de l'hébergeur non établie | Non téléchargé, exclu |

## 1. IntechOpen — Dermatology (subject 175)

* Accès : `robots.txt` de `www.intechopen.com` et de `cdn.intechopen.com` autorise `User-agent: *` (seuls certains robots d'entraînement d'IA sont bloqués). Notre usage relève de la recherche documentaire (retrieval), pas de l'entraînement de modèles.
* Licence : chaque chapitre porte la mention « Licensee IntechOpen. This chapter is distributed under the terms of the Creative Commons Attribution… License ». Lecture automatique de cette mention dans chaque page HTML (`src/inventory.py::intechopen_chapter_licence`).
  * CC BY 3.0 : 261 chapitres ; CC BY 4.0 : 33 chapitres.
  * Un chapitre (76331) contient aussi un lien CC BY-NC-ND 4.0 : il concerne une figure reprise d'une autre publication (lignes directrices japonaises), pas le chapitre lui-même. Les figures ne sont pas indexées.
* 83 chapitres anciens (livres de 2011–2013 et quelques autres) sont « PDF-only » : la page HTML ne contient que les métadonnées. Le texte intégral a été obtenu à partir du PDF de l'éditeur (`https://cdn.intechopen.com/pdfs/<id>.pdf`), couvert par la même licence CC BY.
* Statut : `open_licence_reuse_permitted`.

## 2. British Association of Dermatologists — *Dermatology: Handbook for Medical Students & Junior Doctors* (3e éd., 2020)

* Diffusé gratuitement par la BAD sur son CDN à destination des étudiants en médecine ; aucune licence ouverte ni condition de réutilisation n'est indiquée dans le PDF (seulement « supported by the British Association of Dermatologists » et des mentions © sur certaines photographies).
* Les photographies ne sont pas extraites (pas de traitement d'images).
* Statut : `public_free_access_no_explicit_licence_tdm_research_use` — inclus pour l'indexation locale, `license_review_required = true`.

## 3. European Dermatology Forum — Guidelines and consensus statements

* `robots.txt` de `www.guidelines.edf.one` : `Disallow:` vide (tout est autorisé).
* Les PDF sont mis à disposition gratuitement par l'EDF. Deux documents (carcinome épidermoïde parties I et II, *European Journal of Cancer* 2026) portent une licence **CC BY-NC 4.0**, détectée automatiquement → `open_licence_reuse_permitted` (usage non commercial). Les autres sont © EDF/EADV/sociétés savantes sans licence ouverte → `public_free_access_no_explicit_licence_tdm_research_use`.
* Règles de sélection appliquées automatiquement à la page de liste (journal complet de décisions : `data/raw/edf_guidelines/selection_log.jsonl`) :
  * **conservés** : lignes « Guideline » (y compris guidelines en plusieurs parties/sections) et la déclaration de consensus sur l'urticaire inductible, hébergées en PDF sur `guidelines.edf.one` ;
  * **exclus** : annexes, rapports de méthodes, rapports de preuves, listes d'abréviations, tableaux supplémentaires (.xls), diapositives d'implémentation (.pptx), page de titre ;
  * **exclu car remplacé** : guideline kératose actinique 2015 (remplacée par la guideline EADO/EDF/EADV/UEMS 2023) ;
  * **exclus car hors périmètre** : guidelines IUSTI portant sur les infections sexuellement transmissibles (chancre mou, chlamydia, herpès génital, gonorrhée, VIH, LGV, mycoplasme, partenaires, proctite, syphilis, balanoposthite, condylomes, molluscum) ; les guidelines IUSTI sur les infestations cutanées (gale, phtiriase pubienne) sont conservées ;
  * **non collectés (liens externes)** : guidelines « vivantes » EuroGuiDerm (dermatite atopique, psoriasis), guideline internationale de l'urticaire (*Allergy*), et guidelines liées vers des revues (CBC, mélanome, mycosis fongoïde…). Elles ne sont pas hébergées par l'EDF et relèvent des conditions d'autres éditeurs. Ce sont les extensions prioritaires du corpus.
* Résultat : 74 lignes analysées → 35 documents conservés, 0 erreur de téléchargement.

## 4. *100 Cases in Dermatology* (Morris-Jones, Powell, Benton — Hodder Arnold / CRC Press, 2011)

* Il s'agit d'un manuel commercial protégé par le droit d'auteur. L'URL fournie pointe vers un serveur de bibliothèque universitaire (`namdu.uz`) ; aucune indication ne permet d'établir que cet hébergeur est autorisé à redistribuer l'ouvrage, ni que l'éditeur autorise son extraction automatique.
* **Décision : document non téléchargé et exclu du corpus interrogeable** (`excluded_reuse_not_established`). Il figure dans `corpus_inventory.csv` avec le motif d'exclusion.
* Conséquence : le corpus ne contient pas de recueil de cas cliniques structurés (question → description → explication). Les questions de tests ont été choisies pour ne pas dépendre de cette source. Piste d'amélioration : rechercher des cas cliniques sous licence ouverte (par ex. revues de cas en libre accès sous CC BY).

## 5. Constats de qualité ayant une incidence sur le corpus (vérifiés lors de la construction)

* **Fichiers identiques sur le site EDF** : les PDF « Photodermatoses — Section V (genomic instability diseases) » et « Section VI (phototoxicity) » sont **octet pour octet identiques** (même SHA-256) et leur contenu traite de la phototoxicité. La section VI (titre correspondant au contenu) est conservée ; la section V est exclue comme doublon exact (`reports/week1/duplicates.csv`). Le contenu réel de la section V n'est donc pas disponible depuis la page de l'EDF.
* **Pages numérisées sans couche texte** : quelques PDF EDF contiennent des pages scannées (images) sans texte extractible — notamment le dermatofibrosarcome protubérant (pages 2–25), le carcinome de Merkel (pages 24–49), certaines pages de la guideline vitiligo et des ulcères veineux (pages 64–69). L'OCR est hors périmètre de la semaine 1 (pas de traitement d'image) : ces pages manquent dans le corpus et sont comptées dans `data/processed/extraction_log.jsonl` (`empty_pages`). C'est une limite documentée et une piste d'amélioration (OCR Tesseract sur ces seules pages).
* **Chapitres IntechOpen vides** : `intechopen_25242` et `intechopen_25246` (livre *Contact Dermatitis*) sont des PDF de 2 pages sans aucun texte ni image extractible ; ils sont exclus pour qualité insuffisante (< 300 mots).
