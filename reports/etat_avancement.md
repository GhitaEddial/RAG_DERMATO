# État d'avancement – Semaine 1

**Projet :** recherche de passages en dermatologie (base d'un futur assistant RAG)

## 1. Cas d'usage

- **Besoin :** retrouver rapidement des passages fiables qui répondent à une question de dermatologie, avec leur source (document, page ou section, lien).
- **Utilisateurs visés :** étudiants en médecine et en dermatologie, professionnels de santé qui cherchent une information.
- **Périmètre :** dermatologie clinique générale (maladies, causes, signes cliniques, traitements, recommandations), textes en anglais.
- **Limites :** outil éducatif, il ne fait pas de diagnostic. Cette semaine il n'y a que la recherche, pas de génération de réponse.

## 2. Corpus

| Source | Documents gardés | Format |
|---|---|---|
| IntechOpen, rubrique Dermatologie (CC BY) | 292 chapitres | HTML et PDF |
| European Dermatology Forum (guidelines cliniques) | 34 | PDF |
| British Association of Dermatologists (manuel 2020) | 1 | PDF |

- **Total :** 327 documents, environ 2 millions de mots.
- **Exclus :** 2 chapitres vides, 1 doublon, et le livre *100 Cases in Dermatology*, faute d'autorisation de réutilisation.
- **Taille :** elle couvre les grandes maladies de peau et les recommandations européennes, et reste assez petite pour être traitée sur un portable.
- **Inventaire :** `data/processed/inventaire_corpus.csv` (identifiant, titre, source, URL, format, date, licence).

## 3. Choix techniques

- **Extraction :**
  - BeautifulSoup pour le HTML (sections du chapitre, sans les références).
  - PyMuPDF pour les PDF : page par page, on retire les en-têtes et pieds de page répétés.
- **Nettoyage simple :** espaces, mots coupés, numéros de page. On garde les chiffres et les termes médicaux.
- **Contrôle qualité sur un échantillon** de 7 documents : ordre du texte, caractères, répétitions, sections et pages.
- **Passages :** 200 mots avec 40 mots de chevauchement, découpés par page (PDF) ou par section (HTML), ce qui donne **14 658 passages**. Chacun a un identifiant, son texte, l'identifiant du document et sa page ou sa section.
- **Embeddings :** `BAAI/bge-small-en-v1.5`, modèle anglais, gratuit, léger, fait pour la recherche question → passage.
- **Index :** FAISS `IndexFlatIP` sur vecteurs normalisés, soit une similarité cosinus en recherche exacte, suffisante pour environ 15 000 passages. L'index est sauvegardé, puis rechargé sans recalcul avec les mêmes résultats.

## 4. Avancement

| Étape | État |
|---|---|
| Cas d'usage | fait |
| Corpus collecté, extrait et vérifié | fait |
| Passages et métadonnées | fait |
| Index vectoriel sauvegardé et rechargé | fait |
| 5 premières recherches | fait |

- **Résultats :** 3 questions sur 5 sont réussies (vitiligo, pemphigoïde, IL-23/Th17).
- **Gale (T4) :** le bon document est trouvé, mais les passages retrouvés sont la page de titre et les auteurs.
- **Question en langage courant sur l'acné (T5) :** un seul passage pertinent sur trois.

**Suite :**
- mieux nettoyer les pages de titre des PDF ;
- tester plus de questions ;
- ajouter la génération de réponses avec les sources.
