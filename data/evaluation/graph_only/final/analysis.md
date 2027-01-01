# Évaluation de la recherche par graphe seul

Les quatre configurations sont comparées sur les mêmes 22 questions et les mêmes 608 Qrels, à partir des listes historiques et du classement Graph-only. Le benchmark compte 13 questions factuelles et 9 multi-hop. Les 23 nouveaux scores assistés par IA ont été confirmés dans la conversation. Pour les 585 scores historiques, le dépôt consigne une confirmation de revue communiquée par l'équipe.

## Résultats à K = 5

| architecture | Precision | Recall | HitRate | MRR | MAP | NDCG |
| --- | --- | --- | --- | --- | --- | --- |
| Vector RAG | 0.845 | 0.363 | 1.000 | 0.886 | 0.766 | 0.686 |
| Hybrid RAG | 0.745 | 0.315 | 1.000 | 0.924 | 0.692 | 0.603 |
| Corrective RAG | 0.745 | 0.315 | 1.000 | 0.924 | 0.692 | 0.603 |
| Graph-only | 0.191 | 0.075 | 0.591 | 0.591 | 0.168 | 0.132 |

| category | architecture | questions | Precision | Recall | HitRate | MRR | MAP | NDCG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| factual | Corrective RAG | 13 | 0.754 | 0.319 | 1.000 | 0.923 | 0.695 | 0.563 |
| factual | Graph-only | 13 | 0.200 | 0.080 | 0.538 | 0.538 | 0.176 | 0.132 |
| factual | Hybrid RAG | 13 | 0.754 | 0.319 | 1.000 | 0.923 | 0.695 | 0.563 |
| factual | Vector RAG | 13 | 0.831 | 0.357 | 1.000 | 0.885 | 0.741 | 0.643 |
| multi_hop | Corrective RAG | 9 | 0.733 | 0.309 | 1.000 | 0.926 | 0.688 | 0.660 |
| multi_hop | Graph-only | 9 | 0.178 | 0.068 | 0.667 | 0.667 | 0.158 | 0.133 |
| multi_hop | Hybrid RAG | 9 | 0.733 | 0.309 | 1.000 | 0.926 | 0.688 | 0.660 |
| multi_hop | Vector RAG | 9 | 0.867 | 0.370 | 1.000 | 0.889 | 0.801 | 0.749 |

Les tableaux CSV donnent également les résultats à K = 1 et 3. Les graphiques présentent les six métriques de recherche à ces trois valeurs de K et la comparaison par catégorie à K = 5.

## Apport du graphe

Le Graph-only renvoie 57 couples question–passage. Il restitue 4 couples annotés pertinents qui étaient absents du top 5 des trois configurations historiques. Il retrouve au moins un passage pertinent pour 13 questions sur 22. La combinaison par graphe et recherche vectorielle peut donc accéder à des preuves complémentaires, même si la stratégie de fusion archivée ne les a pas retenues dans son top 5.

À K = 5, le rappel du Graph-only atteint 7.5%, contre 36.3% pour Vector RAG et 31.5% pour Hybrid RAG. Le MRR de l'hybride vaut 0.924, contre 0.886 pour le vectoriel. Ce gain de rang du premier passage pertinent ne suffit pas à attribuer un effet causal au graphe, car la fusion change aussi le classement. Les deux variantes hybrides ont des listes archivées identiques sur ces questions.

Le Graph-only affiche un HitRate@5 de 53.8% sur les questions factuelles et de 66.7% sur les multi-hop. Le BFS explore un seul niveau, y compris pour les questions multi-hop. Il ne produit pas de chaîne d'inférence entre plusieurs relations.

## Limites

- Aucune entité du lexique reliée au graphe n'est reconnue pour 7 questions (F05, F10, F12, F13, F14, M08, M09). Les listes vides comptent dans les moyennes. Le graphe couvre 35 des 327 documents du corpus V4.
- La revue des 20 extraits donne 13 verdicts corrects, 6 incorrects et 1 ambigu. Cette grille porte sur un échantillon de justificatifs. Elle ne mesure pas l'exactitude de l'ensemble du graphe. La correction humaine de KG11 est conservée dans la grille finale. Le graphe utilisé pour l'évaluation reste celui des expériences.
- Le rappel, MAP et NDCG dépendent du pool annoté. Les 23 nouvelles Qrels complètent les top 5 observés, avec 4 nouveaux jugements positifs. Les résultats se limitent à ces 22 questions répondables et ne permettent pas de conclure sur l'abstention, la qualité des réponses générées ou la généralisation à d'autres questions.
