# Projet_RI
Évaluation de 11 modèles de RI (VSM, LSI, BIR, BM25, modèles de langue) sur MEDLINE avec précision, rappel, F1, MAP, nDCG et courbes P-R. Interface Streamlit pour explorer les requêtes, résultats classés et métriques. Projet M2 SII – USTHB, Recherche d'Information.


# Indexation MED – Recherche d'Information

Pipeline d'indexation de la collection MED : extraction des documents,
prétraitement (tokenisation, stopwords, stemming de Porter), pondération
TF-IDF, matrice document-terme et index inversé.

## Structure

```
.
├── main.py                  # CLI : extract / index / all
├── requirements.txt
├── src/ir_search/
│   ├── config.py            # chemins et paramètres
│   ├── extraction.py        # med.tar.gz -> documents/doc_<id>.txt
│   ├── loader.py            # chargement des documents
│   ├── preprocessing.py     # tokenisation, stopwords, Porter
│   ├── weighting.py         # TF, DF, IDF, TF-IDF
│   ├── matrix.py            # vocabulaire + matrice document-terme
│   ├── inverted_index.py    # index inversé + écriture TSV
│   ├── queries.py           # MED.QRY (requêtes) et MED.REL (jugements)
│   ├── models/
│   │   └── language_model.py  # modèle de langue Jelinek-Mercer
│   ├── evaluation.py        # toutes les métriques
│   ├── plots.py             # courbes Précision–Rappel
│   └── pipeline.py          # orchestration des étapes
├── notebooks/               # notebooks Colab minces qui appellent le package
└── tests/
```

## Utilisation

Placer ce dossier à la racine du projet (à côté de `med.tar.gz`), puis :

```bash
pip install -r requirements.txt
python main.py all        # extraction + indexation
python main.py extract    # étape 1 seulement
python main.py index      # étape 2 seulement
python main.py evaluate   # classement + métriques + courbes + gain (%)
pytest                    # tests
```

Sorties dans `output/` : `document_term_matrix.csv`, `InvertedIndex_Porter.txt`.

## Formules

- TF = freq / max_freq (max du document)
- IDF = log10(N / (df + 1))
- Poids = TF × IDF

## Évaluation

```bash
python main.py evaluate                          # tous les modèles enregistrés
python main.py evaluate --models lm_jm           # un modèle précis
python main.py evaluate --baseline lm_jm         # modèle de référence du gain (%)
python main.py evaluate --pr-query 5             # courbe P–R d'une autre requête
```

Pour chaque modèle, les requêtes sont classées (même prétraitement que les
documents) puis évaluées avec les jugements de `MED.REL`.

| Métrique | Implémentation |
|---|---|
| Précision, Rappel, F1 | `P@k`, `R@k`, `F1@k` pour k = 5, 10, 20 |
| Courbe Précision–Rappel | un point par rang, jusqu'au rappel 1.0 (`pr_curve_query_<n>.png`) |
| Courbe P–R interpolée | 11 niveaux de rappel, moyenne sur les requêtes (`pr_curve_interpolated.png`) |
| MAP | moyenne de `AP` |
| MAP interpolée | moyenne de `iAP` (moyenne des 11 précisions interpolées) |
| R-Precision | précision au rang R = nombre de pertinents de la requête |
| RR | 1 / rang du 1er pertinent (la moyenne est le MRR) |
| DCG@20, nDCG@20 | gain binaire, `Σ rel_i / log2(i+1)`, nDCG = DCG / DCG idéal |
| Gain (%) | `(nDCG@20 modèle − nDCG@20 référence) / référence × 100`, requêtes 1 à 10 |

Sorties dans `output/evaluation/` : `summary.csv` (moyennes par modèle),
`per_query_<modèle>.csv`, `gain.csv`, `interpolated_pr_curve.csv`,
`ranking_<modèle>.txt` et les courbes PNG.

## Ajouter un modèle (VSM, LSI, BIR, BM25, ...)

1. Créer une classe avec `rank(query_terms, query_id=None)` qui retourne
   `[(doc_id, score), ...]` trié par score décroissant, pour tous les documents.
2. L'enregistrer dans `MODEL_FACTORIES` (`src/ir_search/models/__init__.py`) avec
   une fonction `factory(doc_terms, relevance)`. `relevance` contient les
   jugements MED.REL pour les modèles « avec pertinence ».
3. `python main.py evaluate` l'évalue et le compare automatiquement aux autres
   (tableau, courbes, gain %).

## Modèle de langue – Jelinek-Mercer (λ = 0.2)

```
P_JM(w|d)  = λ · tf(w,d)/|d| + (1 - λ) · cf(w)/|C|     (cours ch. 9, diapo 25)
RSV(q,d)   = Π P_JM(w|d)   ;   score = Σ log P_JM(w|d)   (domaine logarithmique)
```
