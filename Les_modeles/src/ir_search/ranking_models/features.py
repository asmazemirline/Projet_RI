"""Caractéristiques : le score de chaque modèle de RI pour chaque (requête, document)."""

import numpy as np

from ..models import MODEL_FACTORIES

CANDIDATES_PER_MODEL = 100


def feature_model_names():
    """Tous les modèles enregistrés, sauf ceux qui lisent MED.REL (nom en « _rel »)."""
    return [name for name in MODEL_FACTORIES if not name.endswith("_rel")]


def _normalize(column):
    finite = np.isfinite(column)
    if not finite.any():
        return np.zeros_like(column)
    low, high = column[finite].min(), column[finite].max()
    column = np.where(finite, column, low)
    return (column - low) / (high - low) if high > low else np.zeros_like(column)


def build_features(doc_terms, query_terms, names):
    """Retourne doc_ids, {qid: matrice documents × modèles}, {qid: indices candidats}."""
    doc_ids = sorted(doc_terms)
    position = {doc_id: i for i, doc_id in enumerate(doc_ids)}
    features = {q: np.zeros((len(doc_ids), len(names))) for q in query_terms}
    candidates = {q: set() for q in query_terms}

    for column, name in enumerate(names):
        model = MODEL_FACTORIES[name](doc_terms, {})
        for qid, terms in query_terms.items():
            ranked = model.rank(terms, query_id=qid)
            for doc_id, score in ranked:
                features[qid][position[doc_id], column] = score
            features[qid][:, column] = _normalize(features[qid][:, column])
            candidates[qid].update(position[d] for d, _ in ranked[:CANDIDATES_PER_MODEL])

    return doc_ids, features, {q: np.array(sorted(c)) for q, c in candidates.items()}
