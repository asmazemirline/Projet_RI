"""Construction de la matrice Document–Terme."""

from typing import Dict, List

import pandas as pd

from .preprocessing import Tokens
from .weighting import Weights


def build_vocabulary(doc_terms: Dict[int, Tokens]) -> List[str]:
    """Vocabulaire trié (ordre alphabétique) de tous les termes du corpus."""
    vocabulary = set()
    for terms in doc_terms.values():
        vocabulary.update(terms)
    return sorted(vocabulary)


def build_document_term_matrix(tfidf: Weights, vocabulary: List[str]) -> pd.DataFrame:
    """Matrice documents × termes remplie avec les poids TF-IDF (0.0 sinon)."""
    dtm = pd.DataFrame(0.0, index=tfidf.keys(), columns=vocabulary)
    for doc_id, terms in tfidf.items():
        for word, weight in terms.items():
            dtm.loc[doc_id, word] = weight
    return dtm
