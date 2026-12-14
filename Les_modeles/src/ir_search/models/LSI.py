
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..preprocessing import Tokens
from ..weighting import (
    Weights,
    compute_document_frequency,
    compute_idf,
    compute_term_counts,
    compute_tf,
    compute_tfidf,
)

_EPSILON = 1e-12
SIMILARITIES = ("course", "cosine")


class LatentSemanticIndexing:
    def __init__(
        self,
        doc_terms: Dict[int, Tokens],
        k: int = 100,
        similarity: str = "course",
        weights: Optional[Weights] = None,
    ) -> None:
        """`weights` ({doc_id: {terme: poids}}) permet de fournir directement la
        matrice W (tests, exemple du cours). Par défaut : TF-IDF du projet."""
        if k < 1:
            raise ValueError("k doit être >= 1")
        if similarity not in SIMILARITIES:
            raise ValueError(f"similarity doit être dans {SIMILARITIES}")
        self.similarity = similarity
        self.doc_ids: List[int] = sorted(doc_terms)
        self.n_docs: int = len(self.doc_ids)

        # --- pondération (TF-IDF du projet par défaut) -----------------------
        if weights is None:
            term_counts = compute_term_counts(doc_terms)
            tf = compute_tf(term_counts)
            idf = compute_idf(compute_document_frequency(doc_terms), self.n_docs)
            weights = compute_tfidf(tf, idf)

        # --- matrice W : termes × documents ----------------------------------
        self.vocabulary: List[str] = sorted({t for w in weights.values() for t in w})
        self.term_index: Dict[str, int] = {t: i for i, t in enumerate(self.vocabulary)}
        w_matrix = np.zeros((len(self.vocabulary), self.n_docs), dtype=np.float64)
        for col, doc_id in enumerate(self.doc_ids):
            for term, weight in weights[doc_id].items():
                w_matrix[self.term_index[term], col] = weight

        # --- SVD puis réduction à k dimensions -------------------------------
        t_full, s_full, d_full = np.linalg.svd(w_matrix, full_matrices=False)
        self.k: int = min(k, len(s_full))
        self.t_k: np.ndarray = t_full[:, : self.k]  # termes × k
        self.s_k: np.ndarray = s_full[: self.k]  # k
        self.d_k: np.ndarray = d_full[: self.k]  # k × documents

    # ------------------------------------------------------------------
    def query_vector(self, query_terms: Tokens) -> np.ndarray:
        """Vecteur Q binaire sur le vocabulaire (1 si le terme est dans la requête)."""
        vector = np.zeros(len(self.vocabulary), dtype=np.float64)
        for term in set(query_terms):
            index = self.term_index.get(term)
            if index is not None:
                vector[index] = 1.0
        return vector

    def project_query(self, query_terms: Tokens) -> np.ndarray:
        """Q_new = Qᵀ · T_k · S_k⁻¹ (vecteur de dimension k)."""
        q = self.query_vector(query_terms)
        keep = self.s_k > _EPSILON  # évite la division par une valeur singulière nulle
        q_new = np.zeros(self.k, dtype=np.float64)
        q_new[keep] = (q @ self.t_k)[keep] / self.s_k[keep]
        return q_new

    def scores(self, query_terms: Tokens) -> np.ndarray:
        """Score de chaque document (dans l'ordre de `self.doc_ids`)."""
        q_new = self.project_query(query_terms)
        if self.similarity == "course":
            return (q_new * self.s_k**2) @ self.d_k  # sim = Q_new · S² · D
        a = q_new * self.s_k  # Q_new · S
        b = self.d_k * self.s_k[:, None]  # S · D
        denom = np.linalg.norm(a) * np.linalg.norm(b, axis=0)
        safe = np.where(denom < _EPSILON, 1.0, denom)
        return np.where(denom < _EPSILON, 0.0, (a @ b) / safe)

    def score(self, query_terms: Tokens, doc_id: int) -> float:
        return float(self.scores(query_terms)[self.doc_ids.index(doc_id)])

    def rank(
        self, query_terms: Tokens, query_id: Optional[int] = None
    ) -> List[Tuple[int, float]]:
        """Tous les documents triés par score décroissant (égalités : id croissant).

        `query_id` n'est pas utilisé ici ; il fait partie de l'interface commune
        des modèles.
        """
        ranked = zip(self.doc_ids, self.scores(query_terms).tolist())
        return sorted(ranked, key=lambda item: (-item[1], item[0]))
