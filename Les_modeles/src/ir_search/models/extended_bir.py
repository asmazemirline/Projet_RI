"""Modèle BIR étendu (Extended BIR), avec ou sans données de pertinence.

Le BIR classique ne regarde que la présence d'un terme. Le BIR étendu
multiplie le poids probabiliste du terme par son poids TF-IDF dans le document :

    RSV(q, d) = Σ_{t ∈ q ∩ d}  w(t, d) × c_t

- w(t, d) : poids TF-IDF du terme dans le document (calculé par weighting.py,
            le même que celui de l'indexation)
- c_t     : poids BIR classique du terme (BinaryIndependenceModel.term_weight)
            * sans pertinence : log[(N - n_t + 0.5) / (n_t + 0.5)]
            * avec pertinence : log[(r+0.5)(N-n-R+r+0.5) / ((n-r+0.5)(R-r+0.5))]
"""

from typing import Dict, List, Optional, Set, Tuple

from .. import weighting
from ..preprocessing import Tokens
from .bir import BinaryIndependenceModel


class ExtendedBIR(BinaryIndependenceModel):
    def __init__(
        self,
        doc_terms: Dict[int, Tokens],
        relevance: Optional[Dict[int, Set[int]]] = None,
        use_relevance: bool = False,
    ) -> None:
        # Index binaire + gestion de la pertinence : repris tel quel du BIR classique
        super().__init__(doc_terms, relevance, use_relevance)

        # Poids TF-IDF w(t, d), calculés exactement comme à l'indexation
        term_counts = weighting.compute_term_counts(doc_terms)
        tf = weighting.compute_tf(term_counts)
        df = weighting.compute_document_frequency(doc_terms)
        idf = weighting.compute_idf(df, total_docs=len(doc_terms))
        self.weights: Dict[int, Dict[str, float]] = weighting.compute_tfidf(tf, idf)

    def score(self, query_terms: Tokens, doc_id: int, query_id: Optional[int] = None) -> float:
        """RSV d'un document : Σ w(t, d) × c_t sur les termes communs avec la requête."""
        relevant = self._relevant_docs(query_id)
        doc_weights = self.weights.get(doc_id, {})
        return sum(
            doc_weights.get(term, 0.0) * self.term_weight(term, relevant)
            for term in set(query_terms)
        )

    def rank(
        self, query_terms: Tokens, query_id: Optional[int] = None
    ) -> List[Tuple[int, float]]:
        """Tous les documents triés par score décroissant (égalités : id croissant)."""
        relevant = self._relevant_docs(query_id)
        scores: Dict[int, float] = {doc_id: 0.0 for doc_id in self.doc_ids}
        for term in set(query_terms):
            docs_with_term = self.postings.get(term)
            if not docs_with_term:
                continue
            c_t = self.term_weight(term, relevant)
            for doc_id in docs_with_term:
                scores[doc_id] += self.weights[doc_id][term] * c_t
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
