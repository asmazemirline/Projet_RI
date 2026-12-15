"""Modèle de langue MLE : RSV(q, d) = Π_{w ∈ q} tf(w, d) / |d|  (sans lissage)."""

from collections import Counter
from typing import Dict, List, Optional, Tuple

from ..preprocessing import Tokens


class MLELanguageModel:
    def __init__(self, doc_terms: Dict[int, Tokens]) -> None:
        self.doc_counts: Dict[int, Counter] = {d: Counter(t) for d, t in doc_terms.items()}
        self.doc_lengths: Dict[int, int] = {d: len(t) for d, t in doc_terms.items()}

    def score(self, query_terms: Tokens, doc_id: int, query_id: Optional[int] = None) -> float:
        length = self.doc_lengths[doc_id]
        if not length:
            return 0.0
        counts = self.doc_counts[doc_id]
        prob = 1.0
        for term in query_terms:  # multiplicité conservée
            tf = counts[term]
            if not tf:
                return 0.0
            prob *= tf / length
        return prob

    def rank(self, query_terms: Tokens, query_id: Optional[int] = None) -> List[Tuple[int, float]]:
        scores = [(d, self.score(query_terms, d)) for d in self.doc_counts]
        return sorted(scores, key=lambda x: (-x[1], x[0]))