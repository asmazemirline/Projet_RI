"""Query likelihood language model with Dirichlet prior smoothing."""

import math
from collections import Counter
from typing import Dict, List, Optional, Tuple

from ..preprocessing import Tokens


class DirichletLM:
    """Score queries with log P(q|d), smoothed using collection probabilities.

    P(w|d) = (tf(w,d) + mu * P(w|collection)) / (|d| + mu)
    """

    def __init__(self, doc_terms: Dict[int, Tokens], mu: Optional[float] = None) -> None:
        self.doc_ids = sorted(doc_terms)
        self.doc_counts = {doc_id: Counter(terms) for doc_id, terms in doc_terms.items()}
        self.doc_lengths = {doc_id: len(terms) for doc_id, terms in doc_terms.items()}
        self.average_document_length = (
            sum(self.doc_lengths.values()) / len(self.doc_lengths)
            if self.doc_lengths
            else 0.0
        )
        # Default follows the lab's parameter rule: mu ≈ 0.3 * N_avg.
        mu = 0.3 * self.average_document_length if mu is None else mu
        if mu <= 0:
            raise ValueError(
                "mu doit être strictement positif; vérifiez que les documents "
                "prétraités ne sont pas tous vides"
            )
        self.mu = mu
        self.collection_counts: Counter = Counter()
        for counts in self.doc_counts.values():
            self.collection_counts.update(counts)
        self.collection_size = sum(self.doc_lengths.values())

    def score(self, query_terms: Tokens, doc_id: int) -> float:
        if not self.collection_size:
            return 0.0
        length = self.doc_lengths[doc_id]
        denominator = length + self.mu
        score = 0.0
        for term, query_frequency in Counter(query_terms).items():
            collection_frequency = self.collection_counts[term]
            if collection_frequency == 0:
                continue
            probability = (self.doc_counts[doc_id][term] + self.mu * collection_frequency / self.collection_size) / denominator
            score += query_frequency * math.log(probability)
        return score

    def rank(self, query_terms: Tokens, query_id: Optional[int] = None) -> List[Tuple[int, float]]:
        scores = [(doc_id, self.score(query_terms, doc_id)) for doc_id in self.doc_ids]
        return sorted(scores, key=lambda item: (-item[1], item[0]))
