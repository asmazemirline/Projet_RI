"""Vector Space Model with TF-IDF weights and cosine similarity."""

import math
from typing import Dict, List, Optional, Tuple

from ..preprocessing import Tokens
from ..weighting import (
    compute_document_frequency,
    compute_idf,
    compute_term_counts,
    compute_tf,
    compute_tfidf,
)


class VectorSpaceModel:
    """Rank documents by cosine similarity between TF-IDF vectors."""

    def __init__(self, doc_terms: Dict[int, Tokens]) -> None:
        self.doc_ids = sorted(doc_terms)
        counts = compute_term_counts(doc_terms)
        idf = compute_idf(compute_document_frequency(doc_terms), len(doc_terms))
        self.idf = idf
        self.doc_weights = compute_tfidf(compute_tf(counts), idf)
        self.doc_norms = {
            doc_id: math.sqrt(sum(weight * weight for weight in weights.values()))
            for doc_id, weights in self.doc_weights.items()
        }

    def score(self, query_terms: Tokens, doc_id: int) -> float:
        query_counts: Dict[str, int] = {}
        for term in query_terms:
            query_counts[term] = query_counts.get(term, 0) + 1
        # Apply the same normalized TF and collection IDF used for documents.
        max_freq = max(query_counts.values(), default=0)
        if not max_freq:
            return 0.0
        query_weights = {
            term: (freq / max_freq) * self.idf[term]
            for term, freq in query_counts.items()
            if term in self.idf
        }
        query_norm = math.sqrt(sum(weight * weight for weight in query_weights.values()))
        doc_norm = self.doc_norms[doc_id]
        if query_norm == 0.0 or doc_norm == 0.0:
            return 0.0
        dot = sum(weight * self.doc_weights[doc_id].get(term, 0.0)
                  for term, weight in query_weights.items())
        return dot / (query_norm * doc_norm)

    def rank(self, query_terms: Tokens, query_id: Optional[int] = None) -> List[Tuple[int, float]]:
        scores = [(doc_id, self.score(query_terms, doc_id)) for doc_id in self.doc_ids]
        return sorted(scores, key=lambda item: (-item[1], item[0]))
