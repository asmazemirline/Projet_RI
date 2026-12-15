"""BM25 : RSV = Σ_{t ∈ q} log[(N-n+0.5)/(n+0.5)] · (k1+1)·tf / (k1·((1-b)+b·dl/avdl) + tf)"""

import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from ..preprocessing import Tokens


class BM25:
    def __init__(self, doc_terms: Dict[int, Tokens], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.doc_lengths: Dict[int, int] = {d: len(t) for d, t in doc_terms.items()}
        self.n_docs = len(doc_terms)
        self.avdl = sum(self.doc_lengths.values()) / self.n_docs if self.n_docs else 0.0
        self.postings: Dict[str, Dict[int, int]] = defaultdict(dict)
        for doc_id, terms in doc_terms.items():
            for term, tf in Counter(terms).items():
                self.postings[term][doc_id] = tf
        self.idf: Dict[str, float] = {
            t: math.log((self.n_docs - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self.postings.items()
        }

    def _tf_part(self, tf: int, doc_id: int) -> float:
        dl = self.doc_lengths[doc_id]
        norm = (1 - self.b) + self.b * dl / self.avdl if self.avdl else 1.0
        return (self.k1 + 1) * tf / (self.k1 * norm + tf)

    def score(self, query_terms: Tokens, doc_id: int, query_id: Optional[int] = None) -> float:
        return sum(
            self.idf[t] * self._tf_part(self.postings[t][doc_id], doc_id)
            for t in set(query_terms)
            if doc_id in self.postings.get(t, ())
        )

    def rank(self, query_terms: Tokens, query_id: Optional[int] = None) -> List[Tuple[int, float]]:
        scores = dict.fromkeys(self.doc_lengths, 0.0)
        for t in set(query_terms):
            post = self.postings.get(t)
            if not post:
                continue
            idf = self.idf[t]
            for doc_id, tf in post.items():
                scores[doc_id] += idf * self._tf_part(tf, doc_id)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))