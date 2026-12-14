
import math
from collections import Counter
from typing import Dict, List, Optional, Tuple

from ..preprocessing import Tokens

VOCABULARIES = ("collection", "document")


class LaplaceLM:
    def __init__(self, doc_terms: Dict[int, Tokens], vocabulary: str = "collection") -> None:
        if vocabulary not in VOCABULARIES:
            raise ValueError(f"vocabulary doit être dans {VOCABULARIES}")
        self.vocabulary_mode = vocabulary
        self.doc_counts: Dict[int, Counter] = {
            doc_id: Counter(terms) for doc_id, terms in doc_terms.items()
        }
        self.doc_lengths: Dict[int, int] = {
            doc_id: len(terms) for doc_id, terms in doc_terms.items()
        }
        self.collection_vocabulary = set()
        for counts in self.doc_counts.values():
            self.collection_vocabulary.update(counts)
        self.vocabulary_size: int = len(self.collection_vocabulary)  # |V| de la collection

    def _vocabulary_size(self, doc_id: int) -> int:
        if self.vocabulary_mode == "collection":
            return self.vocabulary_size
        return len(self.doc_counts[doc_id])  # |V_d| : termes distincts du document

    def term_probability(self, term: str, doc_id: int) -> float:
        """P(term | document) lissée par Add-1 (Laplace)."""
        denominator = self.doc_lengths[doc_id] + self._vocabulary_size(doc_id)
        return (self.doc_counts[doc_id][term] + 1) / denominator

    def score(self, query_terms: Tokens, doc_id: int) -> float:
        """Log-vraisemblance de la requête pour un document."""
        skip_unknown = self.vocabulary_mode == "collection"
        return sum(
            math.log(self.term_probability(term, doc_id))
            for term in query_terms
            if not skip_unknown or term in self.collection_vocabulary
        )

    def rank(
        self, query_terms: Tokens, query_id: Optional[int] = None
    ) -> List[Tuple[int, float]]:
        """Tous les documents triés par score décroissant (égalités : id croissant).

        `query_id` n'est pas utilisé ici ; il fait partie de l'interface commune
        des modèles.
        """
        scores = [(doc_id, self.score(query_terms, doc_id)) for doc_id in self.doc_counts]
        return sorted(scores, key=lambda item: (-item[1], item[0]))
