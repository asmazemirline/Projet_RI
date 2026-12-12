"""Modèle de langue avec lissage de Jelinek-Mercer.

    P_JM(w | d) = λ · P_MLE(w | Md)  +  (1 - λ) · P_MLE(w | Mc)
                = λ · tf(w, d) / |d|  +  (1 - λ) · cf(w) / |C|

    RSV(q, d)   = Π_{w ∈ q} P_JM(w | d)
    score(q, d) = Σ_{w ∈ q} log P_JM(w | d)       (log du RSV : même classement)

Formule du cours (Chapitre 9, diapositive 25) : λ pondère le modèle du
DOCUMENT et (1 - λ) le modèle de la COLLECTION.

- tf(w, d) : fréquence du terme dans le document, |d| sa longueur
- cf(w)    : fréquence du terme dans toute la collection, |C| sa taille totale
- λ        : poids du modèle du document (0.2 par défaut)

Les termes de la requête sont comptés avec leur multiplicité. Les termes
absents de toute la collection (cf = 0) sont ignorés : leur probabilité est
nulle pour tous les documents, ils ne changent donc pas le classement.
"""

import math
from collections import Counter
from typing import Dict, List, Optional, Tuple

from ..preprocessing import Tokens


class JelinekMercerLM:
    def __init__(self, doc_terms: Dict[int, Tokens], lambda_: float = 0.2) -> None:
        if not 0.0 < lambda_ < 1.0:
            raise ValueError("lambda_ doit être dans ]0, 1[")
        self.lambda_ = lambda_
        self.doc_counts: Dict[int, Counter] = {
            doc_id: Counter(terms) for doc_id, terms in doc_terms.items()
        }
        self.doc_lengths: Dict[int, int] = {
            doc_id: len(terms) for doc_id, terms in doc_terms.items()
        }
        self.collection_counts: Counter = Counter()
        for counts in self.doc_counts.values():
            self.collection_counts.update(counts)
        self.collection_size: int = sum(self.doc_lengths.values())

    def term_probability(self, term: str, doc_id: int) -> float:
        """P(term | document) lissée par Jelinek-Mercer."""
        doc_len = self.doc_lengths[doc_id]
        p_doc = self.doc_counts[doc_id][term] / doc_len if doc_len else 0.0
        p_coll = self.collection_counts[term] / self.collection_size
        return self.lambda_ * p_doc + (1 - self.lambda_) * p_coll

    def score(self, query_terms: Tokens, doc_id: int) -> float:
        """Log-vraisemblance de la requête pour un document."""
        return sum(
            math.log(self.term_probability(term, doc_id))
            for term in query_terms
            if self.collection_counts[term] > 0
        )

    def rank(
        self, query_terms: Tokens, query_id: Optional[int] = None
    ) -> List[Tuple[int, float]]:
        """Tous les documents triés par score décroissant (égalités : id croissant).

        `query_id` n'est pas utilisé ici ; il fait partie de l'interface commune
        des modèles (certains modèles, comme BIR avec pertinence, en ont besoin).
        """
        scores = [(doc_id, self.score(query_terms, doc_id)) for doc_id in self.doc_counts]
        return sorted(scores, key=lambda item: (-item[1], item[0]))
