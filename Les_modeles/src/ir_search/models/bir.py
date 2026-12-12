"""Modèle probabiliste d'indépendance binaire (BIR) classique.

Hypothèses du BIR : documents et requêtes sont BINAIRES (un terme est présent
ou absent, sa fréquence ne compte pas) et les termes sont indépendants.

    RSV(q, d) = Σ_{t ∈ q ∩ d}  c_t
    c_t       = log [ p_t (1 - q_t) / ( q_t (1 - p_t) ) ]

- p_t = P(t présent | document pertinent)
- q_t = P(t présent | document NON pertinent)

Notations : N = nombre de documents, n_t = nombre de documents contenant t,
R = nombre de documents pertinents pour la requête (MED.REL),
r_t = nombre de documents pertinents contenant t.

Formule du cours (Chap. 6 « Modèles probabilistes », section BIR, estimation avec
lissage +0.5) :

    RSV(q, d) = Σ_{t ∈ q∩d} log [ (r + 0.5) / (R - r + 0.5)
                                  ÷ (n - r + 0.5) / (N - n - R + r + 0.5) ]

C'est exactement p_t(1 - q_t) / (q_t(1 - p_t)) avec les estimateurs ci-dessous.

AVEC données de pertinence (estimation lissée +0.5) :

    p_t = (r_t + 0.5) / (R + 1)
    q_t = (n_t - r_t + 0.5) / (N - R + 1)

SANS données de pertinence on n'a pas d'information sur R : on prend R = r_t = 0,
ce qui donne p_t = 0.5 et q_t = (n_t + 0.5) / (N + 1), d'où

    c_t = log [ (N - n_t + 0.5) / (n_t + 0.5) ]          (type « IDF »)

Les deux variantes partagent donc exactement la même formule : seule change
l'information de pertinence fournie (R et r_t).

Remarque : MED.REL sert aussi à l'évaluation. La variante « avec pertinence »
a donc vu les réponses attendues : ses scores sont optimistes (borne haute).
"""

import math
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from ..preprocessing import Tokens


class BinaryIndependenceModel:
    def __init__(
        self,
        doc_terms: Dict[int, Tokens],
        relevance: Optional[Dict[int, Set[int]]] = None,
        use_relevance: bool = False,
    ) -> None:
        if use_relevance and relevance is None:
            raise ValueError("use_relevance=True demande les jugements de MED.REL")
        self.use_relevance = use_relevance
        self.relevance: Dict[int, Set[int]] = relevance or {}
        self.doc_ids: List[int] = sorted(doc_terms)
        self.n_docs: int = len(self.doc_ids)

        # Index inversé BINAIRE : terme -> {documents qui le contiennent}
        self.postings: Dict[str, Set[int]] = defaultdict(set)
        for doc_id, terms in doc_terms.items():
            for term in set(terms):
                self.postings[term].add(doc_id)

    # ------------------------------------------------------------------
    def _relevant_docs(self, query_id: Optional[int]) -> Set[int]:
        """Documents pertinents connus pour la requête (vide si variante sans
        pertinence, ou si la requête n'a pas de jugement, ex. requête libre)."""
        if not self.use_relevance or query_id is None:
            return set()
        return self.relevance.get(query_id, set())

    def term_weight(self, term: str, relevant: Optional[Set[int]] = None) -> float:
        """Poids c_t d'un terme (0 si le terme n'apparaît dans aucun document)."""
        docs_with_term = self.postings.get(term)
        if not docs_with_term:
            return 0.0
        relevant = relevant or set()
        n_t = len(docs_with_term)
        big_r = len(relevant)
        r_t = len(relevant & docs_with_term)
        p_t = (r_t + 0.5) / (big_r + 1)
        q_t = (n_t - r_t + 0.5) / (self.n_docs - big_r + 1)
        return math.log(p_t * (1 - q_t) / (q_t * (1 - p_t)))

    def score(self, query_terms: Tokens, doc_id: int, query_id: Optional[int] = None) -> float:
        """RSV d'un document : somme des poids des termes communs avec la requête."""
        relevant = self._relevant_docs(query_id)
        return sum(
            self.term_weight(term, relevant)
            for term in set(query_terms)  # requête binaire
            if doc_id in self.postings.get(term, ())
        )

    def rank(
        self, query_terms: Tokens, query_id: Optional[int] = None
    ) -> List[Tuple[int, float]]:
        """Tous les documents triés par score décroissant (égalités : id croissant)."""
        relevant = self._relevant_docs(query_id)
        scores: Dict[int, float] = {doc_id: 0.0 for doc_id in self.doc_ids}
        for term in set(query_terms):  # requête binaire
            docs_with_term = self.postings.get(term)
            if not docs_with_term:
                continue
            weight = self.term_weight(term, relevant)
            for doc_id in docs_with_term:
                scores[doc_id] += weight
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))