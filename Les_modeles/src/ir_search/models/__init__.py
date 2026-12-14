"""Modèles de recherche et registre des modèles évaluables.

Pour ajouter un modèle (VSM, LSI, BIR, BM25, ...) :

1. Écrire une classe avec une méthode
       rank(query_terms, query_id=None) -> [(doc_id, score), ...]
   triée par score décroissant, couvrant tous les documents.
2. L'enregistrer dans MODEL_FACTORIES ci-dessous avec une fonction
       factory(doc_terms, relevance) -> modèle
   (`relevance` = {qid: {docs pertinents}} de MED.REL, utile aux modèles
   « avec données de pertinence »).

Il devient alors disponible avec `python main.py evaluate --models <nom>`.
"""

from typing import Callable, Dict, Protocol, Set

from ..config import JM_LAMBDA
from ..preprocessing import Tokens
from .bir import BinaryIndependenceModel
from .language_model import JelinekMercerLM
from .Laplace import LaplaceLM
from .LSI import LatentSemanticIndexing

class RetrievalModel(Protocol):
    def rank(self, query_terms: Tokens, query_id: int | None = None): ...


ModelFactory = Callable[[Dict[int, Tokens], Dict[int, Set[int]]], RetrievalModel]

MODEL_FACTORIES: Dict[str, ModelFactory] = {
    "lm_jm": lambda doc_terms, relevance: JelinekMercerLM(doc_terms, lambda_=JM_LAMBDA),
    "bir_classic": lambda doc_terms, relevance: BinaryIndependenceModel(doc_terms),
    "bir_classic_rel": lambda doc_terms, relevance: BinaryIndependenceModel(
        doc_terms, relevance, use_relevance=True
    ),

    "lsi": lambda doc_terms, relevance: LatentSemanticIndexing(doc_terms, k=100),
    "lm_laplace": lambda doc_terms, relevance: LaplaceLM(doc_terms),
}

__all__ = ["BinaryIndependenceModel", "JelinekMercerLM", "MODEL_FACTORIES", "RetrievalModel"]
