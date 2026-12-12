"""Étape 3 : pondération des termes (TF, IDF, TF-IDF)."""

import math
from collections import Counter
from typing import Dict

import nltk

from .preprocessing import Tokens

TermCounts = Dict[int, nltk.FreqDist]
Weights = Dict[int, Dict[str, float]]


def compute_term_counts(doc_terms: Dict[int, Tokens]) -> TermCounts:
    """Fréquence brute de chaque terme dans chaque document."""
    return {doc_id: nltk.FreqDist(terms) for doc_id, terms in doc_terms.items()}


def compute_tf(term_counts: TermCounts) -> Weights:
    """TF normalisé par la fréquence maximale du document : freq / max_freq."""
    termfrequencies: Weights = {}
    for doc_id, freq_dist in term_counts.items():
        max_freq = max(freq_dist.values())
        termfrequencies[doc_id] = {
            word: freq / max_freq for word, freq in freq_dist.items()
        }
    return termfrequencies


def compute_document_frequency(doc_terms: Dict[int, Tokens]) -> Counter:
    """Nombre de documents dans lesquels chaque terme apparaît."""
    document_frequency: Counter = Counter()
    for terms in doc_terms.values():
        for word in set(terms):
            document_frequency[word] += 1
    return document_frequency


def compute_idf(document_frequency: Counter, total_docs: int) -> Dict[str, float]:
    """IDF = log10(N / (df + 1))."""
    return {
        word: math.log10(total_docs / (doc_apparaitre + 1))
        for word, doc_apparaitre in document_frequency.items()
    }


def compute_tfidf(termfrequencies: Weights, idf: Dict[str, float]) -> Weights:
    """TF-IDF = TF × IDF pour chaque (document, terme)."""
    return {
        doc_id: {word: tf * idf[word] for word, tf in tf_dist.items()}
        for doc_id, tf_dist in termfrequencies.items()
    }
