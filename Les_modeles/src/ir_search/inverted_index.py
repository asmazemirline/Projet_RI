"""Construction et sérialisation de l'index inversé."""

from pathlib import Path
from typing import Dict, List, TypedDict

from .config import TEXT_ENCODING
from .weighting import TermCounts, Weights


class Posting(TypedDict):
    doc_id: int
    freq: int
    weight: float


InvertedIndex = Dict[str, List[Posting]]


def build_inverted_index(term_counts: TermCounts, tfidf: Weights) -> InvertedIndex:
    """Associe à chaque terme la liste de ses postings (doc, freq brute, poids TF-IDF).

    Le poids est le même que celui de `compute_tfidf` (tf × idf).
    """
    inverted_index: InvertedIndex = {}
    for doc_id, freq_dist in term_counts.items():
        for word, freq in freq_dist.items():
            inverted_index.setdefault(word, []).append(
                {"doc_id": doc_id, "freq": freq, "weight": tfidf[doc_id][word]}
            )
    return inverted_index


def write_inverted_index(inverted_index: InvertedIndex, path: Path) -> None:
    """Écrit l'index au format TSV : terme, doc_id, freq, poids (6 décimales)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding=TEXT_ENCODING) as f:
        for word, postings in sorted(inverted_index.items()):
            for posting in postings:
                f.write(
                    f"{word}\t{posting['doc_id']}\t"
                    f"{posting['freq']}\t"
                    f"{posting['weight']:.6f}\n"
                )
