"""Métriques d'évaluation d'un classement (une requête à la fois).

Toutes les fonctions prennent un classement `ranked` (liste d'identifiants de
documents, du mieux classé au moins bien classé) et l'ensemble `relevant` des
documents pertinents (jugements MED.REL, pertinence binaire).
"""

import math
from typing import Dict, List, Sequence, Set, Tuple

RECALL_LEVELS: Tuple[float, ...] = tuple(i / 10 for i in range(11))  # 0.0, 0.1 ... 1.0


# --------------------------------------------------------------------------
# Précision / Rappel / F1
# --------------------------------------------------------------------------
def precision_at_k(ranked: Sequence[int], relevant: Set[int], k: int) -> float:
    return sum(1 for doc in ranked[:k] if doc in relevant) / k


def recall_at_k(ranked: Sequence[int], relevant: Set[int], k: int) -> float:
    return sum(1 for doc in ranked[:k] if doc in relevant) / len(relevant)


def f1_score(precision: float, recall: float) -> float:
    """Moyenne harmonique de la précision et du rappel (0 si les deux sont nuls)."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def f1_at_k(ranked: Sequence[int], relevant: Set[int], k: int) -> float:
    return f1_score(precision_at_k(ranked, relevant, k), recall_at_k(ranked, relevant, k))


# --------------------------------------------------------------------------
# Courbes Précision–Rappel
# --------------------------------------------------------------------------
def precision_recall_points(
    ranked: Sequence[int], relevant: Set[int]
) -> List[Tuple[float, float]]:
    """Points (rappel, précision) à chaque rang, jusqu'au rappel complet (1.0).

    Au-delà, le rappel ne change plus et la précision ne fait que décroître :
    ces points n'apportent rien à la courbe (ni à la précision interpolée).
    """
    points, hits = [], 0
    for rank, doc in enumerate(ranked, start=1):
        if doc in relevant:
            hits += 1
        points.append((hits / len(relevant), hits / rank))
        if hits == len(relevant):
            break
    return points


def interpolated_precision(
    ranked: Sequence[int],
    relevant: Set[int],
    levels: Sequence[float] = RECALL_LEVELS,
) -> List[float]:
    """Précision interpolée aux niveaux de rappel donnés (11 points standard).

    p_interp(r) = max { précision(i) : rappel(i) >= r }
    """
    points = precision_recall_points(ranked, relevant)
    values = []
    for level in levels:
        candidates = [p for r, p in points if r >= level]
        values.append(max(candidates) if candidates else 0.0)
    return values


# --------------------------------------------------------------------------
# AP / MAP
# --------------------------------------------------------------------------
def average_precision(ranked: Sequence[int], relevant: Set[int]) -> float:
    """Moyenne des précisions aux rangs où un document pertinent est retrouvé."""
    hits, precision_sum = 0, 0.0
    for rank, doc in enumerate(ranked, start=1):
        if doc in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant)


def interpolated_average_precision(ranked: Sequence[int], relevant: Set[int]) -> float:
    """Moyenne des 11 précisions interpolées (base de l'« interpolated MAP »)."""
    values = interpolated_precision(ranked, relevant)
    return sum(values) / len(values)


# --------------------------------------------------------------------------
# Autres métriques
# --------------------------------------------------------------------------
def r_precision(ranked: Sequence[int], relevant: Set[int]) -> float:
    """Précision au rang R, R = nombre de documents pertinents de la requête."""
    return precision_at_k(ranked, relevant, len(relevant))


def reciprocal_rank(ranked: Sequence[int], relevant: Set[int]) -> float:
    """1 / rang du premier document pertinent (0 s'il n'y en a pas)."""
    for rank, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def dcg_at_k(ranked: Sequence[int], relevant: Set[int], k: int) -> float:
    """DCG@k, gain binaire : Σ rel_i / log2(i + 1)."""
    return sum(
        1.0 / math.log2(rank + 1)
        for rank, doc in enumerate(ranked[:k], start=1)
        if doc in relevant
    )


def ndcg_at_k(ranked: Sequence[int], relevant: Set[int], k: int) -> float:
    """DCG@k normalisé par le DCG@k idéal (tous les pertinents en tête)."""
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg_at_k(ranked, relevant, k) / ideal if ideal else 0.0


# --------------------------------------------------------------------------
# Évaluation complète
# --------------------------------------------------------------------------
def evaluate_query(
    ranked: Sequence[int],
    relevant: Set[int],
    cutoffs: Sequence[int] = (5, 10, 20),
    dcg_cutoff: int = 20,
) -> Dict[str, float]:
    """Toutes les métriques scalaires pour une requête."""
    metrics: Dict[str, float] = {}
    for k in cutoffs:
        p, r = precision_at_k(ranked, relevant, k), recall_at_k(ranked, relevant, k)
        metrics[f"P@{k}"] = p
        metrics[f"R@{k}"] = r
        metrics[f"F1@{k}"] = f1_score(p, r)
    metrics["AP"] = average_precision(ranked, relevant)
    metrics["iAP"] = interpolated_average_precision(ranked, relevant)
    metrics["R-Prec"] = r_precision(ranked, relevant)
    metrics["RR"] = reciprocal_rank(ranked, relevant)
    metrics[f"DCG@{dcg_cutoff}"] = dcg_at_k(ranked, relevant, dcg_cutoff)
    metrics[f"nDCG@{dcg_cutoff}"] = ndcg_at_k(ranked, relevant, dcg_cutoff)
    return metrics


def evaluate_run(
    rankings: Dict[int, List[int]],
    relevance: Dict[int, Set[int]],
    cutoffs: Sequence[int] = (5, 10, 20),
    dcg_cutoff: int = 20,
) -> Dict[int, Dict[str, float]]:
    """Métriques par requête (les requêtes sans jugement sont ignorées)."""
    return {
        qid: evaluate_query(ranked, relevance[qid], cutoffs, dcg_cutoff)
        for qid, ranked in rankings.items()
        if relevance.get(qid)
    }


def mean_metrics(per_query: Dict[int, Dict[str, float]]) -> Dict[str, float]:
    """Moyenne de chaque métrique sur les requêtes.

    Moyennes : AP → MAP, iAP → interpolated MAP, RR → MRR.
    """
    names = next(iter(per_query.values())).keys()
    return {
        name: sum(m[name] for m in per_query.values()) / len(per_query)
        for name in names
    }


def mean_interpolated_curve(
    rankings: Dict[int, List[int]], relevance: Dict[int, Set[int]]
) -> List[float]:
    """Courbe précision–rappel interpolée moyenne (11 points) sur les requêtes."""
    curves = [
        interpolated_precision(ranked, relevance[qid])
        for qid, ranked in rankings.items()
        if relevance.get(qid)
    ]
    return [sum(values) / len(curves) for values in zip(*curves)]


def gain_percent(value: float, baseline: float) -> float:
    """Gain relatif (%) d'un modèle par rapport au modèle de référence."""
    return (value - baseline) / baseline * 100 if baseline else float("nan")
