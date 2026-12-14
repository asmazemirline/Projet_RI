"""Validation croisée par requêtes, évaluation et écriture des résultats."""

import logging

import numpy as np

from .. import evaluation, loader, pipeline, plots, preprocessing, queries
from ..config import DCG_CUTOFF, EVAL_CUTOFFS, TEXT_ENCODING
from . import LTR_FACTORIES
from .features import build_features, feature_model_names

logger = logging.getLogger(__name__)
FOLDS = 5


def cross_validate(factory, doc_ids, features, candidates, relevance, qids):
    """Chaque requête est classée par un modèle qui ne l'a pas vue à l'entraînement."""
    labels = {q: np.array([int(d in relevance[q]) for d in doc_ids]) for q in qids}
    shuffled = np.random.default_rng(42).permutation(qids)
    rankings, scores_by_query = {}, {}

    for test_ids in np.array_split(shuffled, FOLDS):
        train = [
            (features[q][candidates[q]], labels[q][candidates[q]])
            for q in qids
            if q not in test_ids
        ]
        model = factory().fit(train)
        for q in map(int, test_ids):
            chosen = candidates[q]
            predicted = model.predict(features[q][chosen])
            order = np.argsort(-predicted, kind="stable")
            rest = np.setdiff1d(np.arange(len(doc_ids)), chosen)
            rest_scores = features[q][rest].mean(axis=1)
            rest = rest[np.argsort(-rest_scores, kind="stable")]
            full = np.concatenate([chosen[order], rest])
            rankings[q] = [doc_ids[i] for i in full]
            last = predicted.min()
            scores_by_query[q] = list(predicted[order]) + [
                last - rank for rank in range(1, len(rest) + 1)
            ]

    return {q: rankings[q] for q in qids}, scores_by_query


def run_ltr(paths, names=None):
    preprocessing.ensure_nltk_resources()
    doc_terms = preprocessing.preprocess(loader.load_documents(paths.documents_dir))
    query_terms = preprocessing.preprocess(queries.load_queries(paths.med_qry))
    relevance = queries.load_relevance(paths.med_rel)
    qids = [q for q in query_terms if relevance.get(q)]

    names = list(names or feature_model_names())
    logger.info("Caractéristiques : %s", ", ".join(names))
    doc_ids, features, candidates = build_features(doc_terms, query_terms, names)

    runs = {}
    for column, name in enumerate(names):
        runs[name] = {
            q: [doc_ids[i] for i in np.argsort(-features[q][:, column], kind="stable")]
            for q in qids
        }

    output = paths.output_dir / "ltr"
    output.mkdir(parents=True, exist_ok=True)
    for name, factory in LTR_FACTORIES.items():
        runs[name], scores = cross_validate(
            factory, doc_ids, features, candidates, relevance, qids
        )
        with open(output / f"ranking_{name}.txt", "w", encoding=TEXT_ENCODING) as f:
            for q in qids:
                for rank, (doc_id, score) in enumerate(zip(runs[name][q], scores[q]), 1):
                    f.write(f"{q}\t{doc_id}\t{rank}\t{score:.6f}\n")

    means, curves = {}, {}
    for name, rankings in runs.items():
        per_query = evaluation.evaluate_run(rankings, relevance, EVAL_CUTOFFS, DCG_CUTOFF)
        means[name] = evaluation.mean_metrics(per_query)
        curves[name] = evaluation.mean_interpolated_curve(rankings, relevance)
        pipeline._write_per_query(output / f"per_query_{name}.csv", per_query, means[name])
        logger.info(
            "%-16s MAP %.4f | P@10 %.4f | nDCG@20 %.4f",
            name, means[name]["AP"], means[name]["P@10"], means[name]["nDCG@20"],
        )

    pipeline._write_summary(output / "summary_ltr.csv", means)
    plots.plot_interpolated_curves(
        curves,
        "Précision–Rappel interpolée : modèles seuls et Learning to Rank",
        output / "pr_curve_ltr.png",
    )
    return means
