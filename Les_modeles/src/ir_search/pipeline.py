"""Orchestration des étapes du pipeline."""

import logging

import csv
from typing import Dict, List, Optional, Sequence

from . import evaluation, extraction, loader, plots, preprocessing, queries, weighting
from .config import DCG_CUTOFF, EVAL_CUTOFFS, GAIN_METRIC, GAIN_QUERIES, TEXT_ENCODING, Paths
from .models import MODEL_FACTORIES
from .inverted_index import build_inverted_index, write_inverted_index
from .matrix import build_document_term_matrix, build_vocabulary

logger = logging.getLogger(__name__)


def run_extraction(paths: Paths) -> None:
    """Archive MED → fichiers `documents/doc_<id>.txt`."""
    extraction.extract_archive(paths.archive, paths.extracted_dir)
    raw_text = extraction.read_med_file(paths.med_all)
    documents = extraction.parse_documents(raw_text)
    logger.info("Nombre de documents : %d", len(documents))
    extraction.save_documents(documents, paths.documents_dir)


def run_indexing(paths: Paths) -> None:
    """Documents → matrice document-terme + index inversé."""
    preprocessing.ensure_nltk_resources()

    documents = loader.load_documents(paths.documents_dir)
    doc_porter = preprocessing.preprocess(documents)

    term_counts = weighting.compute_term_counts(doc_porter)
    termfrequencies = weighting.compute_tf(term_counts)
    document_frequency = weighting.compute_document_frequency(doc_porter)
    idf = weighting.compute_idf(document_frequency, total_docs=len(documents))
    tfidf = weighting.compute_tfidf(termfrequencies, idf)

    vocabulary = build_vocabulary(doc_porter)
    logger.info("Taille du vocabulaire : %d", len(vocabulary))
    dtm = build_document_term_matrix(tfidf, vocabulary)

    paths.output_dir.mkdir(parents=True, exist_ok=True)
    dtm.to_csv(paths.dtm_csv, index=True)
    logger.info("Matrice document-terme écrite : %s", paths.dtm_csv)

    inverted_index = build_inverted_index(term_counts, tfidf)
    write_inverted_index(inverted_index, paths.inverted_index)
    logger.info("Index inversé écrit : %s", paths.inverted_index)


def run_evaluation(
    paths: Paths,
    model_names: Optional[Sequence[str]] = None,
    baseline: Optional[str] = None,
    pr_query: int = 1,
) -> Dict[str, Dict[str, float]]:
    """Classe les requêtes MED avec chaque modèle, calcule les métriques,
    les courbes Précision–Rappel et le gain (%) par rapport au modèle de référence.
    """
    model_names = list(model_names or MODEL_FACTORIES)
    unknown = [m for m in model_names if m not in MODEL_FACTORIES]
    if unknown:
        raise ValueError(f"Modèle(s) inconnu(s) : {unknown} (disponibles : {list(MODEL_FACTORIES)})")
    baseline = baseline or model_names[0]
    if baseline not in model_names:
        raise ValueError(f"Le modèle de référence '{baseline}' doit faire partie de --models")

    preprocessing.ensure_nltk_resources()

    # Mêmes prétraitements pour les documents et les requêtes
    doc_terms = preprocessing.preprocess(loader.load_documents(paths.documents_dir))
    query_terms = preprocessing.preprocess(queries.load_queries(paths.med_qry))
    relevance = queries.load_relevance(paths.med_rel)

    paths.evaluation_dir.mkdir(parents=True, exist_ok=True)
    per_query_by_model: Dict[str, dict] = {}
    means_by_model: Dict[str, Dict[str, float]] = {}
    pr_points_by_model: Dict[str, list] = {}
    interpolated_by_model: Dict[str, list] = {}

    for name in model_names:
        logger.info("Modèle : %s", name)
        model = MODEL_FACTORIES[name](doc_terms, relevance)

        rankings: Dict[int, List[int]] = {}
        with open(paths.ranking_file(name), "w", encoding=TEXT_ENCODING) as f:
            for qid, terms in query_terms.items():
                ranked = model.rank(terms, query_id=qid)
                rankings[qid] = [doc_id for doc_id, _ in ranked]
                for position, (doc_id, score) in enumerate(ranked, start=1):
                    f.write(f"{qid}\t{doc_id}\t{position}\t{score:.6f}\n")

        per_query = evaluation.evaluate_run(rankings, relevance, EVAL_CUTOFFS, DCG_CUTOFF)
        per_query_by_model[name] = per_query
        means_by_model[name] = evaluation.mean_metrics(per_query)
        _write_per_query(paths.per_query_file(name), per_query, means_by_model[name])

        interpolated_by_model[name] = evaluation.mean_interpolated_curve(rankings, relevance)
        if pr_query in rankings and relevance.get(pr_query):
            pr_points_by_model[name] = evaluation.precision_recall_points(
                rankings[pr_query], relevance[pr_query]
            )

    _write_summary(paths.summary_file, means_by_model)
    _write_interpolated_curves(paths.interpolated_curve_file, interpolated_by_model)
    _write_gain(paths.gain_file, per_query_by_model, baseline)

    plots.plot_interpolated_curves(
        interpolated_by_model,
        "Courbe Précision–Rappel interpolée (moyenne sur toutes les requêtes)",
        paths.evaluation_dir / "pr_curve_interpolated.png",
    )
    if pr_points_by_model:
        plots.plot_pr_curves(
            pr_points_by_model,
            f"Courbe Précision–Rappel – requête {pr_query}",
            paths.evaluation_dir / f"pr_curve_query_{pr_query}.png",
        )

    _log_summary(means_by_model)
    return means_by_model


# --- écriture des résultats -------------------------------------------------
def _write_per_query(path, per_query, means) -> None:
    names = list(means)
    with open(path, "w", encoding=TEXT_ENCODING, newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["query"] + names)
        for qid, metrics in per_query.items():
            writer.writerow([qid] + [f"{metrics[m]:.4f}" for m in names])
        writer.writerow(["MEAN"] + [f"{means[m]:.4f}" for m in names])


def _write_summary(path, means_by_model) -> None:
    names = list(next(iter(means_by_model.values())))
    with open(path, "w", encoding=TEXT_ENCODING, newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model"] + names)
        for model, means in means_by_model.items():
            writer.writerow([model] + [f"{means[m]:.4f}" for m in names])


def _write_interpolated_curves(path, curves_by_model) -> None:
    with open(path, "w", encoding=TEXT_ENCODING, newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["recall"] + list(curves_by_model))
        for i, level in enumerate(evaluation.RECALL_LEVELS):
            writer.writerow([f"{level:.1f}"] + [f"{c[i]:.4f}" for c in curves_by_model.values()])


def _write_gain(path, per_query_by_model, baseline) -> None:
    """Gain (%) de chaque modèle vs la référence, sur les requêtes 1–10 (nDCG@20)."""
    def mean_on_gain_queries(per_query):
        values = [per_query[q][GAIN_METRIC] for q in GAIN_QUERIES if q in per_query]
        return sum(values) / len(values)

    base_value = mean_on_gain_queries(per_query_by_model[baseline])
    with open(path, "w", encoding=TEXT_ENCODING, newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", f"mean_{GAIN_METRIC}_q1-10", f"gain_vs_{baseline}_%"])
        for model, per_query in per_query_by_model.items():
            value = mean_on_gain_queries(per_query)
            writer.writerow([model, f"{value:.4f}", f"{evaluation.gain_percent(value, base_value):+.2f}"])


def _log_summary(means_by_model) -> None:
    for model, means in means_by_model.items():
        logger.info("--- %s ---", model)
        for name, value in means.items():
            label = {"AP": "AP (MAP)", "iAP": "iAP (interpolated MAP)", "RR": "RR (MRR)"}.get(name, name)
            logger.info("  %-24s %.4f", label, value)
