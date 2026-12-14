import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ir_search import evaluation, extraction, preprocessing, queries, weighting  # noqa: E402
from ir_search.loader import _HEADER_PATTERN  # noqa: E402
from ir_search.models.LSI import LatentSemanticIndexing  # noqa: E402


@pytest.fixture(scope="module")
def med(tmp_path_factory):
    folder = tmp_path_factory.mktemp("med")
    extraction.extract_archive(ROOT / "med.tar.gz", folder)
    raw = extraction.parse_documents(extraction.read_med_file(folder / "MED.ALL"))
    preprocessing.ensure_nltk_resources()
    docs = preprocessing.preprocess(
        {i: _HEADER_PATTERN.sub("", text, count=1) for i, text in raw.items()}
    )
    qrys = preprocessing.preprocess(queries.load_queries(folder / "MED.QRY"))
    return docs, qrys, queries.load_relevance(folder / "MED.REL")


@pytest.fixture(scope="module")
def lsi(med):
    return LatentSemanticIndexing(med[0], k=100)


def test_dataset_and_dimensions(med, lsi):
    docs, qrys, relevance = med
    assert (len(docs), len(qrys), len(relevance)) == (1033, 30, 30)
    assert lsi.k == 100
    assert lsi.t_k.shape == (len(lsi.vocabulary), 100)
    assert lsi.d_k.shape == (100, 1033)


def test_scores_match_reconstructed_matrix(med, lsi):
    w_k = lsi.t_k @ np.diag(lsi.s_k) @ lsi.d_k
    for terms in med[1].values():
        np.testing.assert_allclose(
            lsi.scores(terms), lsi.query_vector(terms) @ w_k, atol=1e-8
        )


def test_tfidf_matrix_uses_project_weighting(med):
    docs = med[0]
    tf = weighting.compute_tf(weighting.compute_term_counts(docs))
    idf = weighting.compute_idf(weighting.compute_document_frequency(docs), len(docs))
    w = weighting.compute_tfidf(tf, idf)
    term = docs[1][0]
    assert w[1][term] == pytest.approx(tf[1][term] * idf[term])


@pytest.mark.parametrize("similarity", ["course", "cosine"])
def test_evaluation_on_med(med, similarity):
    docs, qrys, relevance = med
    model = LatentSemanticIndexing(docs, k=100, similarity=similarity)
    rankings = {q: [d for d, _ in model.rank(t)] for q, t in qrys.items()}
    means = evaluation.mean_metrics(evaluation.evaluate_run(rankings, relevance))
    print(f"\nLSI k=100 ({similarity})  top 10 requête 1 : {rankings[1][:10]}")
    for name in ("P@5", "P@10", "AP", "R-Prec", "nDCG@20"):
        print(f"  {name:8s} {means[name]:.4f}")
    assert all(len(set(r)) == 1033 for r in rankings.values())
    assert means["AP"] > 0.3
