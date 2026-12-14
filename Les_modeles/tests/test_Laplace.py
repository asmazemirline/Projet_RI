import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ir_search import evaluation, extraction, preprocessing, queries  # noqa: E402
from ir_search.loader import _HEADER_PATTERN  # noqa: E402
from ir_search.models.Laplace import LaplaceLM  # noqa: E402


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
def laplace(med):
    return LaplaceLM(med[0])


def test_dataset_and_vocabulary(med, laplace):
    docs, qrys, relevance = med
    assert (len(docs), len(qrys), len(relevance)) == (1033, 30, 30)
    assert laplace.vocabulary_size == len({t for terms in docs.values() for t in terms})


def test_probabilities_sum_to_one(laplace):
    for doc_id in (1, 500, 1033):
        total = sum(laplace.term_probability(t, doc_id) for t in laplace.collection_vocabulary)
        assert total == pytest.approx(1.0)


def test_score_matches_manual_calculation(med, laplace):
    docs, qrys, _ = med
    v = laplace.vocabulary_size
    for doc_id in (1, 13, 72):
        expected = sum(
            math.log((docs[doc_id].count(t) + 1) / (len(docs[doc_id]) + v))
            for t in qrys[1]
            if t in laplace.collection_vocabulary
        )
        assert laplace.score(qrys[1], doc_id) == pytest.approx(expected)


@pytest.mark.parametrize("vocabulary", ["collection", "document"])
def test_evaluation_on_med(med, vocabulary):
    docs, qrys, relevance = med
    model = LaplaceLM(docs, vocabulary=vocabulary)
    rankings = {q: [d for d, _ in model.rank(t)] for q, t in qrys.items()}
    means = evaluation.mean_metrics(evaluation.evaluate_run(rankings, relevance))
    print(f"\nLaplace (|V| = {vocabulary})  top 10 requête 1 : {rankings[1][:10]}")
    for name in ("P@5", "P@10", "AP", "R-Prec", "nDCG@20"):
        print(f"  {name:8s} {means[name]:.4f}")
    assert all(len(set(r)) == 1033 for r in rankings.values())
    if vocabulary == "collection":
        assert means["AP"] > 0.4
