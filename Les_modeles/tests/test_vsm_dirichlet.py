import math
import sys
from pathlib import Path

import pytest

# Allow running this file directly without an installed package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ir_search.models import (  # noqa: E402
    MODEL_FACTORIES,
    DirichletLM,
    VectorSpaceModel,
)


DOCS = {
    1: ["a", "a", "b"],
    2: ["a", "c"],
    3: ["b", "c", "c", "c"],
}


def test_vsm_uses_cosine_similarity_over_tfidf_weights():
    model = VectorSpaceModel(DOCS)
    score = model.score(["a"], 1)

    # The query has one nonzero dimension, so cosine reduces to the normalized
    # document weight for "a".
    expected = model.doc_weights[1]["a"] / model.doc_norms[1]
    assert score == pytest.approx(expected)
    assert 0.0 < score <= 1.0


def test_vsm_ranks_matching_documents_and_ties_by_id():
    model = VectorSpaceModel(DOCS)
    ranked = model.rank(["a"])

    assert [doc_id for doc_id, _ in ranked] == [1, 2, 3]
    assert ranked[0][1] > ranked[1][1] > ranked[2][1]
    assert model.rank(["out_of_vocabulary"]) == [(1, 0.0), (2, 0.0), (3, 0.0)]
    assert [score for _, score in model.rank([])] == [0.0, 0.0, 0.0]


def test_dirichlet_default_mu_is_point_three_times_average_length():
    model = DirichletLM(DOCS)

    assert model.average_document_length == pytest.approx(3.0)
    assert model.mu == pytest.approx(0.9)


def test_dirichlet_score_matches_smoothed_query_likelihood():
    model = DirichletLM(DOCS, mu=2.0)
    # For doc 1, P(a|d)=(2 + 2*(3/9))/(3+2) and P(c|d)=(0 + 2*(4/9))/(3+2).
    p_a = (2 + 2 * (3 / 9)) / (3 + 2)
    p_c = (0 + 2 * (4 / 9)) / (3 + 2)

    assert model.score(["a", "c"], 1) == pytest.approx(math.log(p_a) + math.log(p_c))
    # Repeated query terms contribute repeated log probabilities.
    assert model.score(["a", "a"], 1) == pytest.approx(2 * math.log(p_a))


def test_dirichlet_ranking_handles_oov_terms_and_mu_validation():
    model = DirichletLM(DOCS, mu=2.0)
    assert [doc_id for doc_id, _ in model.rank(["a"])] == [1, 2, 3]
    assert model.rank(["unknown"]) == [(1, 0.0), (2, 0.0), (3, 0.0)]
    with pytest.raises(ValueError):
        DirichletLM(DOCS, mu=0)


def test_vsm_and_dirichlet_are_registered():
    assert isinstance(MODEL_FACTORIES["vsm"](DOCS, {}), VectorSpaceModel)
    assert isinstance(MODEL_FACTORIES["lm_dirichlet"](DOCS, {}), DirichletLM)
