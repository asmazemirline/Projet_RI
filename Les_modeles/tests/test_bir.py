import math
import sys
from pathlib import Path

import pytest

# Le test fonctionne seul (sans conftest.py) : on ajoute src/ au chemin d'import
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ir_search.models import MODEL_FACTORIES, BinaryIndependenceModel  # noqa: E402

# N = 5 ; n_a = 2 (docs 1, 2) ; n_b = 3 (docs 1, 2, 3) ; n_c = 1 (doc 4) ; n_d = 1 (doc 5)
DOCS = {1: ["a", "a", "b"], 2: ["a", "b"], 3: ["b"], 4: ["c"], 5: ["d"]}


def test_weight_without_relevance_is_idf_like():
    bir = BinaryIndependenceModel(DOCS)
    # c_t = log((N - n + 0.5) / (n + 0.5))
    assert bir.term_weight("a") == pytest.approx(math.log((5 - 2 + 0.5) / (2 + 0.5)))
    assert bir.term_weight("c") == pytest.approx(math.log((5 - 1 + 0.5) / (1 + 0.5)))
    # terme absent de la collection : poids nul
    assert bir.term_weight("zzz") == 0.0


def test_weight_with_relevance_matches_formula():
    relevance = {1: {1, 3}}  # R = 2 ; terme b : r_b = 2 (docs 1 et 3), n_b = 3
    bir = BinaryIndependenceModel(DOCS, relevance, use_relevance=True)
    p = (2 + 0.5) / (2 + 1)
    q = (3 - 2 + 0.5) / (5 - 2 + 1)
    expected = math.log(p * (1 - q) / (q * (1 - p)))
    assert bir.term_weight("b", relevance[1]) == pytest.approx(expected)


def test_score_ignores_term_frequency_and_query_duplicates():
    bir = BinaryIndependenceModel(DOCS)
    # doc 1 contient « a » deux fois : le BIR est binaire, ça ne change rien
    assert bir.score(["a"], 1) == pytest.approx(bir.score(["a"], 2))
    assert bir.score(["a", "a", "a"], 1) == pytest.approx(bir.score(["a"], 1))


def test_score_is_sum_over_common_terms_only():
    bir = BinaryIndependenceModel(DOCS)
    expected = bir.term_weight("a") + bir.term_weight("b")
    assert bir.score(["a", "b", "c"], 1) == pytest.approx(expected)  # c absent de doc 1
    assert bir.score(["c"], 1) == 0.0


def test_rank_covers_all_docs_sorted_with_id_tiebreak():
    ranked = BinaryIndependenceModel(DOCS).rank(["a"])
    assert [d for d, _ in ranked] == [1, 2, 3, 4, 5]  # 1 et 2 à égalité, puis 3, 4, 5 à 0
    assert ranked[0][1] == ranked[1][1] > ranked[2][1]


def test_relevance_changes_ranking_only_for_the_given_query():
    relevance = {7: {3}}
    bir = BinaryIndependenceModel(DOCS, relevance, use_relevance=True)
    with_rel = bir.rank(["b"], query_id=7)
    without = bir.rank(["b"], query_id=99)  # requête sans jugement -> repli « sans pertinence »
    assert bir.score(["b"], 3, query_id=7) != bir.score(["b"], 3, query_id=99)
    assert without == BinaryIndependenceModel(DOCS).rank(["b"])
    assert with_rel != without


def test_relevance_variant_requires_judgments():
    with pytest.raises(ValueError):
        BinaryIndependenceModel(DOCS, use_relevance=True)


def test_models_are_registered():
    relevance = {1: {1}}
    for name in ("bir_classic", "bir_classic_rel"):
        model = MODEL_FACTORIES[name](DOCS, relevance)
        assert len(model.rank(["a"], query_id=1)) == len(DOCS)