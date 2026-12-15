import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ir_search.models.BM25 import BM25
from ir_search.models.MLE import MLELanguageModel

DOCS = {
    1: ["gold", "shipment", "gold", "fire"],
    2: ["silver", "truck", "silver", "delivery"],
    3: ["gold", "truck", "shipment"],
}


def test_bm25_calcul_manuel():
    m = BM25(DOCS, k1=1.2, b=0.75)
    # terme "gold" : N=3, n=2, tf=2 dans d1, dl=4, avdl=11/3
    idf = math.log((3 - 2 + 0.5) / (2 + 0.5))
    norm = 0.25 + 0.75 * 4 / (11 / 3)
    attendu = idf * (2.2 * 2) / (1.2 * norm + 2)
    assert abs(m.score(["gold"], 1) - attendu) < 1e-9


def test_bm25_rank_coherent_avec_score():
    m = BM25(DOCS)
    for doc_id, s in m.rank(["gold", "truck"]):
        assert abs(s - m.score(["gold", "truck"], doc_id)) < 1e-9


def test_mle():
    m = MLELanguageModel(DOCS)
    assert m.score(["gold"], 1) == 2 / 4
    assert m.score(["gold", "fire"], 1) == (2 / 4) * (1 / 4)
    assert m.score(["gold", "silver"], 1) == 0.0   # terme absent -> 0
    assert [d for d, _ in m.rank(["silver"])][0] == 2


def test_interface():
    for m in (BM25(DOCS), MLELanguageModel(DOCS)):
        r = m.rank(["gold"], query_id=1)
        assert len(r) == 3 and r == sorted(r, key=lambda x: (-x[1], x[0]))