"""
Modèle de langue - Maximum Likelihood Estimation (MLE)
Entrée : docs = {doc_id: [tokens prétraités]}, query = [tokens prétraités]
"""
import math
from collections import Counter


class Index:
    def __init__(self, docs):
        self.tf = {d: Counter(toks) for d, toks in docs.items()}   # tf[d][t]
        self.dl = {d: len(toks) for d, toks in docs.items()}       # longueur du doc


def lm_mle(index, query):
    """log P(q|d) = sum_{t in q} log( tf(t,d) / |d| )  (domaine log).
    Si un terme de la requête est absent du doc : P = 0 -> score = -inf."""
    scores = {}
    for d, tf_d in index.tf.items():
        s = 0.0
        for t in query:
            tf = tf_d.get(t, 0)
            if tf == 0 or index.dl[d] == 0:
                s = float("-inf")
                break
            s += math.log(tf / index.dl[d])
        scores[d] = s
    return scores


def rank(scores, top=None):
    r = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return r[:top] if top else r


if __name__ == "__main__":
    docs = {
        "d1": ["shipment", "gold", "damag", "fire"],
        "d2": ["deliveri", "silver", "arriv", "silver", "truck"],
        "d3": ["shipment", "gold", "arriv", "truck"],
    }
    print(rank(lm_mle(Index(docs), ["gold", "silver", "truck"])))