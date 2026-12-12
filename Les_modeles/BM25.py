"""
Modèle BM25 (k1=1.2, b=0.75)
Entrée : docs = {doc_id: [tokens prétraités]}, query = [tokens prétraités]
"""
import math
from collections import Counter


class Index:
    def __init__(self, docs):
        self.tf = {d: Counter(toks) for d, toks in docs.items()}   # tf[d][t]
        self.dl = {d: len(toks) for d, toks in docs.items()}       # longueur du doc
        self.N = len(docs)
        self.avdl = sum(self.dl.values()) / self.N
        self.n = Counter()                                         # n[t] = nb docs contenant t
        for c in self.tf.values():
            self.n.update(c.keys())


def bm25(index, query, k1=1.2, b=0.75):
    """RSV(q,d) = sum_{i in q} log((N-ni+0.5)/(ni+0.5)) * (k1+1)tf / (k1((1-b)+b*dl/avdl)+tf)"""
    scores = {}
    for d, tf_d in index.tf.items():
        s = 0.0
        for t in set(query):
            tf = tf_d.get(t, 0)
            if tf == 0:
                continue
            ni = index.n[t]
            idf = math.log((index.N - ni + 0.5) / (ni + 0.5))
            norm = k1 * ((1 - b) + b * index.dl[d] / index.avdl) + tf
            s += idf * ((k1 + 1) * tf) / norm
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
    print(rank(bm25(Index(docs), ["gold", "silver", "truck"])))