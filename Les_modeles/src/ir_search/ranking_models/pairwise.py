"""Pairwise : RankSVM, SVM linéaire sur les différences (pertinent − non pertinent)."""

import numpy as np
from sklearn.svm import LinearSVC


class RankSVM:
    def __init__(self, negatives_per_positive=20, C=1.0, seed=42):
        self.negatives_per_positive = negatives_per_positive
        self.C = C
        self.seed = seed

    def fit(self, groups):
        rng = np.random.default_rng(self.seed)
        differences = []
        for X, y in groups:
            negatives = X[y == 0]
            if len(negatives) == 0:
                continue
            size = min(self.negatives_per_positive, len(negatives))
            for positive in X[y == 1]:
                chosen = rng.choice(len(negatives), size=size, replace=False)
                differences.append(positive - negatives[chosen])
        D = np.vstack(differences)
        pairs = np.vstack([D, -D])
        labels = np.concatenate([np.ones(len(D)), np.zeros(len(D))])
        svm = LinearSVC(C=self.C, fit_intercept=False, max_iter=10000).fit(pairs, labels)
        self.weights = svm.coef_[0]
        return self

    def predict(self, X):
        return X @ self.weights
