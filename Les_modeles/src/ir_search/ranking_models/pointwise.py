"""Pointwise : classification d'un document à la fois (régression logistique)."""

import numpy as np
from sklearn.linear_model import LogisticRegression


class PointwiseLogistic:
    def fit(self, groups):
        """groups = liste de (X, y), un élément par requête."""
        X = np.vstack([x for x, _ in groups])
        y = np.concatenate([labels for _, labels in groups])
        self.model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X, y)
        return self

    def predict(self, X):
        return self.model.decision_function(X)
