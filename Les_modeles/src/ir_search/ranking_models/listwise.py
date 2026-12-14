"""Listwise : LambdaMART (LightGBM), guidé par le gain en nDCG sur la liste."""

import numpy as np
from lightgbm import LGBMRanker


class LambdaMART:
    def fit(self, groups):
        X = np.vstack([x for x, _ in groups])
        y = np.concatenate([labels for _, labels in groups])
        self.model = LGBMRanker(
            objective="lambdarank",
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            random_state=42,
            deterministic=True,
            verbose=-1,
        )
        self.model.fit(X, y, group=[len(labels) for _, labels in groups])
        return self

    def predict(self, X):
        return self.model.booster_.predict(X)
