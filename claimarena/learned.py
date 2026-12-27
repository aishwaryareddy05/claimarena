"""A small machine-learning model that learns from the fakes that got through."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .evidence import cite
from .models import Claim, Finding
from .network import Network
from .pattern import FEATURES, features

class LearnedDetector:
    def __init__(self, max_false_alarms: float = 0.02):
        self.max_false_alarms, self.model, self.threshold = max_false_alarms, None, 1.1

    def fit(self, x: list[list[float]], y: list[int]) -> "LearnedDetector":
        x, y = np.array(x), np.array(y)
        make = lambda: RandomForestClassifier(200, min_samples_leaf=3, class_weight="balanced", random_state=7, n_jobs=1)
        # Choose the alarm level from predictions on claims the model did not train on.
        held_out = cross_val_predict(make(), x, y, method="predict_proba",
                                     cv=StratifiedKFold(5, shuffle=True, random_state=7))[:, 1]
        self.threshold = max(0.5, float(np.quantile(held_out[y == 0], 1 - self.max_false_alarms)) + 1e-6)
        self.model = make().fit(x, y)
        self.normal, self.spread = x[y == 0].mean(0), x[y == 0].std(0) + 1e-6
        self.trained_on = dict(honest=int((y == 0).sum()), fake=int((y == 1).sum()))
        return self

    def investigate(self, c: Claim, net: Network) -> Finding | None:
        if self.model is None:
            return None
        if getattr(net, "scored_by", None) is not self:  # score the whole batch once
            rows = {i: np.array(features(o, net)) for i, o in net.claims.items()}
            net.scores = dict(zip(rows, self.model.predict_proba(np.array(list(rows.values())))[:, 1]))
            net.rows, net.scored_by = rows, self
        row = net.rows[c.claim_id]
        if net.scores[c.claim_id] <= self.threshold:
            return None
        unusual = np.abs(row - self.normal) / self.spread * self.model.feature_importances_
        words, path = list(FEATURES.values())[int(unusual.argmax())]
        return Finding(code="LEARNED_PATTERN", summary=f"Similar to fakes seen in practice: {words}.",
                       evidence=cite(c, path))
