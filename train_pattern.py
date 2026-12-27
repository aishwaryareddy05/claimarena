"""Trains the pattern model on made-up claims and saves it as plain numbers:  python train_pattern.py
Needs scikit-learn. Using the saved model does not."""
import json
from pathlib import Path

import numpy as np

from claimarena.arena import play
from claimarena.pattern import FEATURES, FILE, PatternModel

SEED, ROUNDS = 21, 5


def main() -> None:
    kept: dict = {}
    history = play(rounds=ROUNDS, seed=SEED, keep=kept)
    m = kept["model"]; x, y = map(np.array, kept["rows"])
    trees = []
    for t in (e.tree_ for e in m.model.estimators_):
        share = t.value[:, 0, 1] / t.value[:, 0].sum(1)
        trees.append([t.feature.tolist(), [round(float(v), 5) for v in t.threshold], t.children_left.tolist(), t.children_right.tolist(), [round(float(v), 4) for v in share]])
    rate = lambda h: dict(caught=round(100 * h["caught"] / h["fakes"], 1), wrong=round(100 * h["honest_flagged"] / h["honest"], 1))
    saved = dict(trees=trees, alarm=round(m.threshold, 4), normal=m.normal.round(4).tolist(), spread=m.spread.round(4).tolist(),
                 weight=m.model.feature_importances_.round(4).tolist(),
                 about=dict(**m.trained_on, rounds=ROUNDS, trees=len(trees), tested_on=dict(honest=len(kept["tests"][0]), fake=len(kept["tests"][1])),
                            before=rate(history[0]), after=rate(history[-1])))
    FILE.write_text(json.dumps(saved, separators=(",", ":")), encoding="utf-8")
    # The saved copy must agree with the original model.
    mine = PatternModel.load()
    gap = max(abs(mine.risk(list(r)) - p) for r, p in zip(x[:400], m.model.predict_proba(x[:400])[:, 1]))
    # A few real training rows for the website: one honest claim and one of each trick.
    seen, rows = set(), []
    for raw, kind, row in kept["samples"]:
        if kind not in seen:
            seen.add(kind)
            rows.append(dict(kind=kind, days=raw["bill"]["days_charged"], treatment=raw["bill"]["items"][4]["item"], total=raw["bill"]["total"], numbers=[round(float(v), 2) for v in row]))
    Path("results/training.json").write_text(json.dumps(dict(about=saved["about"], features=list(FEATURES), weight=saved["weight"], rows=rows), indent=1), encoding="utf-8")
    print(saved["about"], "alarm", saved["alarm"], "largest gap", round(gap, 5), "size", FILE.stat().st_size)
    print(*rows, sep="\n")


if __name__ == "__main__":
    main()
