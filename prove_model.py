"""Shows what the pattern model is, how it decides on one claim, and trains it again in front of you:  python prove_model.py
It changes no saved file. The training part needs scikit-learn."""
import sys

from claimarena.network import Network
from claimarena.pattern import FEATURES, PatternModel, features
from claimarena.world import Fraudster, World, as_claims

CLUES = {
    "medicine_qty_per_day": "Medicine days billed for each day of stay", "medicine_coverage": "Medicine records for each day of stay",
    "nursing_coverage": "Nursing notes for each day of stay", "same_items": "Earlier claims with exactly the same bill amounts",
    "same_bank": "Other claims with the same bank account", "same_phone": "Other claims with the same phone",
    "same_vitals": "Other claims with the same vital signs", "flat_vitals": "Highest pulse minus lowest pulse", "cost_per_day": "Cost per day, in thousand rupees",
}
NAMES = [CLUES[f] for f in FEATURES]


def examples(model: PatternModel) -> list[tuple[str, list[float]]]:
    """One ordinary honest claim and one clear fake, from a world the model never trained on."""
    world = World(777)
    honest = [c for _ in range(40) for c in world.honest(quirks=False)]
    fakes = [c for kind, c in Fraudster(world).make(60, honest, evenly=True) if kind == "extra_medicines"]
    claims = as_claims(honest + fakes); net = Network(claims)
    rows = [features(c, net) for c in claims]
    good = min(rows[:len(honest)], key=model.risk)
    return [("HONEST claim", good), ("FAKE claim (extra medicines were billed)", max(rows[len(honest):], key=model.risk))]


def one_tree(tree: list, row: list[float]) -> tuple[list[str], float]:
    feature, cut, left, right, share = tree
    node, steps = 0, []
    while left[node] >= 0:
        yes = row[feature[node]] <= cut[node]
        steps.append(f"Is '{NAMES[feature[node]]}' {cut[node]:.2f} or less?  It is {row[feature[node]]:.2f}, so {'YES' if yes else 'NO'}")
        node = left[node] if yes else right[node]
    return steps, share[node]


def main(train: bool = True) -> None:
    m = PatternModel.load()
    print(f"\n1. THE SAVED MODEL\n   Trees in the file: {len(m.trees)}")
    print(f"   Trained on: {m.about['honest']} honest and {m.about['fake']} fake claims, all made up\n   Warning level: {100 * m.alarm:.0f} out of 100\n")
    print("   How much each clue counts:")
    for name, w in sorted(zip(NAMES, m.weight), key=lambda p: -p[1]):
        print(f"   {100 * w:5.1f}%  {name}")

    (_, honest), (_, fake) = shown = examples(m)
    print("\n2. ONE TREE, ONE FAKE CLAIM\n   A tree only asks yes-or-no questions. It learned these questions from the training claims.")
    number, (steps, share) = min(((i, one_tree(t, fake)) for i, t in enumerate(m.trees, 1) if t[0][0] == 0), key=lambda p: (p[1][1] < .9, len(p[1][0]), p[0]))
    print(f"   Tree number {number}:")
    for s in steps:
        print("   -", s)
    print(f"   This tree's answer: {100 * share:.0f}% fake")

    print("\n3. ALL 200 TREES TOGETHER\n   The final score is the average answer of all the trees.")
    for name, row in shown:
        answers = [one_tree(t, row)[1] for t in m.trees]
        score = sum(answers) / len(answers)
        print(f"   {name}: {sum(a > .5 for a in answers)} of {len(answers)} trees lean towards fake. Score {100 * score:.0f} out of 100. {'WARNING' if score > m.alarm else 'No warning'}")

    if not train:
        return
    print("\n4. TRAINING IT AGAIN, LIVE\n   Making new claims and training in five rounds. This can take a minute...", flush=True)
    from claimarena.arena import play
    kept: dict = {}
    history = play(rounds=5, seed=21, keep=kept)
    print("   Tested on 1,000 honest and 120 fake claims that are never used for training.\n")
    print("   After round    Fakes caught    Honest people wrongly flagged")
    for h in history:
        label = "0 (checks only)" if h["round"] == 0 else str(h["round"])
        print(f"   {label:15}{h['caught']:4} of {h['fakes']}     {h['honest_flagged']:4} of {h['honest']}")
    rows = kept["rows"][0][:400]
    gap = max(abs(m.risk(list(r)) - p) for r, p in zip(rows, kept["model"].model.predict_proba(rows)[:, 1]))
    print(f"\n   Trees just trained: {len(kept['model'].model.estimators_)}")
    print("   Same scores as the saved model: " + ("YES" if gap < .001 else f"almost, the largest difference is {100 * gap:.1f} points out of 100"))


if __name__ == "__main__":
    main(train="--quick" not in sys.argv)
