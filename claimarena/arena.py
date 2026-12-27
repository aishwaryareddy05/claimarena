"""Practice rounds: the Fraudster attacks, the system learns, and a separate test measures it."""
from .learned import LearnedDetector, features
from .network import Network
from .pipeline import review
from .world import Fraudster, World, as_claims


def _honest(world: World, count: int) -> list[dict]:
    out = []
    while len(out) < count:
        out += world.honest()
    return out


def _run(honest, fakes, learned):
    claims = as_claims(honest + [c for _, c in fakes]); net = Network(claims)
    sent = [review(c, net, learned=learned).verdict.action == "send_to_investigator" for c in claims]
    return claims, net, sent[:len(honest)], sent[len(honest):]


def play(rounds: int = 5, seed: int = 1, honest_n: int = 300, fake_n: int = 60, keep: dict | None = None) -> list[dict]:
    # The test set comes from a different world and is never used for learning.
    test_world = World(seed * 1000 + 999)
    test_honest = _honest(test_world, 1000)
    test_fakes = Fraudster(test_world).make(120, test_honest, evenly=True)
    train_world = World(seed * 1000); fraudster = Fraudster(train_world)
    learned, x, y, history = None, [], [], []
    for n in range(rounds + 1):
        _, _, false, caught = _run(test_honest, test_fakes, learned)
        by_type = {}
        for (kind, _), hit in zip(test_fakes, caught):
            by_type.setdefault(kind, []).append(hit)
        history.append(dict(round=n, caught=sum(caught), fakes=len(caught), honest_flagged=sum(false), honest=len(false),
                            by_type={k: [sum(v), len(v)] for k, v in by_type.items()}))
        if n == rounds:
            break
        honest = _honest(train_world, honest_n); fakes = fraudster.make(fake_n, honest)
        claims, net, _, hits = _run(honest, fakes, learned)
        fraudster.learn([(k, h) for (k, _), h in zip(fakes, hits)])
        x += [features(c, net) for c in claims]; y += [0] * len(honest) + [1] * len(fakes)  # old rounds are kept
        learned = LearnedDetector().fit(x, y)
    if keep is not None:
        keep.update(model=learned, tests=(test_honest, test_fakes), samples=[(c, k, r) for (k, c), r in zip([("honest", honest[0])] + fakes, [x[-len(claims)]] + x[-len(fakes):])], rows=(x, y))
    return history
