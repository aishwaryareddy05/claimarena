"""Practice rounds, repeated with different random worlds:  python run_rounds.py"""
import json
from pathlib import Path

from claimarena.arena import play

SEEDS = (11, 12, 13, 14, 15)


def main() -> None:
    runs = [play(seed=s) for s in SEEDS]
    table = []
    for n in range(len(runs[0])):
        rows = [r[n] for r in runs]
        rate = lambda a, b: [100 * r[a] / r[b] for r in rows]
        c, f = rate("caught", "fakes"), rate("honest_flagged", "honest")
        types = {k: 100 * sum(r["by_type"][k][0] for r in rows) / sum(r["by_type"][k][1] for r in rows) for k in rows[0]["by_type"]}
        table.append(dict(round=n, caught=sum(c) / len(c), caught_low=min(c), caught_high=max(c),
                          honest=sum(f) / len(f), honest_low=min(f), honest_high=max(f), by_type=types))
        print(f"Round {n}: fakes caught {table[-1]['caught']:5.1f}% ({min(c):.0f}-{max(c):.0f})   "
              f"honest sent to investigator {table[-1]['honest']:4.1f}% ({min(f):.1f}-{max(f):.1f})")
    for k in table[0]["by_type"]:
        print(f"  {k:<22}" + " ".join(f"{t['by_type'][k]:5.0f}" for t in table))
    Path("results").mkdir(exist_ok=True)
    Path("results/rounds.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
