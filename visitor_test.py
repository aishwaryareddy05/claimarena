"""Changes one box at a time, as a visitor would, and shows if the team notices:  python visitor_test.py 2"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from claimarena.live import Arena, Edit, apply_edits
from claimarena.llm import AIClient
from claimarena.models import Claim


def change(raw: dict, box: str) -> list[Edit]:
    other = {"bill.items.4.item": "Cataract surgery", "discharge_summary.diagnosis": "Asthma", "lab_reports.0.supports": "Malaria", "patient.age": 8 if raw["patient"]["age"] > 40 else 81}
    if box == "nothing":
        return []
    if box == "bill.items.4.rate":
        return [Edit(path=box, value=raw["bill"]["items"][4]["rate"] + 25000)]
    if box == "discharge_summary.discharged_on":
        return [Edit(path=box, value=f"{int(raw['discharge_summary']['discharged_on'][:4]) + 0}-12-30")]
    return [Edit(path=box, value=other[box])]


def one(job):
    n, box = job
    arena = Arena(AIClient.from_env(), seed=91000 + n, memory=Path(f"/no-lessons/{n}"))
    raw = arena.for_visitor()
    c = Claim.model_validate(apply_edits(raw, change(raw, box), keep_ledger=True))
    case = arena.discuss(c, lessons=[])
    return box, case.verdict.action, case.verdict.reason, case.problem


if __name__ == "__main__":
    boxes = ["patient.age", "bill.items.4.rate", "bill.items.4.item", "discharge_summary.diagnosis", "lab_reports.0.supports", "discharge_summary.discharged_on", "nothing"]
    jobs = list(enumerate(boxes * int(sys.argv[1])))
    with ThreadPoolExecutor(8) as pool:
        for box, action, reason, problem in sorted(pool.map(one, jobs)):
            print(f"{box:34}{action:22}{reason[:150]} {problem}", flush=True)
