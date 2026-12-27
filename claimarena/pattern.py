"""The trained pattern model, in plain Python. It was trained by train_pattern.py and saved as numbers, so no
machine-learning package is needed to use it."""
import json
from pathlib import Path

from .loader import DATA
from .models import Claim
from .network import Network

FILE = DATA / "pattern_model.json"
FEATURES = {  # name -> (plain words, where the officer should look)
    "medicine_qty_per_day": ("more medicine days are billed than the stay explains", "bill.items.2.qty"),
    "medicine_coverage": ("the medicine record is short", "medicine_record"),
    "nursing_coverage": ("the nursing chart is short", "nursing_chart"),
    "same_items": ("every bill amount matches an earlier claim", "bill.items"),
    "same_bank": ("the bank account is shared", "patient.bank_account_ref"),
    "same_phone": ("the phone is shared", "patient.phone"),
    "same_vitals": ("the vital signs match another claim", "nursing_chart"),
    "flat_vitals": ("the vital signs hardly change from day to day", "nursing_chart"),
    "cost_per_day": ("the cost per day is unusual", "bill.total"),
}


def earlier_twins(c: Claim, net: Network) -> list[Claim]:
    """Earlier claims where every line of the bill has the same quantity and amount."""
    key = lambda o: tuple((i.qty, i.amount) for i in o.bill.items)
    if not hasattr(net, "by_items"):
        net.by_items = {}
        for o in net.claims.values():
            net.by_items.setdefault(key(o), []).append(o)
    return [o for o in net.by_items.get(key(c), []) if (o.submitted_on, o.claim_id) < (c.submitted_on, c.claim_id)]


def in_detail(c: Claim, net: Network, path: str) -> str:
    """What exactly set the alarm off, so the team has a fact to discuss and not only a score."""
    if path == "bill.items" and (twins := earlier_twins(c, net)):
        o = twins[0]
        return (f" All {len(c.bill.items)} bill lines have exactly the same amounts as claim {o.claim_id}, a different patient treated for "
                f"{o.discharge_summary.diagnosis.lower()} from {o.discharge_summary.admitted_on} to {o.discharge_summary.discharged_on}.")
    if path == "bill.items.2.qty":
        return f" The bill charges {c.bill.items[2].qty} days of medicines for a {c.stay_days}-day stay. One unit is one day."
    if path == "nursing_chart":
        return " Pulse on each day: " + ", ".join(str(r.pulse) for r in c.nursing_chart) + "."
    return ""


def features(c: Claim, net: Network) -> list[float]:
    """Nine numbers that describe a claim. These are what the model learns from."""
    days = max(c.stay_days, 1)
    # Only earlier claims count, so the honest original is not blamed for its copy.
    earlier = len(earlier_twins(c, net))
    pulse = [r.pulse for r in c.nursing_chart] or [0]
    return [c.bill.items[2].qty / days, len(c.medicine_record) / days, len(c.nursing_chart) / days, min(earlier, 3), min(len(net.same_bank(c)), 3),
            min(len(net.same_phone(c)), 3), min(len(net.same_vitals(c)), 3), float(max(pulse) - min(pulse)), c.bill.total / days / 1000]


class PatternModel:
    def __init__(self, saved: dict):
        self.__dict__.update(saved)  # trees, alarm, normal, spread, weight, about

    @classmethod
    def load(cls, file: Path = FILE) -> "PatternModel | None":
        return cls(json.loads(file.read_text(encoding="utf-8"))) if file.exists() else None

    def risk(self, row: list[float]) -> float:
        total = 0.0
        for feature, cut, left, right, share in self.trees:
            node = 0
            while left[node] >= 0:
                node = left[node] if row[feature[node]] <= cut[node] else right[node]
            total += share[node]
        return total / len(self.trees)

    def score(self, c: Claim, net: Network) -> tuple[float, float, str, str]:
        row = features(c, net)
        unusual = [abs(v - n) / max(s, 1e-6) * w for v, n, s, w in zip(row, self.normal, self.spread, self.weight)]
        why, path = list(FEATURES.values())[unusual.index(max(unusual))]
        return self.risk(row), self.alarm, why, path
