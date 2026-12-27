"""The practice ground: a made-up world of honest claims and a Fraudster who fakes them.

Nothing here can produce a usable document. Claims are data only, use invented names and
impossible phone numbers, and carry a 'SYNTHETIC SAMPLE' marker.
"""
import random
from datetime import date, timedelta

from .models import Claim

ILLNESS = {
    "Dengue": ("IV fluids and monitoring", "Platelet count", 9000), "Typhoid": ("IV antibiotics", "Blood culture", 8500),
    "Pneumonia": ("IV antibiotics and oxygen", "Chest X-ray", 11000), "Gastroenteritis": ("IV fluids", "Stool test", 8000),
    "Gallstones": ("Gallbladder removal surgery", "Abdominal ultrasound", 45000),
    "Appendicitis": ("Appendix removal surgery", "Abdominal ultrasound", 47000),
    "Leg fracture": ("Fracture fixation surgery", "Leg X-ray", 75000)}
MARK = "SYNTHETIC SAMPLE - NOT A REAL CLAIM"


class World:
    def __init__(self, seed: int):
        self.r, self.n, self.seed = random.Random(seed), 0, seed

    def honest(self, quirks: bool = True) -> list[dict]:
        """One honest claim, or two for a family. About 3 in 10 have an innocent oddity."""
        c = self._base()
        if not quirks or self.r.random() > 0.3:
            return [c]
        kind = self.r.choice(["date", "sum", "typo", "page", "family", "takehome", "takehome"])
        if kind == "date":
            c["bill"]["bill_date"] = str(date.fromisoformat(c["bill"]["bill_date"]) - timedelta(30))
        elif kind == "sum":
            c["bill"]["total"] += 500; c["claimed_amount"] += 500
        elif kind == "typo":
            n = c["bill"]["patient_name"]; c["bill"]["patient_name"] = n[:2] + n[3] + n[2] + n[4:]
        elif kind == "page":
            c["nursing_chart"].pop(self.r.randrange(len(c["nursing_chart"])))
        elif kind == "takehome":  # medicines to take home are normal, so extra quantity is not proof
            self._medicine_qty(c, c["bill"]["days_charged"] + self.r.choice([1, 1, 2]))
        else:
            d = self._base()
            for me, you in ((c, d), (d, c)):
                me["admission_form"]["note"] = f"Emergency contact and spouse: {you['patient']['name']}."
            d["patient"]["phone"] = c["patient"]["phone"]
            if self.r.random() < 0.5:
                d["patient"]["bank_account_ref"] = c["patient"]["bank_account_ref"]
            return [c, d]
        return [c]

    @staticmethod
    def _medicine_qty(c: dict, qty: int) -> None:
        item, old = c["bill"]["items"][2], c["bill"]["total"]
        item["qty"], item["amount"] = qty, qty * item["rate"]
        c["bill"]["total"] = c["claimed_amount"] = sum(i["amount"] for i in c["bill"]["items"])
        c["hospital_ledger_copy"]["total"] += c["bill"]["total"] - old

    def _base(self) -> dict:
        r = self.r; self.n += 1; tag = f"{self.seed}-{self.n:05d}"
        ill = r.choice(list(ILLNESS)); treat, lab, base = ILLNESS[ill]
        days = r.randint(2, 6); start = date(2026, 1, 1) + timedelta(r.randrange(300)); end = start + timedelta(days)
        name = f"Person {self.seed}{self.n:05d}"; temp, pulse = r.uniform(100, 103), r.randint(84, 110)
        rows = [("Room and nursing", days, r.choice([2500, 3000, 3500])), ("Doctor visits", days, r.choice([600, 800, 1000])),
                ("Medicines", days, r.randrange(600, 1500, 10)), (lab, 1, r.choice([900, 1200, 1500])),
                (treat, 1, int(base * r.uniform(0.7, 1.4)) // 10 * 10)]
        items = [dict(item=i, qty=q, rate=p, amount=q * p) for i, q, p in rows]; total = sum(i["amount"] for i in items)
        dates = [str(start + timedelta(i)) for i in range(days)]
        bill_no = f"B{tag}"
        return dict(
            claim_id=f"W{tag}", submitted_on=str(end + timedelta(r.randint(1, 5))),
            patient=dict(name=name, age=r.randint(18, 80), gender=r.choice("MF"), phone=f"00000-{tag}", bank_account_ref=f"TEST-BANK-{tag}"),
            policy=dict(policy_no=f"TEST-{tag}", insured_name=name, start_date="2023-01-01", end_date="2027-12-31", sum_insured=500000),
            hospital=dict(name=f"Test Hospital {r.choice('ABCDEFGH')}", city="Hyderabad"),
            admission_form=dict(patient_name=name, admitted_on=str(start), complaint=ill, note=""),
            discharge_summary=dict(admitted_on=str(start), discharged_on=str(end), diagnosis=ill, treatment=treat, note=""),
            bill=dict(bill_no=bill_no, bill_date=str(end), patient_name=name, days_charged=days, items=items, total=total, note=""),
            medicine_record=[dict(date=d, given="As prescribed") for d in dates],
            nursing_chart=[dict(date=d, temperature_f=round(max(98.2, temp - i * r.uniform(.4, .9)), 1),
                                pulse=max(66, pulse - i * r.randint(1, 6))) for i, d in enumerate(dates)],
            lab_reports=[dict(date=str(start), test=lab, supports=ill)],
            hospital_ledger_copy=dict(bill_no=bill_no, total=total, source="Copy sent directly by the hospital"),
            claimed_amount=total, sample_marker=MARK)


class Fraudster:
    """Picks from a fixed list of fraud types and leans towards whatever got through last time."""
    TYPES = ["short_records", "reused_bill", "ghost_group", "same_bill_new_number", "extra_medicines", "copied_care_record"]

    def __init__(self, world: World):
        self.world, self.r = world, world.r
        self.weight = {t: 1.0 for t in self.TYPES}

    def learn(self, results: list[tuple[str, bool]]) -> None:
        for t in self.TYPES:
            mine = [caught for kind, caught in results if kind == t]
            if mine:
                self.weight[t] = 0.25 + 2 * (1 - sum(mine) / len(mine))

    def make(self, count: int, honest: list[dict], evenly: bool = False) -> list[tuple[str, dict]]:
        out, i = [], 0
        while len(out) < count:
            kind = self.TYPES[i % len(self.TYPES)] if evenly else self.r.choices(self.TYPES, [self.weight[t] for t in self.TYPES])[0]
            i += 1
            out += [(kind, c) for c in getattr(self, kind)(honest)]
        return out

    def short_records(self, honest):
        c = self.world._base()
        while c["bill"]["days_charged"] < 4: c = self.world._base()
        k = self.r.randint(1, c["bill"]["days_charged"] - 2)
        c["medicine_record"], c["nursing_chart"] = c["medicine_record"][:k], c["nursing_chart"][:k]
        return [c]

    def _like(self, honest):
        """A new person whose claim copies the bill lines of an earlier one."""
        old = self.r.choice(honest); c = self.world._base()
        while c["bill"]["days_charged"] != old["bill"]["days_charged"]: c = self.world._base()
        c["bill"]["items"] = [dict(i) for i in old["bill"]["items"]]
        for part, key in (("admission_form", "complaint"), ("discharge_summary", "diagnosis"), ("discharge_summary", "treatment")):
            c[part][key] = old[part][key]
        c["lab_reports"][0].update(test=old["lab_reports"][0]["test"], supports=old["lab_reports"][0]["supports"])
        c["bill"]["total"] = c["claimed_amount"] = c["hospital_ledger_copy"]["total"] = sum(i["amount"] for i in c["bill"]["items"])
        c["hospital"] = dict(old["hospital"]); c["submitted_on"] = "2026-12-20"
        return old, c

    def reused_bill(self, honest):
        old, c = self._like(honest); c["bill"]["bill_no"] = c["hospital_ledger_copy"]["bill_no"] = old["bill"]["bill_no"]; return [c]

    def same_bill_new_number(self, honest):
        return [self._like(honest)[1]]

    def ghost_group(self, honest):
        group = [self.world._base() for _ in range(3)]
        for c in group[1:]:
            c["patient"]["bank_account_ref"] = group[0]["patient"]["bank_account_ref"]
        return group

    def extra_medicines(self, honest):
        c = self.world._base(); World._medicine_qty(c, c["bill"]["days_charged"] + self.r.randint(2, 6)); return [c]

    def copied_care_record(self, honest):
        """The chart barely changes from day to day, as if one line was repeated."""
        c = self.world._base()
        for row in c["nursing_chart"]:
            row["temperature_f"], row["pulse"] = c["nursing_chart"][0]["temperature_f"], c["nursing_chart"][0]["pulse"] + self.r.randint(0, 1)
        return [c]


def as_claims(raw: list[dict]) -> list[Claim]:
    return [Claim.model_validate(c) for c in raw]
