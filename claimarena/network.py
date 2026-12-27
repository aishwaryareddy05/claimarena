"""Network agent: finds links between claims that each look normal alone."""
from collections import defaultdict

from .evidence import cite
from .models import Claim, Finding


def _vitals(c: Claim) -> tuple:
    return tuple((r.temperature_f, r.pulse) for r in c.nursing_chart)


def _shared_vitals(a: Claim, b: Claim) -> bool:
    # Two or more days with exactly the same readings, in the same order.
    n = min(len(a.nursing_chart), len(b.nursing_chart))
    return n >= 2 and _vitals(a)[:n] == _vitals(b)[:n]


class Network:
    """Holds every claim seen so far and answers 'who is this one linked to?'"""

    def __init__(self, claims: list[Claim]):
        self.claims = {c.claim_id: c for c in claims}
        self.by_phone, self.by_bank, self.by_bill = defaultdict(list), defaultdict(list), defaultdict(list)
        self.by_vitals = defaultdict(list)
        for c in claims:
            self.by_phone[c.patient.phone].append(c.claim_id)
            self.by_bank[c.patient.bank_account_ref].append(c.claim_id)
            self.by_bill[(c.hospital.name, c.bill.bill_no)].append(c.claim_id)
            self.by_vitals[_vitals(c)[:2]].append(c.claim_id)

    def others(self, index: dict, key, claim: Claim) -> list[Claim]:
        return [self.claims[i] for i in index[key] if i != claim.claim_id]

    def same_phone(self, c): return self.others(self.by_phone, c.patient.phone, c)
    def same_bank(self, c): return self.others(self.by_bank, c.patient.bank_account_ref, c)

    def same_vitals(self, c):
        return [o for o in self.others(self.by_vitals, _vitals(c)[:2], c) if _shared_vitals(c, o)]

    def earlier_same_bill(self, c):
        # Only the later claim is questioned. The first person to use a bill is not.
        return [o for o in self.others(self.by_bill, (c.hospital.name, c.bill.bill_no), c)
                if (o.submitted_on, o.claim_id) < (c.submitted_on, c.claim_id)]

    def investigate(self, c: Claim) -> list[Finding]:
        ids = lambda claims: ", ".join(o.claim_id for o in claims)
        found = []
        if other := self.same_phone(c):
            found.append(Finding(code="SHARED_PHONE", summary=f"Same phone number as {ids(other)}.",
                                 evidence=cite(c, "patient.phone")))
        if other := self.same_bank(c):
            found.append(Finding(code="SHARED_BANK", summary=f"Money goes to the same bank account as {ids(other)}.",
                                 evidence=cite(c, "patient.bank_account_ref")))
        if other := self.same_vitals(c):
            found.append(Finding(code="COPIED_VITALS",
                                 summary=f"Temperature and pulse are identical, day by day, to {ids(other)}.",
                                 evidence=cite(c, "nursing_chart")))
        if other := self.earlier_same_bill(c):
            found.append(Finding(code="REUSED_BILL", summary=f"This bill number was already used in {ids(other)}.",
                                 evidence=cite(c, "bill.bill_no")))
        return found
