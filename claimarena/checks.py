"""Exact checks on ONE claim. Dates and sums belong in code, not in an AI model."""
from collections.abc import Callable

from .evidence import cite
from .models import Claim, Finding

MAX_DAYS_TO_BILL = 7  # a bill dated up to a week after discharge is normal


def bill_adds_up(c: Claim) -> Finding | None:
    items_total = sum(i.amount for i in c.bill.items)
    if items_total == c.bill.total:
        return None
    paths = [f"bill.items.{n}.amount" for n in range(len(c.bill.items))]
    return Finding(code="BILL_TOTAL",
                   summary=f"Bill items add up to Rs {items_total:,}, but the total says Rs {c.bill.total:,}.",
                   evidence=cite(c, "bill.total", *paths))


def bill_lines_multiply(c: Claim) -> Finding | None:
    wrong = [n for n, i in enumerate(c.bill.items) if i.qty * i.rate != i.amount]
    if not wrong:
        return None
    return Finding(code="LINE_MATH",
                   summary="A bill line is not quantity times rate.",
                   evidence=cite(c, *[f"bill.items.{n}" for n in wrong]))


def claim_matches_bill(c: Claim) -> Finding | None:
    if c.claimed_amount == c.bill.total:
        return None
    return Finding(code="CLAIM_AMOUNT",
                   summary="The amount claimed is different from the bill total.",
                   evidence=cite(c, "claimed_amount", "bill.total"))


def days_charged_match_stay(c: Claim) -> Finding | None:
    if c.bill.days_charged == c.stay_days:
        return None
    return Finding(code="DAYS_CHARGED",
                   summary=f"Bill charges {c.bill.days_charged} days for a {c.stay_days}-day stay.",
                   evidence=cite(c, "bill.days_charged", "discharge_summary.admitted_on",
                                 "discharge_summary.discharged_on"))


def _days_covered(c: Claim, field: str) -> int:
    d = c.discharge_summary
    return len({r.date for r in getattr(c, field) if d.admitted_on <= r.date <= d.discharged_on})


def medicines_cover_stay(c: Claim) -> Finding | None:
    covered = _days_covered(c, "medicine_record")
    if covered >= c.stay_days:
        return None
    return Finding(code="MEDICINE_GAP",
                   summary=f"Medicines are recorded on {covered} of {c.stay_days} days.",
                   evidence=cite(c, "medicine_record", "discharge_summary.admitted_on",
                                 "discharge_summary.discharged_on"))


def nursing_covers_stay(c: Claim) -> Finding | None:
    covered = _days_covered(c, "nursing_chart")
    if covered >= c.stay_days:
        return None
    return Finding(code="NURSING_GAP",
                   summary=f"The nursing chart covers {covered} of {c.stay_days} days.",
                   evidence=cite(c, "nursing_chart", "discharge_summary.admitted_on",
                                 "discharge_summary.discharged_on"))


def bill_date_makes_sense(c: Claim) -> Finding | None:
    gap = (c.bill.bill_date - c.discharge_summary.discharged_on).days
    if 0 <= gap <= MAX_DAYS_TO_BILL:
        return None
    when = f"{-gap} days before" if gap < 0 else f"{gap} days after"
    return Finding(code="BILL_DATE", summary=f"The bill is dated {when} discharge.",
                   evidence=cite(c, "bill.bill_date", "discharge_summary.discharged_on"))


def names_match(c: Claim) -> Finding | None:
    paths = ["patient.name", "policy.insured_name", "admission_form.patient_name", "bill.patient_name"]
    evidence = cite(c, *paths)
    if len({" ".join(e.value.lower().split()) for e in evidence}) == 1:
        return None
    return Finding(code="NAME_MISMATCH", summary="The patient's name is not the same on every document.",
                   evidence=evidence)


def policy_was_active(c: Claim) -> Finding | None:
    if c.policy.start_date <= c.discharge_summary.admitted_on <= c.policy.end_date:
        return None
    return Finding(code="POLICY_DATES", summary="The patient was admitted outside the policy dates.",
                   evidence=cite(c, "policy.start_date", "policy.end_date", "discharge_summary.admitted_on"))


ALL_CHECKS: list[Callable[[Claim], Finding | None]] = [
    bill_adds_up, bill_lines_multiply, claim_matches_bill, days_charged_match_stay,
    medicines_cover_stay, nursing_covers_stay, bill_date_makes_sense, names_match, policy_was_active,
]
