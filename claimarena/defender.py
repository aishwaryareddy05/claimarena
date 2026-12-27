"""Defender agent: looks for an innocent explanation for every finding.

cleared  - the records explain it
fixable  - probably a paperwork mistake, so ask for a corrected document
standing - no innocent explanation found
"""
from difflib import SequenceMatcher
from typing import Literal

from .evidence import cite
from .models import Claim, Evidence, Finding, Strict
from .network import Network

SMALL_SUM_ERROR = 0.02   # a total within 2% of its items looks like an adding slip
NAME_TYPO = 0.85         # similarity above this looks like a spelling slip


class Defence(Strict):
    finding: Finding
    status: Literal["cleared", "fixable", "standing"]
    reason: str
    evidence: list[Evidence] = []
    argued_by: Literal["rule", "ai"] = "rule"


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _family(c: Claim, network: Network) -> bool:
    """Both people must name each other, so one invented note is not enough."""
    others = network.same_phone(c)
    return bool(others) and all(o.patient.name in c.admission_form.note and c.patient.name in o.admission_form.note
                                for o in others)


def defend_one(c: Claim, f: Finding, all_codes: set[str], network: Network) -> Defence:
    def answer(status, reason, *paths):
        return Defence(finding=f, status=status, reason=reason, evidence=cite(c, *paths))

    if f.code == "SHARED_PHONE" and _family(c, network) and "COPIED_VITALS" not in all_codes:
        return answer("cleared", "Family members sharing a phone. Both admission forms name each other.",
                      "admission_form.note")
    if f.code == "SHARED_BANK" and _family(c, network) and "COPIED_VITALS" not in all_codes:
        return answer("cleared", "Family members sharing an account. Both admission forms name each other.",
                      "admission_form.note")
    if f.code == "AI_QUESTION":
        return answer("fixable", "There may be an ordinary reason, but it is not in the records. Ask the hospital.",
                      f.evidence[0].path)
    if f.code == "NAME_MISMATCH":
        names = [e.value for e in f.evidence]
        official = c.policy.insured_name
        odd = [n for n in names if n != official]
        if len(odd) == 1 and _similar(odd[0], official) >= NAME_TYPO:
            return answer("cleared", "Looks like a spelling slip. The other documents all match.",
                          "policy.insured_name", "admission_form.patient_name")
    if f.code == "BILL_TOTAL":
        items = sum(i.amount for i in c.bill.items)
        if abs(c.bill.total - items) <= SMALL_SUM_ERROR * items:
            return answer("fixable", "Small adding mistake. Ask for a corrected bill.", "bill.total")
    if f.code == "BILL_DATE" and not all_codes & {"MEDICINE_GAP", "NURSING_GAP"}:
        return answer("fixable", "The care records agree on the real dates. Ask for a corrected bill.",
                      "discharge_summary.admitted_on", "discharge_summary.discharged_on")
    if f.code == "MEDICINE_GAP" and "NURSING_GAP" not in all_codes:
        return answer("fixable", "The nursing chart covers the whole stay. Ask why the medicine record is short.",
                      "nursing_chart")
    if f.code == "NURSING_GAP" and "MEDICINE_GAP" not in all_codes:
        return answer("fixable", "Medicines were given on every day. Ask for the missing nursing page.",
                      "medicine_record")
    if f.code == "DAYS_CHARGED" and abs(c.bill.days_charged - c.stay_days) == 1:
        return answer("fixable", "One day's difference is often about how days are counted. Ask the hospital.",
                      "bill.days_charged")
    if f.code in {"CLAIM_AMOUNT", "LINE_MATH", "POLICY_DATES"}:
        return answer("fixable", "Could be a form-filling mistake. Ask for a correction.", f.evidence[0].path)
    return Defence(finding=f, status="standing", reason="No innocent explanation found in the records.")


def defend(c: Claim, findings: list[Finding], network: Network) -> list[Defence]:
    codes = {f.code for f in findings}
    return [defend_one(c, f, codes, network) for f in findings]
