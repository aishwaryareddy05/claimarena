import json

import pytest
from pydantic import ValidationError

from claimarena.detective import investigate
from claimarena.evidence import cite, is_grounded
from claimarena.loader import DATA, load_claims
from claimarena.models import Claim, Evidence, Finding


@pytest.fixture
def clean():
    """A claim with no problems. Each test breaks one thing in a copy."""
    return next(c for c in load_claims() if c.patient.name == "Suresh Demo").model_dump(mode="json")


def codes(raw):
    return {f.code for f in investigate(Claim.model_validate(raw))}


def test_clean_claim_has_no_findings(clean):
    assert codes(clean) == set()


@pytest.mark.parametrize("code,break_it", [
    ("BILL_TOTAL", lambda c: (c["bill"].update(total=c["bill"]["total"] + 1), c.update(claimed_amount=c["bill"]["total"]))),
    ("CLAIM_AMOUNT", lambda c: c.update(claimed_amount=1)),
    ("LINE_MATH", lambda c: c["bill"]["items"][0].update(qty=99)),
    ("DAYS_CHARGED", lambda c: c["bill"].update(days_charged=9)),
    ("MEDICINE_GAP", lambda c: c["medicine_record"].pop()),
    ("NURSING_GAP", lambda c: c["nursing_chart"].pop()),
    ("BILL_DATE", lambda c: c["bill"].update(bill_date="2026-01-01")),
    ("NAME_MISMATCH", lambda c: c["bill"].update(patient_name="Someone Else")),
    ("POLICY_DATES", lambda c: c["policy"].update(end_date="2024-01-01")),
])
def test_each_check_finds_only_its_own_problem(clean, code, break_it):
    break_it(clean)
    assert codes(clean) == {code}


def test_repeated_dates_do_not_hide_a_gap(clean):
    clean["medicine_record"][1]["date"] = clean["medicine_record"][0]["date"]
    assert codes(clean) == {"MEDICINE_GAP"}


def test_bill_a_few_days_late_is_normal(clean):
    clean["bill"]["bill_date"] = "2026-11-10"
    assert codes(clean) == set()


def test_invented_evidence_is_rejected(clean):
    c = Claim.model_validate(clean)
    make = lambda ev: Finding(code="X", summary="x", evidence=ev)
    assert is_grounded(c, make(cite(c, "bill.total")))
    assert not is_grounded(c, make([Evidence(path="bill.total", value=1)]))
    assert not is_grounded(c, make([Evidence(path="bill.secret", value=1)]))
    assert not is_grounded(c, make([]))


def test_unknown_field_is_rejected(clean):
    clean["is_fake"] = True
    with pytest.raises(ValidationError):
        Claim.model_validate(clean)


def test_claim_files_do_not_leak_answers():
    answer_fields = {"truth", "type", "expected_action", "why", "key_evidence", "split"}
    for name in ("practice", "exam"):
        for c in json.loads((DATA / f"{name}_claims.json").read_text(encoding="utf-8")):
            assert not answer_fields & set(c)
