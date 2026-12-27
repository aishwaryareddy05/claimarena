import pytest

from claimarena.loader import load_claims
from claimarena.network import Network
from claimarena.pattern import PatternModel, features
from claimarena.room import TEAM, Room, _papers, hold_meeting
from tests.test_team import fake_ai


def case(claim_id):
    claims = load_claims("exam2" if claim_id >= "CA-031" else "practice")
    return next(c for c in claims if c.claim_id == claim_id), Network(claims)


def opens(**opinions):
    return [{"says": f"I am {a}.", "shares": ["bill.secret"], "opinion": opinions.get(a.split()[0], "looks_fine")} for a in TEAM]


def says(opinion="looks_fine", **more):
    return {"to": "Everyone", "says": "Noted.", "opinion": opinion, **more}


KNEE = {"fact_a": "bill.items[4].item", "fact_b": "discharge_summary.treatment", "what": "The operation billed is not the one done."}
END = {"says": "We are done.", "document_needed": "operation note"}


def meet(claim_id, *replies):
    c, net = case(claim_id)
    return hold_meeting(fake_ai(*replies), c, net, workers=1)


def test_nobody_sees_the_whole_claim():
    c, _ = case("CA-035")
    papers = {a: _papers(c, a, []) for a in TEAM}
    assert "Knee replacement" in papers["Bill Reader"] and "Knee replacement" not in papers["Medical Reviewer"]
    assert "Gallbladder removal" in papers["Medical Reviewer"] and "Gallbladder removal" not in papers["Bill Reader"]
    for text in papers.values():
        assert c.patient.phone not in text and c.patient.bank_account_ref not in text and c.policy.policy_no not in text


def test_talking_brings_out_what_nobody_could_see_alone():
    r = meet("CA-035", *opens(), says("ask_hospital", clash=KNEE), *[says("ask_hospital")] * 3, END)
    assert r.verdict.action == "ask_for_document" and r.needs == "operation note" and "operation note" in r.message
    assert [s.before for s in r.talk if s.before] == ["looks_fine"] * 4


def test_whoever_is_asked_speaks_next():
    ask = says("looks_fine", to="Patient Defender", asks=True)
    r = meet("CA-032", *opens(), ask, *[says()] * 3, END)
    assert [s.speaker for s in r.talk[4:6]] == ["Bill Reader", "Patient Defender"]


def test_one_worried_agent_or_invented_facts_cannot_hold_up_an_honest_claim():
    made_up = {**KNEE, "fact_a": "bill.secret"}
    r = meet("CA-032", *opens(), says("ask_hospital", clash=made_up), *[says()] * 4, {"says": "I was wrong."}, END)
    assert r.verdict.action == "looks_fine" and not r.findings


def test_a_concern_dropped_on_a_guess_is_reopened():
    calm = [says()] * 4
    r = meet("CA-035", *opens(Medical="ask_hospital"), *calm, {"says": "It was a guess.", "clash": KNEE}, END)
    assert r.verdict.action == "ask_for_document" and any(s.speaker == "Team Lead" and s.asks for s in r.talk)
    r = meet("CA-039", *opens(Medical="ask_hospital"), *calm, {"says": "The note explains it.", "explained_by": "discharge_summary.note"}, END)
    assert r.verdict.action == "looks_fine"


def test_the_team_cannot_vote_away_the_strongest_warnings():
    for claim_id in ("CA-020", "CA-015"):  # a reused bill, and records for only 2 of 5 days
        r = meet(claim_id, *opens(), says(explained_by="discharge_summary.treatment"), *[says()] * 3, END)
        assert r.verdict.action == "send_to_investigator"


def test_a_typing_slip_the_rules_already_cleared_is_not_a_problem():
    slip = {"fact_a": "bill.patient_name", "fact_b": "patient.name", "what": "The names differ."}
    r = meet("CA-008", *opens(), says("ask_hospital", clash=slip), *[says("ask_hospital")] * 3, END)
    assert r.verdict.action == "looks_fine" and not any(t.warning for t in r.tools)


def test_if_the_ai_stops_the_claim_is_never_called_fine():
    down = RuntimeError("down")
    assert meet("CA-032", *[down] * 20).verdict.action == "check_by_hand"
    assert meet("CA-020", *[down] * 20).verdict.action == "send_to_investigator"


def test_the_trained_model_flags_a_trained_trick_and_not_an_honest_claim():
    model = PatternModel.load()
    for claim_id, alarm in (("CA-020", True), ("CA-001", False)):
        c, net = case(claim_id)
        assert (model.score(c, net)[0] > model.alarm) == alarm and len(features(c, net)) == len(model.weight)


def test_the_model_says_which_claim_matched_and_its_warning_needs_a_written_answer():
    from claimarena.live import Arena
    from claimarena.models import Claim
    from claimarena.world import Fraudster
    a = Arena(None, seed=5)
    fake = Claim.model_validate(Fraudster(a.world).same_bill_new_number(a.past)[0])
    net = Network(a.seen + [fake])
    ai = fake_ai(*opens(Link="investigate"), *[says()] * 4, {"says": "It was only a score."}, END)
    r = hold_meeting(ai, fake, net, pattern=PatternModel.load(), workers=1)
    warning = next(t.result for t in r.tools if t.tool == "Trained pattern model")
    assert any(o.claim_id in warning for o in a.seen) and r.verdict.action == "ask_for_document"
