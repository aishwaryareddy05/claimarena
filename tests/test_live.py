import json
from types import SimpleNamespace

import pytest

from claimarena.live import Arena, Edit, apply_edits
from claimarena.models import Claim
from claimarena.pipeline import review
from claimarena.network import Network
from tests.test_team import fake_ai

PLAN = {"trick": "wrong operation", "edits": [{"path": "bill.items.4.item", "value": "Cataract surgery"}]}


def test_new_honest_claims_pass_the_fixed_rules(tmp_path):
    a = Arena(None, seed=3, memory=tmp_path / "m.json", workers=1)
    raw = [Claim.model_validate(a.honest()) for _ in range(200)]
    actions = [review(c, Network([c])).verdict.action for c in raw]
    assert actions.count("send_to_investigator") == 0
    assert len({c.claim_id for c in raw}) == 200 and all("SYNTHETIC" in c.sample_marker for c in raw)


def test_only_listed_fields_can_change_and_the_bill_still_adds_up(tmp_path):
    raw = Arena(None, seed=3, memory=tmp_path / "m.json", workers=1).honest()
    new = apply_edits(raw, [Edit(path="bill.items.4.rate", value=99000)])
    assert new["bill"]["total"] == sum(i["amount"] for i in new["bill"]["items"]) == new["claimed_amount"]
    for bad in (Edit(path="sample_marker", value=""), Edit(path="patient.name", value="Real Person"),
                Edit(path="admission_form.admitted_on", value="soon"), Edit(path="bill.items.4.rate", value=-5),
                Edit(path="bill.note", value="x" * 999)):
        with pytest.raises(ValueError):
            apply_edits(raw, [bad])


def test_an_unusable_plan_is_sent_back_to_the_fraudster(tmp_path):
    bad = {"trick": "x", "edits": [{"path": "sample_marker", "value": "real"}]}
    a = Arena(fake_ai(bad, PLAN), seed=3, memory=tmp_path / "m.json", workers=1)
    before, fake, plan = a.invent_fake()
    assert plan.trick == "wrong operation" and before != fake and "SYNTHETIC" in fake["sample_marker"]


def team_says(*actions):
    """Stands in for the team room, which has its own tests."""
    left = list(actions)
    return lambda c, lessons=None, **_: SimpleNamespace(verdict=SimpleNamespace(action=left.pop(0)))


def test_a_lesson_is_kept_only_if_it_helps_and_harms_nobody(tmp_path):
    lesson = "Compare the billed operation with the recorded treatment."
    a = Arena(fake_ai(PLAN, {"lesson": lesson}), seed=3, memory=tmp_path / "m.json", workers=1)
    a.discuss = team_says("ask_for_document", *["looks_fine"] * 6)
    _, raw, plan = a.invent_fake()
    assert a.learn(Claim.model_validate(raw), plan)["kept"] and a.lessons == [lesson]
    assert json.loads((tmp_path / "m.json").read_text())["lessons"]


def test_a_lesson_that_troubles_honest_people_is_thrown_away(tmp_path):
    a = Arena(fake_ai(PLAN, {"lesson": "Suspect everyone."}), seed=3, memory=tmp_path / "m.json", workers=1)
    a.discuss = team_says("ask_for_document", "ask_for_document", *["looks_fine"] * 6)  # one honest claim is now questioned
    _, raw, plan = a.invent_fake()
    assert not a.learn(Claim.model_validate(raw), plan)["kept"] and a.lessons == []


def test_every_trained_trick_can_arrive_live(tmp_path):
    a = Arena(None, seed=3, memory=tmp_path / "m.json")
    kinds = {a.linked_fake()[1] for _ in range(60)}
    assert len(kinds) == 6 and len(a.seen) > 60


def test_both_ways_of_writing_a_place_in_a_list_are_understood(tmp_path):
    from claimarena.evidence import cite
    c = Claim.model_validate(Arena(None, seed=3, memory=tmp_path / "m.json").honest())
    assert cite(c, "bill.items[2].qty") == cite(c, "bill.items.2.qty")
    with pytest.raises(KeyError):
        cite(c, "bill.items[99].qty")


def test_whatever_a_visitor_changes_another_paper_still_tells_the_truth(tmp_path):
    a = Arena(None, seed=3, memory=tmp_path / "m.json")
    raw = a.for_visitor()
    assert str(raw["patient"]["age"]) in raw["discharge_summary"]["note"]
    new = apply_edits(raw, [Edit(path="bill.items.4.rate", value=raw["bill"]["items"][4]["rate"] + 25000)], keep_ledger=True)
    assert new["bill"]["total"] == raw["bill"]["total"] + 25000 and new["hospital_ledger_copy"] == raw["hospital_ledger_copy"]


def test_a_public_server_stops_at_its_limits():
    import live_app
    clock = [1_800_000_000.0]
    limits = live_app.Limits(now=lambda: clock[0])
    assert all(limits.refuse("a", 0) == "" for _ in range(live_app.CLAIMS_AN_HOUR_EACH))
    assert "this hour" in limits.refuse("a", 0) and limits.refuse("b", 0) == ""
    assert "Today's limit" in limits.refuse("c", live_app.AI_CALLS_A_DAY)
    limits.claims = live_app.CLAIMS_A_DAY
    assert "Today's limit" in limits.refuse("d", 0)
    clock[0] += 86400
    assert limits.refuse("a", 5000) == ""
