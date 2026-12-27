from evaluate import discussions, facts_known, facts_said, score_steps


def test_money_and_dates_are_read_the_same_way_in_messages_and_claims():
    assert facts_said("Rs 76,100 on 21 September") == {"76100", "9-21"}
    d = discussions()[0]
    known = facts_known(d)
    assert str(d["claim"]["bill"]["total"]) in known and "99999999" not in known


def test_the_step_scores_match_the_published_results():
    data = discussions()
    s = score_steps(data)
    assert len(data) == 76 and s["total"] == {"fakes": 40, "honest": 34}
    assert s["steps"]["4. Final advice is not 'looks fine'"] == {"fakes": 38, "honest": 1}


def test_standard_scores_by_hand():
    from evaluate import metrics
    m = metrics([(True, True)] * 3 + [(True, False)] + [(False, True)] + [(False, False)] * 5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (3, 1, 1, 5)
    assert m["accuracy"] == 0.8 and m["precision"] == m["recall"] == m["f1"] == 0.75
