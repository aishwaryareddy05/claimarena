"""Scores each agent and each step, not only the final decision:  python evaluate.py
Reads the saved discussions of the final version, so it needs no AI key and costs nothing."""
import json
import re
from datetime import date, timedelta
from pathlib import Path

from claimarena.loader import load_claims
from claimarena.room import TEAM
from claimarena.scoring import answer_key

MONTHS = "January February March April May June July August September October November December".split()
FINE = "looks_fine"


def discussions() -> list[dict]:
    """Every saved discussion with its claim and the right answer."""
    key, out = answer_key(), []
    for split in ("practice", "exam2"):
        claims = {c.claim_id: c.model_dump(mode="json") for c in load_claims(split)}
        for r in json.loads(Path(f"results/room_{split}.json").read_text(encoding="utf-8")):
            k = key[r["claim_id"]]
            out.append(dict(set=split, fake=k["truth"] == "fake", worry=k["expected_action"] != FINE, claim=claims[r["claim_id"]], case=r))
    for r in json.loads(Path("results/room_fresh.json").read_text(encoding="utf-8")):
        out.append(dict(set="new", fake=r["kind"] != "honest", worry=r["kind"] != "honest", claim=r["claim"], case=r["case"]))
    return out


def facts_said(text: str) -> set[str]:
    """Money and dates in a message, written one way: 'Rs 76,100' -> '76100', '21 September' -> '9-21'."""
    money = {re.sub(r"\D", "", m) for m in re.findall(r"(?:\bRs\.?|₹)\s?(\d[\d,]*)", text, re.I)}
    dates = {f"{MONTHS.index(m) + 1}-{int(d)}" for d, m in re.findall(rf"\b(\d{{1,2}}) ({'|'.join(MONTHS)})\b", text)}
    return money | dates


def facts_known(d: dict) -> set[str]:
    """Every number and date in the claim and the tool results, plus what follows from them by simple sums or by counting days."""
    c = d["claim"]
    text = json.dumps(c) + json.dumps(d["case"]["tools"])
    numbers = set(re.findall(r"\d+", re.sub(r"(?<=\d),(?=\d{3})", "", text)))
    total, ledger, lines = c["bill"]["total"], c["hospital_ledger_copy"]["total"], sum(i["amount"] for i in c["bill"]["items"])
    numbers |= {str(n) for n in (lines, abs(total - ledger), abs(total - lines))}
    dates = {date.fromisoformat(t) for t in re.findall(r"\d{4}-\d\d-\d\d", text)}
    start, end = date.fromisoformat(c["discharge_summary"]["admitted_on"]), date.fromisoformat(c["discharge_summary"]["discharged_on"])
    dates |= {start + timedelta(n) for n in range((end - start).days + 1)}
    return numbers | {f"{x.month}-{x.day}" for x in dates}


def metrics(pairs: list[tuple[bool, bool]]) -> dict:
    """Standard scores from (needs a closer look, was flagged) pairs."""
    tp, fn = sum(n and f for n, f in pairs), sum(n and not f for n, f in pairs)
    fp, tn = sum(f and not n for n, f in pairs), sum(not n and not f for n, f in pairs)
    precision, recall = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=round((tp + tn) / len(pairs), 3), precision=round(precision, 3), recall=round(recall, 3), f1=round(f1, 3))


def score_standard(data: list[dict]) -> dict:
    """The same scores for the whole team and for each agent, before and after talking."""
    team = lambda rows: metrics([(d["worry"], d["case"]["verdict"]["action"] != FINE) for d in rows])
    opinions = lambda d, a: [m["opinion"] for m in d["case"]["talk"] if m["speaker"] == a and m["opinion"]]
    return dict(team_all=team(data), team_new=team([d for d in data if d["set"] == "new"]),
                tools_all=metrics([(d["worry"], any(t["warning"] for t in d["case"]["tools"])) for d in data]),
                agents={a: dict(before=metrics([(d["worry"], opinions(d, a)[0] != FINE) for d in data]),
                                after=metrics([(d["worry"], opinions(d, a)[-1] != FINE) for d in data])) for a in TEAM})


def score_agents(data: list[dict]) -> dict:
    out = {}
    for agent in TEAM:
        s = dict(first_right=0, final_right=0, talks=0, said=0, made_up=0, examples=[], better=0, worse=0, first_to_worry=0, false_worry=0, honest=0)
        for d in data:
            mine = [m for m in d["case"]["talk"] if m["speaker"] == agent and m["opinion"]]
            right = lambda opinion: (opinion != FINE) == d["worry"]
            first, final = right(mine[0]["opinion"]), right(mine[-1]["opinion"])
            s["talks"] += 1; s["first_right"] += first; s["final_right"] += final
            s["better"] += final and not first; s["worse"] += first and not final
            if not d["worry"]:
                s["honest"] += 1; s["false_worry"] += any(m["opinion"] != FINE for m in mine)
            known = facts_known(d)
            for m in mine:
                facts = facts_said(m["text"]); wrong = facts - known
                s["said"] += len(facts); s["made_up"] += len(wrong)
                if wrong:
                    s["examples"].append(dict(claim=d["claim"]["claim_id"], facts=sorted(wrong), text=m["text"]))
        for d in data:
            if d["fake"]:
                s["first_to_worry"] += next((m["speaker"] for m in d["case"]["talk"] if m["opinion"] not in ("", FINE)), "") == agent
        out[agent] = s
    return out


def score_steps(data: list[dict]) -> dict:
    fakes, honest = [d for d in data if d["fake"]], [d for d in data if not d["worry"]]
    warned = lambda d: any(t["warning"] for t in d["case"]["tools"])
    openings = lambda d: sum(m["opinion"] != FINE for m in d["case"]["talk"][:4])
    votes = lambda d: sum(v != FINE for v in d["case"]["votes"].values())
    stopped = lambda d: d["case"]["verdict"]["action"] != FINE
    lead = lambda d: any(m["speaker"] == "Team Lead" and m["asks"] for m in d["case"]["talk"])
    count = lambda f: dict(fakes=sum(map(f, fakes)), honest=sum(map(f, honest)))
    return dict(total=dict(fakes=len(fakes), honest=len(honest)),
                steps={"1. A tool gives a warning": count(warned), "2. At least one agent worries before talking": count(lambda d: openings(d) >= 1),
                       "   Two or more worry before talking": count(lambda d: openings(d) >= 2),
                       "3. Two or more worry after talking": count(lambda d: votes(d) >= 2), "4. Final advice is not 'looks fine'": count(stopped)},
                only_by_talking=sum(stopped(d) and not warned(d) and openings(d) == 0 for d in fakes),
                lead_stepped_in=sum(map(lead, data)),
                failures=[dict(claim=d["claim"]["claim_id"], set=d["set"], fake=d["fake"], tool=warned(d), before=openings(d), after=votes(d), advice=d["case"]["verdict"]["action"])
                          for d in data if stopped(d) != d["worry"]])


def main() -> None:
    data = discussions()
    result = dict(discussions=len(data), agents=score_agents(data), standard=score_standard(data), **score_steps(data))
    Path("results/evaluation.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    n = len(data)
    print(f"{n} discussions of the final version\n")
    print(f"{'Agent':18}{'Right before':>14}{'Right after':>13}{'Better/worse':>14}{'First to worry':>16}{'Worried about honest':>22}{'Facts not in claim':>20}")
    for a, s in result["agents"].items():
        print(f"{a:18}{s['first_right']:>10}/{n}{s['final_right']:>10}/{n}{s['better']:>9}/{s['worse']}{s['first_to_worry']:>14}{s['false_worry']:>18}/{s['honest']}{s['made_up']:>15}/{s['said']}")
    t = result["total"]
    print(f"\n{'Step':46}{'Fakes':>8}{'Honest':>9}")
    for step, c in result["steps"].items():
        print(f"{step:46}{c['fakes']:>5}/{t['fakes']}{c['honest']:>6}/{t['honest']}")
    m = result["standard"]
    print(f"\n{'Standard scores':34}{'TP':>4}{'FP':>4}{'FN':>4}{'TN':>4}{'Accuracy':>10}{'Precision':>11}{'Recall':>8}{'F1':>7}")
    rows = [("Team, new claims only", m["team_new"]), ("Team, all claims", m["team_all"]), ("Fixed checks and model alone, all", m["tools_all"])]
    rows += [(f"{a}, {when} talking", m["agents"][a][when]) for a in TEAM for when in ("before", "after")]
    for name, r in rows:
        print(f"{name:34}{r['tp']:>4}{r['fp']:>4}{r['fn']:>4}{r['tn']:>4}{r['accuracy']:>10.1%}{r['precision']:>11.1%}{r['recall']:>8.1%}{r['f1']:>7.1%}")
    print(f"\nFakes found only by talking: {result['only_by_talking']}. Team Lead stepped in: {result['lead_stepped_in']} times.\nWrong final advice:")
    for f in result["failures"]:
        print("  ", f)


if __name__ == "__main__":
    main()
