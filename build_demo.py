"""Puts saved team discussions into the demo page:  python build_demo.py"""
import json
import os
from pathlib import Path

from claimarena.loader import load_claims

read = lambda name: json.loads(Path(f"results/{name}.json").read_text(encoding="utf-8"))
STOPPED, HONEST, FAILED = "Fakes the team stopped", "Honest people it protected", "Where it went wrong"
SHOW = [("exam2", "CA-049", STOPPED, "The test for the wrong illness", ""),
        ("exam2", "CA-035", STOPPED, "The wrong operation", ""),
        ("exam2", "CA-044", STOPPED, "The wrong patient", ""),
        ("fresh", 22, STOPPED, "Seven days of medicine in a four-day stay", ""),
        ("fresh", 34, STOPPED, "The copied bill", ""),
        ("practice", "CA-007", STOPPED, "Three people, one bank account", ""),
        ("practice", "CA-002", HONEST, "The shared phone number", ""),
        ("practice", "CA-019", HONEST, "A bill with the wrong month", "This claim was honest. The bill had a typing slip, so asking for a corrected bill was the right step."),
        ("exam2", "CA-039", FAILED, "An honest patient questioned without need", "This claim was honest. His fall and surgery are written in the discharge note, and the team should have accepted that."),
        ("fresh", 21, FAILED, "A fake that got through", "This claim was changed by the Fraudster: the bill charges for 4 days of medicine, but the record shows 5. Nobody compared the two.")]


LIVE_SERVER = "https://claimarena-live.onrender.com"  # the address of the public live server. Empty: the page only replays saved discussions


def training() -> dict:
    return {**read("training"), "rounds": read("rounds"), "evaluation": read("evaluation")}


def page(data: dict) -> str:
    text = Path(__file__).resolve().parent.joinpath("web/page.html").read_text(encoding="utf-8")
    return text.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"), 1)


def saved_cases() -> list[dict]:
    claims = {s: {c.claim_id: c.model_dump(mode="json") for c in load_claims(s)} for s in ("practice", "exam2")}
    rooms = {s: {r["claim_id"]: r for r in read(f"room_{s}")} for s in claims}
    fresh = {r["n"]: r for r in read("room_fresh")}
    out = []
    for source, key, group, title, after in SHOW:
        claim, r = (fresh[key]["claim"], fresh[key]["case"]) if source == "fresh" else (claims[source][key], rooms[source][key])
        p = claim["patient"]
        out.append(dict(group=group, title=title, after=after, name=p["name"], tools=r["tools"], talk=r["talk"],
                        brief=f"{'Woman' if p['gender'] == 'F' else 'Man'}, {p['age']}. Treated for {claim['discharge_summary']['diagnosis'].lower()}. The bill is ₹{claim['bill']['total']:,}.",
                        verdict=dict(action=r["verdict"]["action"], reason=r["verdict"]["reason"], votes=r["votes"], message=r["message"], problem=r["problem"])))
    return out


if __name__ == "__main__":
    Path("docs/index.html").write_text(page(dict(cases=saved_cases(), training=training(), server=os.getenv("CLAIMARENA_LIVE_SERVER", LIVE_SERVER))), encoding="utf-8")
