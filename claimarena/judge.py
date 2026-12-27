"""Judge: weighs both sides with fixed, readable rules. It can never reject a claim."""
from typing import Literal

from .defender import Defence
from .models import Strict

Action = Literal["looks_fine", "ask_for_document", "send_to_investigator", "check_by_hand"]


class Verdict(Strict):
    action: Action
    reason: str


def judge(defences: list[Defence], ai_finished: bool = True) -> Verdict:
    standing = [d for d in defences if d.status == "standing"]
    fixable = [d for d in defences if d.status == "fixable"]
    if standing:
        return Verdict(action="send_to_investigator", reason=" ".join(d.finding.summary for d in standing))
    if fixable:
        return Verdict(action="ask_for_document", reason=" ".join(d.reason for d in fixable))
    if not ai_finished:  # an unfinished check must never look like a clean result
        return Verdict(action="check_by_hand", reason="The AI check did not finish. A person should read this claim.")
    if defences:
        return Verdict(action="looks_fine", reason=" ".join(d.reason for d in defences))
    return Verdict(action="looks_fine", reason="All records agree.")
