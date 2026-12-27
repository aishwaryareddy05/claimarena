"""Compares results with the answer key. This is the only file that reads the answers."""
import json
from dataclasses import dataclass, field

from .loader import DATA


@dataclass
class Score:
    fakes_caught: list[str] = field(default_factory=list)
    fakes_missed: list[str] = field(default_factory=list)
    honest_flagged: list[str] = field(default_factory=list)
    honest_cleared: list[str] = field(default_factory=list)
    right_action: int = 0


def answer_key() -> dict[str, dict]:
    return {k["claim_id"]: k for k in json.loads((DATA / "answer_key.json").read_text(encoding="utf-8"))}


def score(flagged: dict[str, bool], actions: dict[str, str] | None = None) -> Score:
    """flagged: claim_id -> was it sent on as suspicious? actions: claim_id -> the Judge's choice."""
    key, s = answer_key(), Score()
    for claim_id, alert in flagged.items():
        if key[claim_id]["truth"] == "fake":
            (s.fakes_caught if alert else s.fakes_missed).append(claim_id)
        else:
            (s.honest_flagged if alert else s.honest_cleared).append(claim_id)
        s.right_action += bool(actions) and actions[claim_id] == key[claim_id]["expected_action"]
    return s
