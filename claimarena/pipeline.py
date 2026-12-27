"""Runs the whole live desk: Detective, Network, Defender, Judge."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from .ai_agents import OUTCOME, ai_defend, ai_investigate
from .defender import Defence, defend
from .detective import investigate
from .judge import Verdict, judge
from .letter import draft
from .llm import AIClient, AIUnavailable
from .models import Claim, Finding, Strict, Turn
from .network import Network

if TYPE_CHECKING:  # only the practice rounds need this heavier package
    from .learned import LearnedDetector


CLOSING = {"check_by_hand": "The AI check did not finish, so I cannot say this claim is fine. A person should read it.",
           "looks_fine": "Nothing unexplained is left. I advise that this claim looks fine.",
           "ask_for_document": "This looks like a paperwork problem. I advise asking for a corrected document.",
           "send_to_investigator": "At least one point has no innocent explanation. I advise sending it to an investigator."}
AI_AT_ONCE = 5  # claims sent to the AI at the same time


class _Log(list):
    """The conversation so far. Each message is also passed on as it happens, so a screen can show it live."""

    def __init__(self, on_turn: Callable[[Turn], None] | None = None):
        super().__init__()
        self.on_turn = on_turn

    def append(self, turn: Turn) -> None:
        super().append(turn)
        if self.on_turn:
            self.on_turn(turn)


def _try_twice(step: Callable[[list[Turn]], list], on_turn: Callable[[Turn], None] | None = None) -> tuple[list, list[Turn]]:
    """Runs an AI step, and once more if the service fails. Messages from a failed try are not kept."""
    for last in (False, True):
        said: list[Turn] = _Log(on_turn)
        try:
            return step(said), said
        except AIUnavailable:
            if last:
                raise


class CaseFile(Strict):
    claim_id: str
    findings: list[Finding]
    defences: list[Defence]
    verdict: Verdict
    ai_used: bool = False
    warnings: list[str] = []
    talk: list[Turn] = []
    message: str = ""


def review(c: Claim, network: Network, ai: AIClient | None = None, learned: LearnedDetector | None = None,
           lessons: list[str] | None = None, on_turn: Callable[[Turn], None] | None = None,
           at_once: bool = False) -> CaseFile:
    tell = on_turn or (lambda turn: None)
    own, links = investigate(c), network.investigate(c)
    findings = own + links
    talk = [Turn(speaker="Detective", to="Defender", text=f.summary, by="rule", evidence=f.evidence) for f in own] or [
        Turn(speaker="Detective", to="Judge", text="The sums, dates, names and care records all agree.", by="rule")]
    talk += [Turn(speaker="Network", to="Defender", text=f.summary, by="rule", evidence=f.evidence) for f in links] or [
        Turn(speaker="Network", to="Judge", text="I found no suspicious links to other claims.", by="rule")]
    for turn in talk:
        tell(turn)
    warnings, ai_used = [], False
    if learned and (extra := learned.investigate(c, network)):
        findings.append(extra)
        talk.append(Turn(speaker="Detective", to="Defender", text=extra.summary, by="rule", evidence=extra.evidence))
    if ai:
        try:
            extra_findings, said = _try_twice(lambda log: ai_investigate(ai, c, findings, log, lessons, at_once), on_turn)
            findings, talk = findings + extra_findings, talk + said
            ai_used = True
        except AIUnavailable as error:
            warnings.append(f"AI Detective unavailable, rules only: {error}")
    defences = defend(c, findings, network)
    for d in defences:
        talk.append(Turn(speaker="Defender", to="Judge", text=d.reason, by="rule", evidence=d.evidence, outcome=OUTCOME[d.status]))
        tell(talk[-1])
    if ai and ai_used:
        try:
            defences, said = _try_twice(lambda log: ai_defend(ai, c, defences, log), on_turn)
            talk += said
        except AIUnavailable as error:
            warnings.append(f"AI Defender unavailable, rules only: {error}")
    verdict = judge(defences, ai_finished=ai is None or ai_used)
    talk.append(Turn(speaker="Judge", to="Claims officer", text=CLOSING[verdict.action], by="rule"))
    tell(talk[-1])
    return CaseFile(claim_id=c.claim_id, findings=findings, defences=defences, verdict=verdict,
                    ai_used=ai_used, warnings=warnings, talk=talk, message=draft(c, findings, verdict))


def review_all(claims: list[Claim], ai=None, learned=None,
               on_done: Callable[[CaseFile], None] = lambda case: None) -> list[CaseFile]:
    network = Network(claims)

    def one(c: Claim) -> CaseFile:
        case = review(c, network, ai, learned)
        on_done(case)
        return case

    if not ai:
        return [one(c) for c in claims]
    with ThreadPoolExecutor(AI_AT_ONCE) as pool:
        return list(pool.map(one, claims))  # results keep the order of the claims
