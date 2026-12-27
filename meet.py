"""Prints one team discussion in the terminal:  python meet.py CA-035"""
import sys

from claimarena.llm import AIClient
from claimarena.loader import load_claims
from claimarena.network import Network
from claimarena.pattern import PatternModel
from claimarena.room import hold_meeting


def tell(event: str, d: dict) -> None:
    if event == "tool":
        print(f"  [{d['agent']} uses {d['tool']}: {d['result']}]")
    if event == "said":
        print(f"\n{d['speaker']} to {d['to']} ({d['before'] + ' -> ' if d['before'] else ''}{d['opinion']}): {d['text']}")
        print("".join(f"     {e['path']} = {e['value']}\n" for e in d["evidence"] if d["kind"] == "talk"), end="")
    if event == "verdict":
        print(f"\nDECISION: {d['action']}. {d['reason']} {d['needs']} {d['problem']}")


if __name__ == "__main__":
    wanted = sys.argv[1]
    claims = next(cs for cs in map(load_claims, ("practice", "exam2")) if any(c.claim_id == wanted for c in cs))
    ai = AIClient.from_env()
    hold_meeting(ai, next(c for c in claims if c.claim_id == wanted), Network(claims), pattern=PatternModel.load(), tell=tell)
    print(f"{ai.calls} AI calls, {ai.tokens_in} tokens in, {ai.tokens_out} out")
