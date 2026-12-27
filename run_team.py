"""Run every agent:  python run_team.py            (practice claims)
                     python run_team.py --exam     (first final test)
                     python run_team.py --exam2    (second final test, new claims)
Uses an AI model if you have run connect_ai.py. Otherwise it uses rules only."""
import argparse
import json
import sys
import time
from itertools import count
from pathlib import Path

from claimarena.llm import AIClient, AIUnavailable
from claimarena.loader import load_claims
from claimarena.pipeline import review_all
from claimarena.scoring import score

WORDS = {"looks_fine": "Looks fine", "ask_for_document": "Ask for a document", "send_to_investigator": "INVESTIGATE", "check_by_hand": "CHECK BY HAND"}


def line(label, s):
    fakes, honest = len(s.fakes_caught) + len(s.fakes_missed), len(s.honest_flagged) + len(s.honest_cleared)
    print(f"  {label:<34} fakes caught {len(s.fakes_caught)}/{fakes}   honest people suspected {len(s.honest_flagged)}/{honest}")


def show_talk(claim_id: str) -> None:
    for name in ("practice_ai", "practice", "exam_ai", "exam2_ai", "exam", "exam2"):
        path = Path(f"results/{name}.json")
        for case in json.loads(path.read_text(encoding="utf-8")) if path.exists() else []:
            if case["claim_id"] == claim_id and case.get("talk"):
                print(f"\nCONVERSATION ABOUT {claim_id}  (from results/{name}.json)\n")
                for t in case["talk"]:
                    print(f"{t['speaker']} to {t['to']}{' [AI]' if t['by'] == 'ai' else ''}:\n    {t['text']}{chr(10) + '    -> ' + t['outcome'] if t['outcome'] else ''}\n")
                return
    print(f"No saved conversation for {claim_id}. Run  python run_team.py  first.")


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--exam", action="store_true")
    p.add_argument("--exam2", action="store_true")
    p.add_argument("--talk", metavar="CLAIM", help="show the agents' conversation for one claim, such as CA-015, from the last run")
    args = p.parse_args(); split = "exam2" if args.exam2 else "exam" if args.exam else "practice"
    if args.talk:
        return show_talk(args.talk.upper())
    claims, ai = load_claims(split), AIClient.from_env()
    start, number = time.time(), count(1)
    if ai:
        print(f"\nChecking the connection to {ai.model} ...", flush=True)
        try:
            ai.check()
        except AIUnavailable as error:
            sys.exit(f"Could not reach the AI model, so nothing was run.\n{error}")
        print(f"Connected. The AI is reading {len(claims)} claims, a few at a time.", flush=True)

    def progress(case):
        if ai:
            print(f"  {next(number):>2} of {len(claims)} done  ({case.claim_id}, {time.time() - start:.0f}s){'' if case.ai_used and not case.warnings else '  AI FAILED, rules used'}", flush=True)

    cases = review_all(claims, ai, on_done=progress)
    print(f"\nCLAIMARENA ({split} claims, {'AI model ' + ai.model if ai else 'rules only, no AI model connected'})\n")
    for c, case in zip(claims, cases):
        print(f"{c.claim_id}  {c.patient.name:<18} {WORDS[case.verdict.action]:<20} {case.verdict.reason}")
        for w in case.warnings:
            print("        warning:", w)
    actions = {c.claim_id: c.verdict.action for c in cases}
    line_det = score({c.claim_id: any(f.code not in ("SHARED_PHONE", "SHARED_BANK", "COPIED_VITALS", "REUSED_BILL") for f in c.findings) for c in cases})
    line_net = score({c.claim_id: bool(c.findings) for c in cases})
    final = score({k: v == "send_to_investigator" for k, v in actions.items()}, actions)
    if ai:
        for c in cases:
            for f in (f for f in c.findings if f.found_by == "ai"):
                print(f"AI finding in {c.claim_id}: {f.summary}  [{', '.join(e.path for e in f.evidence)}]")
        print(f"\nAI answered fully for {sum(c.ai_used and not c.warnings for c in cases)} of {len(cases)} claims in {time.time() - start:.0f} seconds.")
    print("\nSCORE")
    line("Detective alone", line_det); line("+ Network", line_net); line("+ Defender and Judge", final)
    fakes = final.fakes_caught + final.fakes_missed
    stopped = [i for i in fakes if actions[i] != "looks_fine"]
    asked = [i for i in final.honest_cleared if actions[i] == "ask_for_document"]
    print(f"  Fakes not waved through (asked or investigated): {len(stopped)}/{len(fakes)}   Honest people asked for a document: {len(asked)}")
    print(f"  Exactly the right action: {final.right_action}/{len(cases)}   Waved through: {', '.join(i for i in fakes if i not in stopped) or 'none'}\n")
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{split}{'_ai' if ai else ''}.json").write_text(json.dumps([c.model_dump(mode="json") for c in cases], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
