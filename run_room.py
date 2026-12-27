"""Holds a team discussion for every claim in a set:  python run_room.py exam2
Finished claims are saved one by one, so it can be stopped and started again. Results: results/room_<set>.json"""
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from claimarena.llm import AIClient
from claimarena.loader import load_claims
from claimarena.network import Network
from claimarena.pattern import PatternModel
from claimarena.room import hold_meeting
from claimarena.scoring import answer_key


def main(split: str, at_once: int = 8) -> None:
    out = Path(f"results/room_{split}.json"); out.parent.mkdir(exist_ok=True)
    done = {r["claim_id"]: r for r in json.loads(out.read_text(encoding="utf-8"))} if out.exists() else {}
    claims, key, lock = load_claims(split), answer_key(), threading.Lock()
    net, pattern = Network(claims), PatternModel.load()

    def one(c):
        ai, start = AIClient.from_env(), time.time()
        case = hold_meeting(ai, c, net, pattern=pattern).model_dump(mode="json")
        case["used"] = dict(calls=ai.calls, tokens_in=ai.tokens_in, tokens_out=ai.tokens_out, seconds=round(time.time() - start))
        with lock:
            done[c.claim_id] = case
            out.write_text(json.dumps([done[i.claim_id] for i in claims if i.claim_id in done], indent=1, ensure_ascii=False), encoding="utf-8")
            print(c.claim_id, key[c.claim_id]["truth"], case["verdict"]["action"], key[c.claim_id]["expected_action"], f"{len(case['talk'])} messages", case["used"], case["problem"], flush=True)

    with ThreadPoolExecutor(at_once) as pool:
        list(pool.map(one, [c for c in claims if c.claim_id not in done]))
    rows = [(key[i], r["verdict"]["action"]) for i, r in done.items()]
    count = lambda truth, want: sum(k["truth"] == truth and want(k, a) for k, a in rows)
    print(f"Fakes stopped {count('fake', lambda k, a: a != 'looks_fine')} of {count('fake', lambda k, a: True)}. Honest people sent to an investigator "
          f"{count('honest', lambda k, a: a == 'send_to_investigator')}, questioned without need {count('honest', lambda k, a: a != 'looks_fine' and k['expected_action'] == 'looks_fine')} "
          f"of {count('honest', lambda k, a: True)}.")


if __name__ == "__main__":
    main(sys.argv[1])
