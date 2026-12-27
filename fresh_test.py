"""Tests the team on claims nobody has seen:  python fresh_test.py results/room_fresh.json 12
Makes 12 fakes invented by the AI Fraudster, 12 with trained patterns and 12 honest claims. No lessons are used or written.
Finished claims are saved one by one, so it can be stopped and started again."""
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from claimarena.live import Arena
from claimarena.llm import AIClient, AIUnavailable
from claimarena.models import Claim


def main(file: str, each: int, at_once: int = 8, first_seed: int = 70000) -> None:
    out, lock = Path(file), threading.Lock()
    rows = {r["n"]: r for r in json.loads(out.read_text(encoding="utf-8"))} if out.exists() else {}
    jobs = [(n, ("invented", "pattern", "honest")[n % 3]) for n in range(each * 3) if n not in rows]

    def one(job):
        n, kind = job
        start, arena = time.time(), Arena(AIClient.from_env(), seed=first_seed + n, memory=Path(f"/no-lessons/{n}"))
        with lock:  # tell the Fraudster what was already tried
            arena.state["history"] = [dict(kind="fake", trick=r["trick"], stopped=r["action"] != "looks_fine") for r in rows.values() if r["kind"] == "invented"]
        try:
            changes = []
            if kind == "invented":
                _, raw, plan = arena.invent_fake()
                trick, changes = plan.trick, [e.model_dump() for e in plan.edits]
            else:
                raw, trick = arena.linked_fake() if kind == "pattern" else (arena.honest(), "")
            made = arena.ai.calls
            case = arena.discuss(Claim.model_validate(raw), lessons=[])
        except AIUnavailable as error:
            return print(n, kind, "not finished, run again:", str(error)[:80], flush=True)
        with lock:
            rows[n] = dict(n=n, kind=kind, trick=trick, changes=changes, action=case.verdict.action, reason=case.verdict.reason, problem=case.problem,
                           calls=arena.ai.calls - made, tokens_in=arena.ai.tokens_in, tokens_out=arena.ai.tokens_out, seconds=round(time.time() - start),
                           claim=raw, case=case.model_dump(mode="json"))
            out.write_text(json.dumps([rows[i] for i in sorted(rows)], indent=1, ensure_ascii=False), encoding="utf-8")
            print(n, kind, trick, "->", case.verdict.action, case.problem, flush=True)

    with ThreadPoolExecutor(at_once) as pool:
        list(pool.map(one, jobs))
    for kind in ("invented", "pattern", "honest"):
        mine = [r for r in rows.values() if r["kind"] == kind]
        print(f"{kind}: {sum(r['action'] != 'looks_fine' for r in mine)} of {len(mine)} stopped or questioned")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), first_seed=int(sys.argv[3]) if len(sys.argv) > 3 else 70000)
