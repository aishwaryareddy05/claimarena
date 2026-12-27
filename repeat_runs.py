"""Repeats the AI runs to see how steady they are, and measures the real cost:  python repeat_runs.py practice 2
Results go to results/repeats.json. The saved exam results are not touched."""
import json
import sys
import time
from pathlib import Path

from claimarena.llm import AIClient
from claimarena.loader import load_claims
from claimarena.pipeline import review_all
from claimarena.scoring import answer_key


def main(split: str, times: int, file: str = "results/repeats.json") -> None:
    out, claims, key = Path(file), load_claims(split), answer_key()
    rows = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    for _ in range(times):
        ai = AIClient.from_env()
        if not ai:
            sys.exit("No AI model is connected. Run  python connect_ai.py  first.")
        start = time.time(); cases = review_all(claims, ai)
        act = {c.claim_id: c.verdict.action for c in cases}
        fake = [i for i in act if key[i]["truth"] == "fake"]; honest = [i for i in act if i not in fake]
        rows.append(dict(split=split, model=ai.model, fakes=len(fake), stopped=sum(act[i] != "looks_fine" for i in fake), honest=len(honest),
                         by_hand=[i for i in act if act[i] == "check_by_hand"], suspected=sum(act[i] == "send_to_investigator" for i in honest), asked=[i for i in honest if act[i] == "ask_for_document"],
                         missed=[i for i in fake if act[i] == "looks_fine"], ai_failed=sum(bool(c.warnings) for c in cases),
                         claims=len(cases), calls=ai.calls, tokens_in=ai.tokens_in, tokens_out=ai.tokens_out, seconds=round(time.time() - start)))
        out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(rows[-1], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *sys.argv[3:4])
