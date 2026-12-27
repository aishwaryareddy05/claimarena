"""Loads claims. It never opens the answer key, so agents cannot see the answers."""
import json
from pathlib import Path

from .models import Claim

DATA = Path(__file__).resolve().parent.parent / "data"


def load_claims(split: str = "practice") -> list[Claim]:
    if split not in ("practice", "exam", "exam2"):
        raise ValueError("split must be 'practice', 'exam' or 'exam2'")
    raw = json.loads((DATA / f"{split}_claims.json").read_text(encoding="utf-8"))
    return [Claim.model_validate(c) for c in raw]
