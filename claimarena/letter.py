"""Drafts the message a claims officer can send to the hospital. Nothing is ever sent automatically."""
from .judge import Verdict
from .models import Claim, Finding

ASK = "Please check this and send a corrected document, or a short written explanation."


def draft(c: Claim, findings: list[Finding], verdict: Verdict) -> str:
    """Only for 'ask for a document'. It asks a question and never mentions fraud."""
    if verdict.action != "ask_for_document":
        return ""
    points = "\n".join(f"{n}. {f.summary}{chr(10) + '   Document needed: ' + f.needs if f.needs else ''}" for n, f in enumerate(findings, 1))
    return (f"To: Billing desk, {c.hospital.name}\nAbout: Claim {c.claim_id}, bill {c.bill.bill_no}\n\n"
            f"Hello,\n\nWhile reviewing this claim, we noticed the following:\n\n{points}\n\n{ASK}\n\nThank you,\nClaims team")
