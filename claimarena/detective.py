"""Step 1 Detective: runs every exact check. The AI part is added in step 2."""
from .checks import ALL_CHECKS
from .evidence import is_grounded
from .models import Claim, Finding


def investigate(claim: Claim) -> list[Finding]:
    findings = [f for check in ALL_CHECKS if (f := check(claim)) is not None]
    return [f for f in findings if is_grounded(claim, f)]
