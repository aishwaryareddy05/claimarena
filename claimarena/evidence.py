"""Makes sure a finding quotes something that is really in the claim."""
import re

from .models import Claim, Evidence, Finding


def tidy(path: str) -> str:
    """AI models often write items[2] where we write items.2. Both mean the same place."""
    return re.sub(r"\[(\d+)\]", r".\1", path.strip())


def read_path(claim: Claim, path: str):
    """Follow a path such as 'bill.items.0.amount'. Raises KeyError if it is not there."""
    node = claim.model_dump(mode="json")
    for part in path.split("."):
        try:
            node = node[int(part)] if isinstance(node, list) else node[part]
        except (KeyError, IndexError, ValueError, TypeError) as error:
            raise KeyError(f"{path} is not in {claim.claim_id}") from error
    return node


def cite(claim: Claim, *paths: str) -> list[Evidence]:
    return [Evidence(path=p, value=read_path(claim, p)) for p in map(tidy, paths)]


def is_grounded(claim: Claim, finding: Finding) -> bool:
    """True only if there is evidence and every quoted value matches the claim."""
    if not finding.evidence:
        return False
    try:
        return all(read_path(claim, e.path) == e.value for e in finding.evidence)
    except KeyError:
        return False
