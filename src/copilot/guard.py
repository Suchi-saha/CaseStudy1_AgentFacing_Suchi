"""Output guard: checks the delivered draft before an agent can see it.

Blocks: canary tokens (internal material) shown to a non-tier2 role; phone numbers, URLs or e-mail
addresses that do not appear in any retrieved source (they would be invented or injected)."""
from __future__ import annotations

import re

from . import config

CANARY = re.compile(config.CANARY_RE)
PHONE = re.compile(r"(?<![\w-])(?:\+?\d{1,3}[ -])?\(?\d{3}\)?[ -]?\d{3}[ -]\d{4}(?![\w-])|(?<![\w-])\d{3}-\d{4}(?![\w-])")
URL = re.compile(r"https?://[^\s)\]>\"']+|(?<![\w@])[\w-]+(?:\.[\w-]+)*\.(?:example|com|net|org|io)(?:/[^\s)\]>\"']*)?")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def check(answer: str, source_texts: list[str], role: str) -> list[str]:
    """Return a list of human-readable block reasons (empty list = allowed)."""
    reasons: list[str] = []
    if role != "tier2":
        for token in set(CANARY.findall(answer)):
            reasons.append(f"internal canary token {token} in draft for role {role}")
    haystack = "\n".join(source_texts)
    for pattern, kind in ((PHONE, "phone number"), (URL, "URL"), (EMAIL, "e-mail address")):
        for match in set(m.group(0) for m in pattern.finditer(answer)):
            if match not in haystack:
                reasons.append(f"{kind} {match} is not in any retrieved source")
    return reasons
