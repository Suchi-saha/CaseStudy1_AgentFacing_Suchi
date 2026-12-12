"""Tokenisation and identifier extraction shared by BM25, grounding checks and routing."""
from __future__ import annotations

import re

# Keeps technical identifiers intact: E102, E-0x7F3A, ERR_DRV_0x80070005, RX-400, 4.2.1, RX4-PSU-02
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._\-][a-z0-9]+)*")

# Error codes, hex codes, driver error strings, product IDs and firmware versions.
IDENTIFIER_RE = re.compile(
    r"\b("
    r"E-0x[0-9A-Fa-f]+"                 # E-0x7F3A
    r"|E\d{3}"                          # E102
    r"|ERR_[A-Z0-9_]+_0x[0-9A-Fa-f]+"   # ERR_DRV_0x80070005
    r"|[A-Z]{2,3}-\d{3}"                # RX-400, LX-200, PS-900
    r"|FW\s?\d+\.\d+(?:\.\d+)?"         # FW 4.2.1
    r")\b"
)

STOPWORDS = frozenset(
    """a an and are as at be been but by can do does for from had has have how i if in into is it
    its of on or our so some such than that the their them then there these they this to too was
    we were what when where which while who why will with would you your should could please my
    me not no yes about after before over under also any all each more most only other own same
    just get got being am were""".split()
)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def extract_identifiers(text: str) -> list[str]:
    """Return identifiers in order of appearance, case-normalised for comparison."""
    seen: list[str] = []
    for match in IDENTIFIER_RE.finditer(text):
        value = re.sub(r"\s+", " ", match.group(1)).lower()
        if value not in seen:
            seen.append(value)
    return seen


def _stem(token: str) -> str:
    """Very small suffix stemmer so 'reseat'/'reseating' and 'replace'/'replaced' match."""
    if len(token) > 6 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 5 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def content_tokens(text: str) -> list[str]:
    """Lower-cased, stemmed content tokens used for claim-support checks."""
    out = []
    for tok in tokenize(text):
        if tok in STOPWORDS or len(tok) < 3:
            continue
        out.append(_stem(tok))
    return out
