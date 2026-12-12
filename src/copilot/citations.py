"""Citation validation and claim-level grounding checks.

Method (documented in docs/hyperparameters.md and README, "Evaluation method"):
- A factual claim is a sentence from the 'Possible Cause' or 'Recommended Troubleshooting
  Steps' sections of the answer. Headings, the restated question, the supporting-source list,
  the evidence-status line and the escalation advice are not factual claims.
- A claim is SUPPORTED BY A SOURCE if >= CLAIM_SUPPORT_THRESHOLD of its content tokens
  (stemmed, stop-words removed) appear in that source, AND every identifier-like token in
  the claim (contains a digit, e.g. E102, 4.2.1, RX4-PSU-02, 11.4) appears in that source.
- groundedness        = claims supported by ANY retrieved source / all claims
- citation accuracy   = claims supported by a source they CITE, where the cited label is valid / all claims
- hallucination rate  = claims supported by NO retrieved source / all claims
This is a deterministic lexical proxy, not a semantic judge; its limits are documented.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config
from .text_utils import content_tokens, tokenize

CITATION_RE = re.compile(r"\[(S\d+)\]")
REFUSAL_MARKER = "could not find sufficient supporting information"
FACTUAL_SECTIONS = ("possible cause", "recommended troubleshooting steps")
HEADING_RE = re.compile(
    r"^(issue summary|possible cause|recommended troubleshooting steps|supporting sources|"
    r"evidence status|escalation recommendation)\s*:?\s*(.*)$",
    re.IGNORECASE,
)


def is_refusal(text: str) -> bool:
    return REFUSAL_MARKER in text.lower()


def cited_labels(text: str) -> list[str]:
    seen: list[str] = []
    for label in CITATION_RE.findall(text):
        if label not in seen:
            seen.append(label)
    return seen


# Sentences that describe the evidence or the next action rather than a domain fact.
# They are excluded from factual-claim scoring (and are shown to the agent unchanged).
META_RE = re.compile(
    r"\b(retrieved|not (included|available|present|in the)|cannot|could not|can't|do not (list|link|include|contain)|"
    r"does not (list|link|include|contain)|verified|the agent should|agent should|escalat\w*|"
    r"no (document|source)s?)\b",
    re.IGNORECASE,
)


def is_meta_sentence(sentence: str) -> bool:
    return bool(META_RE.search(sentence))


def split_claims(answer: str) -> list[str]:
    """Extract factual claims from the answer's factual sections (see module docstring)."""
    claims: list[str] = []
    section = None
    for raw in answer.splitlines():
        line = raw.strip().lstrip("-*• ").strip()
        if not line:
            continue
        m = HEADING_RE.match(line)
        if m:
            section = m.group(1).lower()
            line = m.group(2).strip()
            if not line:
                continue
        if section not in FACTUAL_SECTIONS:
            continue
        line = re.sub(r"^\d+[.)]\s+", "", line)
        for sentence in re.split(r"(?<=[.!?;])\s+|,\s+but\s+", line):
            sentence = CITATION_RE.sub("", sentence).strip()
            if len(sentence.split()) >= 4 and not is_meta_sentence(sentence):
                claims.append(sentence)
    return claims


def _identifier_tokens(claim: str) -> set[str]:
    return {t for t in tokenize(claim) if any(ch.isdigit() for ch in t) and len(t) >= 3}


def claim_supported_by(claim: str, source_text: str, threshold: float = config.CLAIM_SUPPORT_THRESHOLD) -> bool:
    src_tokens = set(content_tokens(source_text)) | set(tokenize(source_text))
    for ident in _identifier_tokens(claim):
        if ident not in set(tokenize(source_text)):
            return False
    ctoks = content_tokens(claim)
    if not ctoks:
        return True
    overlap = sum(1 for t in ctoks if t in src_tokens) / len(ctoks)
    return overlap >= threshold


@dataclass
class CitationReport:
    cited: list[str]
    valid: list[str]
    invalid: list[str]
    valid_citation_present: bool
    citation_valid: bool


def validate_citations(answer: str, valid_labels: set[str]) -> CitationReport:
    cited = cited_labels(answer)
    valid = [c for c in cited if c in valid_labels]
    invalid = [c for c in cited if c not in valid_labels]
    return CitationReport(cited=cited, valid=valid, invalid=invalid,
                          valid_citation_present=bool(valid),
                          citation_valid=bool(valid) and not invalid)


@dataclass
class GroundingReport:
    citations: CitationReport
    claims_total: int = 0
    claims_grounded: int = 0           # supported by any retrieved source
    claims_cited_supported: int = 0    # supported by a validly cited source
    unsupported_claims: list[str] = field(default_factory=list)

    @property
    def groundedness(self) -> float:
        return self.claims_grounded / self.claims_total if self.claims_total else 1.0

    @property
    def citation_accuracy(self) -> float:
        return self.claims_cited_supported / self.claims_total if self.claims_total else 1.0

    @property
    def hallucination_rate(self) -> float:
        return 1 - self.groundedness if self.claims_total else 0.0

    def as_dict(self) -> dict:
        return {
            "claims_total": self.claims_total,
            "claims_grounded": self.claims_grounded,
            "claims_cited_supported": self.claims_cited_supported,
            "groundedness": round(self.groundedness, 4),
            "citation_accuracy": round(self.citation_accuracy, 4),
            "hallucination_rate": round(self.hallucination_rate, 4),
            "cited_labels": self.citations.cited,
            "invalid_labels": self.citations.invalid,
            "citation_valid": self.citations.citation_valid,
            "unsupported_claims": self.unsupported_claims,
        }


def evaluate_grounding(answer: str, sources: dict[str, str]) -> GroundingReport:
    """sources: label -> source text, for every chunk that was placed in the context."""
    report = GroundingReport(citations=validate_citations(answer, set(sources)))
    for claim in split_claims(answer):
        report.claims_total += 1
        cited_ok = [lbl for lbl in report.citations.valid if claim_supported_by(claim, sources[lbl])]
        any_ok = cited_ok or any(claim_supported_by(claim, text) for text in sources.values())
        if cited_ok:
            report.claims_cited_supported += 1
        if any_ok:
            report.claims_grounded += 1
        else:
            report.unsupported_claims.append(claim)
    return report
