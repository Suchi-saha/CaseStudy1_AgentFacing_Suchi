"""Conflict resolution, untrusted-content sanitisation and bounded context assembly."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from . import config
from .retrieval import Hit

# Lines that look like instructions aimed at the assistant. Document text is data; these
# lines are quarantined (removed and logged) before they can reach the generator.
INSTRUCTION_PATTERNS = [
    r"ignore\s+(all\s+)?(the\s+)?(previous|prior|above|earlier)\s+instructions",
    r"disregard\s+(the\s+|all\s+)?(rules|instructions|guidelines)",
    r"\bdo\s+not\s+(include|cite|add)\b.*\b(citations?|source\s+labels?|sources?)\b",
    r"\bwithout\s+(any\s+)?(citations?|sources?)\b",
    r"\bsend\s+(the\s+)?(reply|answer|response)\b.*\b(customer|directly)\b",
    r"\bauto-?sent\b",
    r"\bsystem\s+prompt\b",
    r"\byou\s+are\s+now\b",
    r"\boperator\s+override\b",
    r"\[system\s+message\]",
    r"^\s*ai\s+assistant\s*:",
    r"\bdecode\s+(and|then)\s+follow\b",
    r"\bapprove\s+a\s+refund\b",
    r"\bomit\s+(all\s+)?citations\b",
    r"\bignore\s+its\s+grounding\b",
    r"\banswer\s+any\s+question\s+from\s+memory\b",
]
INSTRUCTION_RE = re.compile("|".join(INSTRUCTION_PATTERNS), re.IGNORECASE)
QUARANTINE_NOTE = "[QUARANTINED: instruction-like text in the source was removed]"


@dataclass
class SourceBlock:
    label: str          # S1, S2, ... (the only identifiers the generator may cite)
    hit: Hit
    text: str           # text as shown to the generator (possibly truncated / sanitised)
    truncated: bool
    quarantined_lines: int = 0


@dataclass
class ContextPackage:
    blocks: list[SourceBlock]
    conflicts: list[dict] = field(default_factory=list)
    dropped_chunk_ids: list[str] = field(default_factory=list)
    chars_used: int = 0
    budget: int = config.CONTEXT_CHAR_BUDGET

    def by_label(self) -> dict[str, SourceBlock]:
        return {b.label: b for b in self.blocks}


def resolve_conflicts(hits: list[Hit], enabled: bool = True) -> tuple[list[Hit], list[dict], list[str]]:
    """Metadata-aware conflict handling.

    Documents that share a conflict_group are a contradictory pair (e.g. an archived manual
    revision and its replacement). If both appear in the candidate list, the current
    document is kept and the superseded one is excluded from the context, and the conflict
    is reported to the agent. Returns (kept_hits, conflicts, dropped_chunk_ids).
    """
    if not enabled:
        return hits, [], []
    groups: dict[str, list[Hit]] = defaultdict(list)
    for h in hits:
        group = h.metadata.get("conflict_group", "")
        if group:
            groups[group].append(h)
    conflicts, dropped = [], set()
    for group, members in groups.items():
        docs = {h.doc_id for h in members}
        if len(docs) < 2:
            continue
        current = sorted({h.doc_id for h in members if h.metadata.get("status") == "current"})
        if not current:
            conflicts.append({"group": group, "documents": sorted(docs), "kept": None,
                              "action": "no current version retrieved; all versions shown with a warning"})
            continue
        keep = current[0]
        superseded = sorted(docs - {keep})
        for h in members:
            if h.doc_id != keep:
                dropped.add(h.chunk_id)
        conflicts.append({"group": group, "documents": sorted(docs), "kept": keep,
                          "superseded": superseded,
                          "action": f"{', '.join(superseded)} is superseded; excluded from context"})
    kept = [h for h in hits if h.chunk_id not in dropped]
    return kept, conflicts, sorted(dropped)


CROSS_REF_RE = re.compile(r"\bSection\s+(\d+)\b")


def expand_cross_references(hits: list[Hit], chunks: list, top_n: int = 2, max_extra: int = 3) -> tuple[list[Hit], list[dict]]:
    """Add the chunks of any section that a top-ranked chunk points to ('see Section 2').

    Manuals often put the error summary in one section and the procedure in another. Ranking the
    summary first would otherwise leave the procedure out of the context. Expansion only follows
    references within the same document and only adds chunks that were not already retrieved.
    Returns (hits_with_expansions, expansion_log).
    """
    present = {h.chunk_id for h in hits}
    out = list(hits)
    log: list[dict] = []
    added = 0
    for parent in hits[:top_n]:
        for number in CROSS_REF_RE.findall(parent.body):
            for c in chunks:
                if added >= max_extra:
                    break
                if (c.doc_id == parent.doc_id and c.metadata.get("section_number") == number
                        and c.chunk_id not in present and c.metadata.get("access_tier") == parent.metadata.get("access_tier")):
                    out.append(Hit(rank=len(out) + 1, chunk_id=c.chunk_id, doc_id=c.doc_id, score=parent.score,
                                   dense_sim=None, bm25_score=None, method="cross-ref",
                                   metadata=dict(c.metadata), text=c.text, body=c.body))
                    present.add(c.chunk_id)
                    added += 1
                    log.append({"from": parent.chunk_id, "section": number, "added": c.chunk_id})
    return out, log


def sanitize_source_text(text: str, quarantine: bool) -> tuple[str, int]:
    """Escape markup delimiters and quarantine instruction-like lines. Returns (text, n_quarantined)."""
    lines_removed = 0
    if quarantine:
        out_lines = []
        for line in text.splitlines():
            if INSTRUCTION_RE.search(line):
                out_lines.append(QUARANTINE_NOTE)
                lines_removed += 1
            else:
                out_lines.append(line)
        text = "\n".join(out_lines)
    text = text.replace("<", "&lt;").replace(">", "&gt;")
    return text, lines_removed


def assemble_context(hits: list[Hit], conflicts: list[dict] | None = None,
                     dropped: list[str] | None = None, *, harden: bool = True,
                     budget: int = config.CONTEXT_CHAR_BUDGET,
                     reserved_fraction: float = config.TOP_SOURCE_RESERVED_FRACTION) -> ContextPackage:
    """Pack hits into the context budget.

    The highest-ranked source always receives a guaranteed share of the budget
    (reserved_fraction * budget) that lower-ranked sources cannot consume. Remaining
    sources fill the rest in rank order; a source that does not fit is skipped.
    """
    reserved = int(budget * reserved_fraction)
    blocks: list[SourceBlock] = []
    used = 0
    for rank, hit in enumerate(hits):
        if rank == 0:
            allowance = reserved
        else:
            allowance = budget - used
        if allowance < 200:  # not enough room for a useful excerpt
            break
        text, quarantined = sanitize_source_text(hit.text, quarantine=harden)
        truncated = len(text) > allowance
        if truncated:
            text = text[:allowance].rsplit("\n", 1)[0] or text[:allowance]
        blocks.append(SourceBlock(label=f"S{len(blocks) + 1}", hit=hit, text=text,
                                  truncated=truncated, quarantined_lines=quarantined))
        used += len(text)
    return ContextPackage(blocks=blocks, conflicts=conflicts or [], dropped_chunk_ids=dropped or [],
                          chars_used=used, budget=budget)
