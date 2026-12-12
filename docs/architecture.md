# Architecture and retrieval choice

Written for: the case-study assessors and learners who need to defend the design at the demo.

## Use case
Agent-facing retrieval copilot. A support agent asks a technical question; the system retrieves evidence from product manuals and release notes (PDF), knowledge-base articles (Markdown) and resolved tickets (CSV), and drafts a cited answer for the agent to review. Nothing is sent to customers. The use case was chosen over a customer-facing self-serve assistant because the agent can verify a draft before it leaves the desk, which makes a wrong answer recoverable.

## Runtime flow

```
question
  -> route (Model A / Model B policy)                       src/copilot/router.py
  -> retrieve (V1 dense | V2 hybrid RRF)                    src/copilot/retrieval.py
       V2 primary with timeout -> V1 fallback on failure    src/copilot/pipeline.py
  -> evidence gate (similarity cutoff + identifier check)   src/copilot/retrieval.py
  -> conflict resolution (superseded documents excluded)   src/copilot/context.py
  -> cross-reference expansion ("see Section 2")           src/copilot/context.py
  -> bounded context assembly, top source reserved share   src/copilot/context.py
  -> grounded draft (LLM adapter: OpenRouter or SIMULATED) src/copilot/llm.py, generation.py
  -> claim-level grounding check + citation gate           src/copilot/citations.py
  -> agent-facing response + structured trace/log          src/copilot/observability.py
```

## Corpus characteristics that drove the choice
Profile: `reports/corpus_profile.md`.
- 21 documents, 54 chunks. Three source types with different structure: manuals are long, sectioned and procedural; KB articles are short and headed; tickets are short, informal problem/diagnosis/resolution text.
- Queries mix two registers. Exact literals (E102, E-0x7F3A, ERR_DRV_0x80070005, RX-400, FW 4.2.1) and paraphrases ("the box keeps shutting off", "the fan is loud").
- Versioned, contradictory content: one E102 procedure is superseded (rev 1.2 says replace the mainboard; rev 3.0 says reseat connector J7).
- Access tiering: one tier2 article.

## Alternatives considered

| Option | Verdict | Reason |
|---|---|---|
| Pure dense retrieval (V1) | Used as baseline and fallback | Handles paraphrases well (answerable questions at 0.34-0.85 top similarity). Expected weakness (not measured separately): exact-literal queries depend on the embedding model keeping codes distinct; this is what BM25 compensates for. |
| Hybrid dense + BM25 with RRF (V2) | Selected for the improved version | BM25 preserves exact identifiers that embeddings blur; RRF needs no score calibration between the two very different score scales (cosine vs BM25). |
| Separate cross-encoder re-ranking | Rejected for this build | A re-ranker adds a second model to load and a per-query cost, and the corpus is small (54 chunks): the first-stage candidate pool (20 per retriever) already contains the answers. The measured bottleneck was what reached the context, not the ordering inside the pool. |
| Graph / metadata-augmented retrieval | Partly adopted, as metadata | Full knowledge graph was rejected as too much infrastructure for a one-session build. Metadata is used where it has the largest effect: access tiers (filter before ranking), conflict groups (superseded versions excluded), and section cross-references (expansion within a document). |

## Why V1 is an appropriate baseline
Dense retrieval over contextual chunks is the simplest architecture that covers paraphrased troubleshooting queries. It is the fallback path, so it must work on its own; it does (answer rate 23.8% on answerable questions, with 0% false answers on unanswerable ones in the final run; see the evaluation summary).

## Why hybrid retrieval was selected for V2
Measured on the same 21 answerable questions (retrieval only, `reports/topk_sweep.csv`):
- At K=1, V2 Precision is 81.0% vs 71.4% for V1, and V2 Recall is 73.8% vs 61.9%. Its top chunk is more often right.
- At K=5, V2 Recall is 90.5% vs 88.1%.
- V2 places exact-code documents higher in the query `E-0x7F3A` and in the firmware-version and product-ID cases that BM25 is designed for.

## What the measurements do NOT support
The end-to-end answer quality did not improve with V2. In the final real-LLM run, V2 had lower citation accuracy and groundedness than V1 (74.6% vs 79.0%), a lower answer rate (14.3% vs 23.8%), and fewer expected facts covered. With 21 answerable questions, these differences are a handful of questions; they are not statistically established either way. The honest reading is: V2 improves ranking at the top of the list, but that did not carry through to the drafted answers in this corpus. We did not tune V2 to change that result.

## Tradeoffs introduced by the chosen architecture
- Two retrievers: more code, more failure modes (handled by the fallback), and two indexes that must be built from the same chunks.
- BM25 is in-memory and rebuilt at load: fine at 54 chunks, not at production scale.
- The evidence gate can refuse an answerable question whose best chunk scores below the cutoff. In the golden set the lowest answerable score is 0.34, just above the 0.30 cutoff, so the gate currently loses no answerable questions, but the margin is small.
- Cross-reference expansion adds context the ranker did not select; it is bounded (max 3 chunks) and logged in the trace.
- Model adapters: real calls depend on OpenRouter availability; the SIMULATED adapter is for tests and offline runs only and is labelled everywhere.

## Failure containment
- V2 primary raises or exceeds 5 s: the pipeline logs the failure, serves V1, and labels the fallback in the response and log.
- Both retrievers fail: controlled error, no generation.
- Generation fails: controlled error, the retrieved sources are still shown.
- Draft without valid citations or with unsupported claims: withheld. The draft is still visible in the UI under an "unverified" expander for investigation, never as an answer.
