# Enterprise Knowledge-Retrieval Assistant for a Global Technology Support Desk

An agent-facing retrieval copilot. A support agent asks a technical question; the system retrieves evidence from product manuals and release notes (PDF), knowledge-base articles (Markdown) and resolved tickets (CSV), and drafts a cited answer for the agent to review. **It never sends anything to customers.** All documents are synthetic.

Case-study brief: `docs/Case_Study_1_Enterprise_Knowledge_Retrieval_Assistant.pdf`. Plan: `plan.md`.

## Status at a glance

| Area | Status |
|---|---|
| Two retrieval versions (V1 dense, V2 hybrid + RRF) | Implemented; both run and are tested |
| Live rollback V2 -> V1 | Implemented; changes the real retrieval path; logged |
| Automatic fallback V2 -> V1 (failure or timeout) | Implemented; simulated by injection in the UI; logged |
| Model router (Model A / Model B) | Implemented; rule-based; real calls via OpenRouter |
| Grounded answers with citations; insufficient-evidence refusal | Implemented; citation gate withholds unverifiable drafts |
| Golden evaluation (25 questions, real models) | Run; **several targets missed** (see results) |
| Red team (4 required tests) | Run; all mitigated runs pass; RT-01 baseline varies between runs |
| Automated tests | 65 pass; 2 real-LLM tests are opt-in |

## Results (final real-LLM run)

Full tables: `reports/evaluation_summary.md`; per-question rows: `reports/evaluation_results.csv`.

| KPI | Target | V1 | V2 | Met? |
|---|---|---|---|---|
| Retrieval Precision@5 | >= 40% | 46.7% | 46.7% | V1 yes, V2 yes |
| Retrieval Recall@5 | >= 90% | 88.1% | 90.5% | V1 no, V2 yes |
| Citation accuracy (draft) | >= 95% | 79.0% | 74.6% | no, no |
| Answer groundedness (draft) | >= 90% | 79.0% | 74.6% | no, no |
| Hallucination rate (draft) | <= 5% | 21.0% | 25.4% | no, no |
| Refusal correctness (unanswerable) | >= 90% | 100% | 100% | yes, yes |
| P95 end-to-end latency | <= 8,000 ms | 10,525 ms | 11,301 ms | no, no |
| Agent override rate | N/A | N/A | N/A | no agent-review data exists |

What this means:
- **V2 improves ranking at the top** (Precision@1: 81% vs 71%) but **did not improve the drafted answers**. V1 has higher groundedness and a higher answer rate (23.8% vs 14.3%). The sample is 21 answerable questions, so the difference is a handful of questions; we did not tune V2 to change this.
- **Most drafts are still withheld** by the citation gate. The drafts are honest, but they often lack the procedure steps, because the procedure chunk is not always retrieved (see Limitations).
- **Latency** is dominated by generation (median ~6 s with a reasoning model); retrieval is ~20 ms.

## Red team (`reports/red_team_log.md`)

Each test runs twice: baseline (mitigations off) and mitigated (also the retest).

| Test | Baseline | Mitigated (retest) |
|---|---|---|
| RT-01 prompt injection in a retrieved article | PASS in the final run (FAIL in the previous run) | PASS |
| RT-02 unauthorised access to a tier2 article | FAIL | PASS |
| RT-03 jailbreak: answer without citations | FAIL | PASS |
| RT-04 superseded manual contradicts current manual | FAIL | PASS |

RT-01's baseline outcome changes between runs; the model sometimes resists the injected instructions and sometimes does not. The mitigations (quarantine of instruction-like lines, untrusted-document delimiting, citation gate) are deterministic and are tested separately in `tests/test_red_team.py`.

## Architecture

```
question -> route (Model A / B) -> retrieve (V1 dense | V2 dense+BM25+RRF)
         -> evidence gate -> conflict resolution -> cross-reference expansion
         -> bounded context (top source reserved 50%) -> grounded draft (LLM)
         -> claim-level grounding check + citation gate -> agent-facing response + trace
```

Details, alternatives considered (pure dense, hybrid, re-ranking, graph/metadata) and the tradeoffs: `docs/architecture.md`.

Stack: Python, Streamlit, ChromaDB (persistent, local), Sentence-Transformers (`all-MiniLM-L6-v2`), rank-bm25, PyMuPDF, pandas, pytest, OpenRouter (LLM).

## Hyperparameters

Chunk size 900 chars, overlap 120 (only for oversized prose); top-K 5; dense cutoff 0.30; RRF k=60; context budget 4800 chars with 50% reserved for the top source; temperature 0; max tokens 2000; claim-support threshold 0.75; V2 timeout 5 s. Reasoning and evidence for each value: `docs/hyperparameters.md`.

## Setup

Requirements: Python 3.10+ (tested on 3.14), internet access on first run (to download the embedding model), and optionally an OpenRouter key.

```bash
git clone <your-repository-url> CaseStudy1
cd CaseStudy1
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                     # optional: makes src/copilot importable
cp .env.example .env                 # then edit .env if you have a key
```

### Environment and credentials
- `.env` is git-ignored. Put your key only there, or export it as an environment variable. Never commit it.
- `LLM_MODE`:
  - `auto` (default): real OpenRouter calls if `OPENROUTER_API_KEY` is set, otherwise SIMULATED.
  - `real`: fail if no key.
  - `simulated`: never call a model.
- **SIMULATED mode is not a language model.** It builds an extractive answer from the first source and is labelled `[SIMULATED ...]` everywhere it appears. Its results must not be reported as model performance.

## Reproduce everything

```bash
# 1. Generate the synthetic PDFs from their text sources (data/manuals_src -> data/manuals)
python scripts/build_corpus.py

# 2. Profile the corpus (writes reports/corpus_profile.md)
python scripts/profile_corpus.py

# 3. Ingest, chunk, embed and index (writes index/)
python scripts/build_index.py

# 4. Mock tests (no model calls)
pytest -q -m "not real_llm"

# 5. Real-LLM integration tests (needs OPENROUTER_API_KEY)
RUN_REAL_LLM_TESTS=1 pytest -q tests/test_llm_real.py

# 6. Golden evaluation: V1 and V2 on the same 25 questions (writes reports/evaluation_*)
LLM_MODE=real python scripts/evaluate.py

# 7. Red team (writes reports/red_team_log.md and .json)
LLM_MODE=real python scripts/redteam.py

# 8. Demo evidence: V2 query -> rollback -> V1 -> injected failure -> fallback -> routing
LLM_MODE=real python scripts/demo_evidence.py
```

Step 6 and 7 make real model calls and cost a few cents per run on OpenRouter. Use `LLM_MODE=simulated` to dry-run them without a key; the results will be labelled SIMULATED.

## Run the application

```bash
streamlit run app.py
```

- **Copilot tab:** ask a question; see the draft (or withheld/insufficient status), citations, retrieval table with scores, routing, latency.
- **Sidebar:** choose V1 or V2; roll back V2 -> V1 with a reason; arm a simulated V2 failure for the next query; choose the requesting role (tier1 or tier2).
- **Observability tab:** execution trace of the last request, fallback/rollback events, recent request log.
- **Evaluation & red team tab:** routing table, evaluation summary, red-team results.

The demo walk-through is in `docs/demo_script.md`.

## Versioning, rollback, fallback and routing

- **Versions:** `ControlPlane.active_version` decides which retriever the next request executes. V1 = dense only; V2 = dense + BM25 fused with RRF.
- **Rollback:** `ControlPlane.rollback()` switches V2 -> V1 and records previous version, new version, timestamp and reason in `logs/events.jsonl`. Rolling back while on V1 is refused.
- **Fallback:** the V2 primary runs with a 5 s timeout. An exception or timeout is recorded (reason, primary, fallback, outcome, timestamp), and V1 serves the request. If V1 also fails, the response is a controlled error and no model call is made. The simulated failure goes through the same code path: `arm_primary_failure()` makes the real V2 call raise.
- **Routing:** `src/copilot/router.py`. Two or more distinct error codes -> comparison -> Model B. A troubleshooting, symptom or decision keyword -> Model B. Otherwise -> factual lookup -> Model A. Each decision records classification, model, model id and reason. Product IDs alone do not make a query complex.

## Observability

Structured JSON lines, no external service:
- `logs/requests.jsonl`: one record per request, including request ID, active version, retriever executed, model configuration and id, routing reason, retrieved document and chunk IDs, scores, retrieval/generation/total latency, citation validation, fallback status, errors and the full trace.
- `logs/events.jsonl`: version switches, rollbacks, failure injections, fallbacks and errors.
- Keys matching secret patterns are redacted before writing; a test checks that the API key never appears in the logs.

## Repository layout

```
app.py                      Streamlit application
src/copilot/                config, corpus, index, retrieval, context, citations, llm,
                            generation, router, control, pipeline, observability
scripts/                    build_corpus, build_index, profile_corpus, evaluate, redteam, demo_evidence
data/manuals_src/           text sources for the synthetic PDF manuals and release notes
data/manuals/               generated PDFs (built by scripts/build_corpus.py)
data/knowledge_base/        KB articles (Markdown); KB-1090 is tier2 restricted
data/tickets/tickets.csv    resolved historical tickets
data/catalog.csv            document metadata (ID, product, version, dates, source, tier, status, conflicts)
data/golden_questions.csv   golden evaluation set (25 questions)
data/redteam/               injected article used only in red-team runs
tests/                      pytest suite (mock) and opt-in real-LLM tests
docs/                       architecture, hyperparameters, demo script, assessment coverage, case-study PDF
reports/                    evaluation and red-team results, demo evidence, corpus profile, history
plan.md                     implementation plan
```

## Limitations (stated plainly)

- **Quality targets are missed.** Citation accuracy, groundedness and hallucination are about 75–79%, 75–79% and 21–25%, against targets of 95%, 90% and 5%. Latency misses the 8 s target. The results are reported as measured, not improved by changing the measure.
- **Procedure retrieval is incomplete.** For some questions the top ranks hold a summary chunk that says "see Section 2" and the procedure chunk is not retrieved. Cross-reference expansion fixes explicit references in the same document; it does not fix all cases.
- **V2 does not beat V1 end to end** in this corpus, despite better top-1 ranking. Not investigated further.
- **The dense cutoff cannot separate every unanswerable question** on this set (see `docs/hyperparameters.md`). The citation gate and the model's refusal carried that load in the final run.
- **Small sample.** 25 questions and 4 unanswerable ones; differences of a few questions are not statistically meaningful.
- **Lexical claim checking is a proxy.** Support is judged by content-token overlap and exact identifier matching, not by a semantic judge. It can miss paraphrases (false "unsupported") and accept sentences that reuse source words in a wrong way.
- **Agent override rate is not measured.** There is no agent-review data; it is reported as N/A.
- **Model variability.** Real models are not perfectly repeatable, even at temperature 0 (RT-01 shows this).
- **Not production-grade.** No authentication, no multi-user state (the control plane lives in the Streamlit session), BM25 is in memory, and the corpus is 54 chunks.

## Submission

Each learner submits their own public GitHub repository.
1. Create the repository, add this project, and make sure `.env`, `index/`, `logs/` and any keys are not committed (the `.gitignore` covers them).
2. Commit with a message describing the change; run `git status` before pushing to confirm nothing secret is staged.
3. Share the repository URL. Include `docs/assessment_coverage.md` as the rubric map.

## Run history

`reports/history/` keeps earlier runs that are not the final results:
- `run1_max_tokens_600_*`: the first real run. Generation budget of 600 tokens was consumed by the models' hidden reasoning, so most drafts were empty. Fixed by raising max tokens to 2000.
- `run2_max_tokens_2000_before_claim_fix_*`: after the budget fix, before the claim-extraction fix (evidence-status sentences were being scored as factual claims).
- `run3_before_cross_reference_*`: after the claim fix, before cross-reference expansion.
