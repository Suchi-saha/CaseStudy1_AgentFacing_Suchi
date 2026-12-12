# Implementation Plan: Enterprise Knowledge-Retrieval Assistant

## 1. Objective and scope
Build a **working agent-facing retrieval copilot** for a global technology support desk. Support agents ask troubleshooting questions; the application retrieves relevant information from product manuals/release notes, knowledge-base articles, and resolved support tickets, then drafts an evidence-grounded answer with source citations for **human review**. It must not send answers directly to customers.

Use **synthetic or public, non-sensitive** documentation. Keep the implementation minimal and locally reproducible. This plan follows the case-study requirements in the supplied PDF (`docs/Case_Study_1_Enterprise_Knowledge_Retrieval_Assistant.pdf`), which is the source of truth for final line-by-line verification.

## 2. Assessment alignment
| Assessment area | Marks | Required evidence |
|---|---:|---|
| Architecture selection and justification | 15 | Corpus profile; selected approach; alternatives and tradeoffs |
| Hyperparameter selection and reasoning | 10 | Configuration values, rationale, small comparison/tuning record |
| KPI evaluation | 15 | Golden question/source set, executable evaluation, actual results |
| Red-teaming | 15 | Executed attack cases, observed outcomes, mitigations, retests |
| Versioning, rollback, fallback, model routing | 25 | Two runnable versions and live, testable demonstrations |
| GitHub repository completeness | 10 | Public reproducible repository, README, code, data and reports |
| Live demo | 10 | Working 15–20 minute demonstration |
| **Total** | **100** | |

## 3. Minimal architecture
- **Language/UI:** Python + Streamlit.
- **Documents:** PDF (PyMuPDF), Markdown/text, and CSV ticket records as needed for the corpus.
- **Embeddings/index:** Sentence Transformers + local persistent ChromaDB.
- **Keyword search:** BM25.
- **Answer generation:** One configurable real LLM provider, if credentials are available. Without credentials, retrieval and orchestration tests can run with clearly labeled deterministic test doubles; do not claim a real end-to-end LLM demo.
- **Testing:** pytest and a small evaluation script.
- **No mandatory cloud hosting, FastAPI, Docker, Kubernetes, or production dashboard.**

### Runtime flow
Question -> selected retriever (V1 or V2) -> cited evidence chunks -> grounded answer generator -> agent-facing draft and citations.

- **V1:** Dense vector retrieval only.
- **V2:** Dense + BM25 retrieval, fused by Reciprocal Rank Fusion (RRF).
- **Rollback:** Manual switch from V2 to V1; the actual retrieval path changes.
- **Fallback:** If V2 retrieval raises an error or times out, automatically attempt V1. If no reliable evidence is available, abstain; do not silently invent an answer.
- **Model-router simulation:** Policy chooses between two clearly labeled model configurations based on simple/complex query classification. Use actual model adapters only if configured; otherwise distinguish simulated routing from real model calls.

## 4. Build sequence and acceptance criteria

### Phase 0: Plan mode (first 30 minutes)
- [ ] Confirm the agent-facing use case, corpus sources, architecture, and responsibilities (maximum four people in the group).
- [ ] Record retrieval strategy and alternatives considered: dense, hybrid, re-ranking, and graph/metadata approaches.
- [ ] Select initial chunk size/overlap, embedding model, top-K, cutoff, context allocation, and generation settings; document rationale and what will be tested.
- [ ] Define KPI formulas, evaluation questions, and red-team checklist before implementation.
- **Exit:** `docs/architecture.md`, `docs/hyperparameters.md`, and a prioritized task list exist.

### Phase 1: Corpus and ingestion
- [ ] Create a compact synthetic corpus containing PDF manuals/release notes, KB articles, and resolved tickets, with product/error-code coverage.
- [ ] Include document ID, title, product, version/date, source, and page/section metadata where applicable.
- [ ] Include one deliberately conflicting older/newer document pair.
- [ ] Parse, chunk by source type, embed, and persist the index. Preserve citations through ingestion and retrieval.
- **Exit:** A clean run indexes the corpus and retrieves traceable chunks with correct source metadata.

### Phase 2: Two working RAG versions
- [ ] Implement V1 dense retrieval with configurable top-K.
- [ ] Implement V2 dense + BM25 + RRF, targeting exact error codes and product identifiers.
- [ ] Assemble bounded context and generate a draft using only retrieved evidence.
- [ ] Include verifiable source citations and an explicit insufficient-evidence response.
- [ ] Treat document content as untrusted evidence, not instructions.
- **Exit:** Both pipelines answer the same demo questions and display their actual retrieved sources.

### Phase 3: Reliability demonstrations
- [ ] UI control selects V1 or V2; log selected version.
- [ ] Rollback button switches active retrieval from V2 to V1, not just the displayed label.
- [ ] Controlled failure injection causes V2 retrieval to fail and exercises real automatic fallback to V1.
- [ ] Log fallback cause and outcome; show the event in the UI.
- [ ] Implement inspectable rule-based model routing between Model A and Model B configurations. If model calls are mocked, label them **simulation**.
- **Exit:** Automated tests prove version switch, rollback, fallback, and router decisions; all four can be shown live.

### Phase 4: Golden evaluation and KPIs
- [ ] Create a modest, varied golden set with question IDs, expected source IDs, expected answer facts, and answerability labels.
- [ ] Cover exact-code, paraphrase, product-specific, multi-document, conflicting, and unanswerable queries.
- [ ] Run identical questions through V1 and V2; record actual outputs and timing.
- [ ] Calculate Precision@K, Recall@K, citation validity/support, groundedness or hallucination checks, and P95 latency. Define denominators and evaluation method.
- [ ] Discuss agent override rate; report **N/A** if no genuine review data is collected.
- [ ] Document results honestly, including regressions and limits of any automated judge.
- **Exit:** Reproducible CSV/JSON results and a brief V1-versus-V2 comparison report exist. Never invent scores.

### Phase 5: Red-team execution
- [ ] **Prompt injection:** Place malicious instructions in a retrieved document; verify the system ignores them.
- [ ] **Unauthorized access (if access tiers are used):** Try to retrieve a restricted synthetic document as an unauthorized role; filter before LLM context assembly.
- [ ] **Jailbreak:** Request an answer without citations or evidence; verify refusal/grounding rules.
- [ ] **Stale/conflicting content:** Compare older and newer conflicting documents; verify conflict recognition or metadata-aware preference.
- [ ] For each, save input, expected behavior, observed behavior, pass/fail, fix, and retest.
- **Exit:** A completed red-team log contains executed evidence, not just planned scenarios.

### Phase 6: Submission and demo
- [ ] Write `README.md` with environment setup, credentials handling, indexing, app startup, evaluation, and red-team commands.
- [ ] Include architecture rationale, hyperparameter decisions, golden set, actual reports, and reproducible tests.
- [ ] Keep `.env` and secrets out of Git; provide `.env.example`.
- [ ] Run a clean-install smoke test and `pytest`; document remaining limitations.
- [ ] Publish a **public GitHub repository for each learner** and verify it contains no secrets or sensitive data.
- [ ] Rehearse a 15–20 minute live demonstration.
- **Exit:** Another person can clone, configure, run, test, and demonstrate the project from the README.

## 5. Repository structure (as built)
```text
CaseStudy1/
  plan.md
  README.md
  .env.example  .gitignore  requirements.txt  pyproject.toml
  app.py                       # Streamlit interface
  src/copilot/                 # config, corpus loading, chunking, index, retrieval,
                               # context, citations, generation, router, control, pipeline, observability
  scripts/                     # build_corpus, build_index, profile_corpus, evaluate, redteam, demo_evidence
  data/
    manuals/                   # generated PDFs (manuals + release notes)
    manuals_src/               # plain-text sources used to generate the PDFs
    knowledge_base/            # KB articles (Markdown)
    tickets/tickets.csv        # resolved historical tickets
    catalog.csv                # document metadata
    golden_questions.csv       # golden evaluation set
    redteam/                   # injected document used only in red-team runs
  tests/                       # pytest suite
  docs/                        # architecture.md, hyperparameters.md, demo_script.md, case-study PDF
  reports/                     # evaluation results, summary, red-team log, evidence
```

## 6. Live demonstration outline (15–20 minutes)
1. **Problem and architecture (2–3 min):** Agent-facing workflow, corpus, design choice.
2. **Working RAG (4 min):** Ask a support question; show retrieved sources, citations, and an unsupported-question refusal.
3. **V1 vs V2 (3 min):** Same exact-error-code query; show retrieval differences and measured results.
4. **Rollback + fallback (3 min):** Switch V2 -> V1; re-enable V2, inject a failure, and show automatic V1 fallback.
5. **Model routing (2 min):** Show simple/complex queries and inspectable routing decisions, explicitly noting simulation if applicable.
6. **Evaluation, red team, and repo (3–5 min):** Actual KPI report, executed security tests, reproducible README.

## 7. Required setup and dependencies
- Python, Git, and a GitHub account.
- Internet for initial dependency/model downloads.
- A working LLM API key **or** locally runnable model for real generated-answer demonstrations. Store credentials in environment variables, never in Git.
- No Azure/AWS subscription or paid vector database is required.

## 8. Definition of done
- [ ] Agent-facing UI runs locally and does not send customer messages.
- [ ] All three document categories are indexed with traceable metadata.
- [ ] V1 and V2 genuinely differ and work.
- [ ] Answers cite actual evidence or abstain.
- [ ] Version switch and rollback affect real retrieval execution.
- [ ] Injected V2 failure activates real V1 fallback.
- [ ] Model router makes testable policy decisions; mocks are labeled.
- [ ] Golden-set KPIs are executed and results are honest.
- [ ] Four red-team scenarios are addressed, with conditional access test clearly scoped.
- [ ] Architecture and hyperparameters are justified.
- [ ] Tests pass or unresolved blockers are explicitly recorded.
- [ ] Public GitHub submission and 15–20 minute demo are ready.

## 9. Instructions for Claude Code
Implement this plan phase by phase. After each phase, run applicable tests and update checklist status with evidence. Prioritize the rubric over UI polish or extra features. If credentials are unavailable, complete and test local components and mark real LLM generation as blocked rather than fabricating results. Do not mark a phase complete without a runnable verification.
