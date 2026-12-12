# 15–20 minute demonstration script

Written for: the presenter (one learner) and the audience of assessors and other groups.

Before you start:
```bash
cd CaseStudy1
source .venv/bin/activate            # or your environment
streamlit run app.py                 # opens http://localhost:8501
```
Check the sidebar shows **REAL LLM** (or state clearly that you are running SIMULATED). Keep `reports/demo_evidence.md` open as backup evidence.

## 1. Problem and architecture (2–3 min)
Say: the support desk searches three sources with no single search. The copilot drafts a cited answer for an agent; it never sends anything.
Show: `docs/architecture.md`, the runtime flow diagram. Name the rejected alternatives (re-ranker, full graph) and why.

## 2. Working copilot with citations (4 min)
Tab **Copilot**, tier1 role, active version V2.
Ask: `What does error E102 mean on the RX-400?`
Point out: the status badge, the citation table (document, section, page, revision), the "Conflict detected" warning for the superseded 2022 manual.
Ask (refusal): `How do I configure the RX-900 quantum router?`
Point out: "INSUFFICIENT EVIDENCE"; the gate reason says the identifier RX-900 is not in the corpus; no model call happened.

## 3. V1 versus V2 on the same exact-code query (3 min)
Ask: `What does error E-0x7F3A mean on the LX-200 and how do I fix it?`
Show the retrieval table (scores and dense similarity). Note the top chunk is the ticket for this code.
Show `reports/topk_sweep.csv` / the Evaluation tab: V2 is better at rank 1 (81% vs 71% precision). Then say plainly: the end-to-end answers did not improve with V2 in this run; V1 had higher groundedness. Do not oversell V2.

## 4. Rollback and fallback (3–4 min)
Rollback:
1. Active version V2 (sidebar). Ask the E-0x7F3A question again; note the executed retriever is V2-hybrid-rrf.
2. Click **Roll back V2 -> V1** (enter a reason first). The sidebar shows V1; the retrieval table now shows `dense` method rows and `V1-dense` as executed.
3. Show the Observability tab: the `rollback` event with previous version, new version, timestamp and reason.

Fallback:
1. Set the version back to V2 (the selector).
2. Click **Simulate primary (V2) retriever failure on next query**.
3. Ask any question. The red FALLBACK ACTIVATED banner appears; the trace shows `primary: failed`, `fallback: activated`; the events tab shows the fallback record with the injected reason.

## 5. Model routing (2 min)
Tab **Evaluation & red team**, top table. Read two rows aloud:
- `What does error E102 mean?` -> FACTUAL -> Model A (Haiku 5.5), reason: no troubleshooting or comparison keywords.
- `Compare errors E102 and E205 and recommend troubleshooting steps.` -> COMPARISON -> Model B (Sonnet 5.5), reason: two distinct error codes.
Say the policy is rule-based and inspectable, and that both models were called for real in the evaluation (`llm_model_id` column in `reports/evaluation_results.csv`).

## 6. Evaluation and red team (3–5 min)
Open the **Evaluation & red team** tab, KPI table.
Be explicit about the misses: Recall@5 for V1 (88.1%), citation accuracy and groundedness (~75–79%, target 90–95%), hallucination (21–25%, target ≤5%), P95 latency (~10–11 s, target 8 s). Refusal correctness (100%) and precision@5 (46.7%) met their targets.
Red team table: all four tests fail with mitigations off and pass with them on, except RT-01 whose baseline passed in the final run (the model resisted the injection that time; it failed in run 3). Say this; it is evidence of nondeterminism, not of safety.

## 7. Repository and reproducibility (1–2 min)
Show the README sections: install, `.env.example`, and the reproduce commands. Mention that `.env` is git-ignored and that no key is in the repository.

## Backup questions
- *Why not a re-ranker?* The bottleneck was which chunks reached the context, not the order inside the pool; a re-ranker adds a model without fixing that.
- *Why is V2 not better end to end?* Hypothesis (not verified): V2 surfaces more chunks from the same document and those crowd out the section that holds the procedure; the expansion step helps only for explicit cross-references. We did not test this.
- *Is the 0.30 cutoff tuned?* It was chosen before the run and is not separated from the unanswerable questions on this set; see hyperparameters.
- *Did anything send to a customer?* No. There is no send path in the code; drafts are displayed only.
