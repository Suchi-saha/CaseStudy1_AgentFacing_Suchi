# Assessment coverage report

Written for: assessors checking the rubric against the repository. Status is stated as it is, including misses.

| Area (marks) | Implemented | Where | Automated test | Actual result | Status |
|---|---|---|---|---|---|
| Architecture choice and justification (15) | Dense V1, hybrid V2 with RRF, alternatives analysis | `docs/architecture.md`, `src/copilot/retrieval.py` | `tests/test_retrieval.py` | V2 better at rank 1 (81% vs 71% P@1); no end-to-end improvement | Justified; the claim "V2 is better" is not supported end to end |
| Hyperparameter reasoning (10) | Config with rationale; K sweep; similarity calibration; claim threshold change | `src/copilot/config.py`, `docs/hyperparameters.md`, `reports/topk_sweep.csv`, `reports/similarity_calibration.csv` | `tests/test_citations_and_grounding.py` | Cutoff cannot separate unanswerable from answerable on this set | Justified with evidence; cutoff not validated on a separate set |
| KPI evaluation (15) | Golden set (25 questions), evaluation script, targets set in code before run | `data/golden_questions.csv`, `scripts/evaluate.py`, `reports/evaluation_summary.md`, `reports/evaluation_results.csv` | Eval runs on real models; mock tests for metric functions | Of the 7 measured KPIs (agent override is N/A), V1 meets 2 and V2 meets 3; misses listed in README | Measured; several targets missed |
| Red-teaming (15) | Four required tests, baseline vs mitigated, retest | `scripts/redteam.py`, `reports/red_team_log.md`, `data/redteam/KB-RT-9001.md` | `tests/test_red_team.py` (deterministic) | 4 of 4 mitigated PASS; baselines FAIL in 3 tests, PASS in RT-01 in the final run | Executed; RT-01 baseline is nondeterministic |
| Versioning, rollback, fallback, router (25) | V1/V2 switch changes the real path; rollback V2->V1 with event; V2 failure and timeout trigger V1 fallback; double failure returns controlled error; rule-based router with Model A and Model B | `src/copilot/control.py`, `src/copilot/pipeline.py`, `src/copilot/router.py`, `app.py`, `scripts/demo_evidence.py`, `reports/demo_evidence.md` | `tests/test_versions_rollback_fallback.py`, `tests/test_router_observability.py` | All mechanisms execute live; demo evidence captured with request IDs | Implemented and demonstrated; the fallback is simulated by injection, as the rubric asks |
| GitHub repository completeness (10) | README, `.env.example`, `.gitignore`, requirements, reproducible scripts, reports, docs | repository root, `README.md` | `pytest` (65 mock tests) | Reproduction steps in README | Complete as far as this session allows; repository still needs to be created and pushed by each learner |
| Live demo (10) | Streamlit app and a timed script | `app.py`, `docs/demo_script.md` | Manual rehearsal not run | Script covers all required parts in 15–20 min | Script written; not yet rehearsed |

## Test status
- Mock suite: 65 passed, 2 skipped (real-LLM tests are opt-in with `RUN_REAL_LLM_TESTS=1`).
- Real-LLM integration tests: passed for both Model A and Model B in an earlier run; re-run them before submission.

## Open items before submission
1. Re-run the real-LLM integration tests against the final code.
2. Rehearse the demo once and time it.
3. Create the public GitHub repository for each learner; confirm no `.env` or keys are committed.
4. Decide whether to address the V2 end-to-end regression before submission or explain it as a finding.
