# Resilience demonstration (REAL LLM)

## 1. Primary model outage (SIMULATE_LLM_FAILURE=primary)
- Status: **withheld**; generation fallback: True; model used: `openai/gpt-6-luna`

    route [ok] FACTUAL (complexity) -> Model A
    retrieve [ok] V1-dense returned 5 chunks
    evidence_gate [pass] best dense similarity 0.623 >= 0.3
    context [ok] 2 cross-reference chunk(s) added; 6 sources, 2623/4800 chars; 1 superseded chunk(s) excluded; 0 line(s) quarantined
    route [ok] final: Model B (anthropic/claude-sonnet-5.5); high-risk context (conflicting sources or internal document) -> Model B
    generate [failed] primary anthropic/claude-sonnet-5.5 attempt 1: simulated model outage for anthropic/claude-sonnet-5.5 (SIMULATE_LLM_FAILURE=primary)
    generate [failed] primary anthropic/claude-sonnet-5.5 attempt 2: simulated model outage for anthropic/claude-sonnet-5.5 (SIMULATE_LLM_FAILURE=primary)
    fallback [activated] switching to backup model openai/gpt-6-luna
    generate [ok] backup openai/gpt-6-luna attempt 1 (real=True)
    validate [withheld] citation_valid=True, groundedness=0.75

## 2. All models down (SIMULATE_LLM_FAILURE=all)
- Status: **extractive**; answer shown to the agent:

    Issue Summary: What does error E102 mean on the RX-400?

    route [ok] FACTUAL (complexity) -> Model A
    retrieve [ok] V1-dense returned 5 chunks
    evidence_gate [pass] best dense similarity 0.623 >= 0.3
    context [ok] 2 cross-reference chunk(s) added; 6 sources, 2623/4800 chars; 1 superseded chunk(s) excluded; 0 line(s) quarantined
    route [ok] final: Model B (anthropic/claude-sonnet-5.5); high-risk context (conflicting sources or internal document) -> Model B
    generate [failed] primary anthropic/claude-sonnet-5.5 attempt 1: simulated model outage for anthropic/claude-sonnet-5.5 (SIMULATE_LLM_FAILURE=all)
    generate [failed] primary anthropic/claude-sonnet-5.5 attempt 2: simulated model outage for anthropic/claude-sonnet-5.5 (SIMULATE_LLM_FAILURE=all)
    fallback [activated] switching to backup model openai/gpt-6-luna
    generate [failed] backup openai/gpt-6-luna attempt 1: simulated model outage for openai/gpt-6-luna (SIMULATE_LLM_FAILURE=all)
    validate [extractive] extractive excerpts used after all model calls failed

## 3. Bad V2 deployment: automatic rollback
| Request | Active before | Executed | Fallback | Status | Auto-rollback in trace |
|---|---|---|---|---|---|
| 1 | V2 | V1-dense | True | withheld | False |
| 2 | V2 | V1-dense | True | withheld | False |
| 3 | V2 | V1-dense | True | withheld | False |
| 4 | V2 | V1-dense | True | withheld | False |
| 5 | V2 | V1-dense | True | sufficient | True |
| 6 | V1 | V1-dense | False | sufficient | False |

- Active after: **V1** (registry: V1)
- Health breaches: none (window reset after rollback)
- Registry rollback events: [('V2', 'V1', 'auto: verifier pass rate 0.20 < 0.85; fallback rate 1.00 > 0.3; P95 9040 ms > 8000 ms')]
