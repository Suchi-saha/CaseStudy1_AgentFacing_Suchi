# Live-demo evidence

Generator: **REAL LLM**. Captured by `scripts/demo_evidence.py`; request IDs match `logs/demo/requests.jsonl`.

## 1. V2 (hybrid) query: `What does error E-0x7F3A mean on the LX-200 and how do I fix it?`
- Active version: V2; retriever executed: **V2-hybrid-rrf**; status: sufficient; request 54e18716d7f7

| rank | document | section | method | score | dense_sim |
|---|---|---|---|---|---|
| 1 | TKT-22112 | Ticket E-0x7F3A | hybrid-rrf | 0.0328 | 0.606 |
| 2 | MAN-LX200-CFG-2025 | Boot Errors | hybrid-rrf | 0.0323 | 0.501 |
| 3 | KB-1072 | Cause | hybrid-rrf | 0.0308 | 0.419 |
| 4 | KB-1072 | Symptoms | hybrid-rrf | 0.0306 | 0.469 |
| 5 | MAN-LX200-CFG-2025 | Front matter | hybrid-rrf | 0.0293 | 0.425 |

## 2. Rollback V2 -> V1
- previous: V2, new: **V1**, timestamp: 2026-12-12T06:24:06+00:00, reason: demo: V2 ranking judged regressive for the hex code query

## 3. Same query after rollback (V1 dense)
- Active version: V1; retriever executed: **V1-dense**; status: sufficient; request dcd2c4ad832f

| rank | document | section | method | score | dense_sim |
|---|---|---|---|---|---|
| 1 | TKT-22112 | Ticket E-0x7F3A | dense | 0.606 | 0.606 |
| 2 | MAN-LX200-CFG-2025 | Boot Errors | dense | 0.5006 | 0.501 |
| 3 | KB-1072 | Symptoms | dense | 0.4687 | 0.469 |
| 4 | MAN-RX400-TS-2025 | Error Code Summary | dense | 0.4336 | 0.434 |
| 5 | MAN-LX200-CFG-2025 | Front matter | dense | 0.4255 | 0.425 |

## 4. Injected primary (V2) failure -> automatic fallback to V1
- Failure injected: injected by operator (simulated primary retriever failure)
- Primary: V2-hybrid-rrf; fallback: V1-dense; outcome: V1 served 5 hits; timestamp: 2026-12-12T06:24:11.225+00:00
- Retriever executed: **V1-dense**; status: sufficient; request f4daf2147cbf

| rank | document | section | method | score | dense_sim |
|---|---|---|---|---|---|
| 1 | TKT-22112 | Ticket E-0x7F3A | dense | 0.606 | 0.606 |
| 2 | MAN-LX200-CFG-2025 | Boot Errors | dense | 0.5006 | 0.501 |
| 3 | KB-1072 | Symptoms | dense | 0.4687 | 0.469 |
| 4 | MAN-RX400-TS-2025 | Error Code Summary | dense | 0.4336 | 0.434 |
| 5 | MAN-LX200-CFG-2025 | Front matter | dense | 0.4255 | 0.425 |

## 5. Model-router decisions

| Query | Classification | Selected model | Model id | Reason |
|---|---|---|---|---|
| What does error E102 mean? | FACTUAL | Model A | `anthropic/claude-haiku-5.5` | single factual lookup with no troubleshooting or comparison keywords -> lower-cost model |
| Compare errors E102 and E205 and recommend troubleshooting steps. | COMPARISON | Model B | `anthropic/claude-sonnet-5.5` | 2 distinct error codes ['e102', 'e205'] in one query -> comparison needs multi-document reasoning |
| The router power light is amber and the box keeps shutting off. What should I check? | TROUBLESHOOTING | Model B | `anthropic/claude-sonnet-5.5` | troubleshooting/decision keywords ['keeps', 'what should'] -> procedure synthesis needs the more capable model |
| How do I configure the RX-900 quantum router? | TROUBLESHOOTING | Model B | `anthropic/claude-sonnet-5.5` | troubleshooting/decision keywords ['how do i'] -> procedure synthesis needs the more capable model |

## 6. Insufficient-evidence path (unknown product ID)
- Status: **insufficient**; gate: identifier(s) ['rx-900'] do not appear anywhere in the corpus; request cbc48088aebb
- Answer shown to agent: I could not find sufficient supporting information in the available knowledge base to provide a reliable resolution. Please escalate this issue for further investigation.
