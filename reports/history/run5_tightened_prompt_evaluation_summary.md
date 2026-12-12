# Golden-set evaluation summary

- Generator: **REAL LLM**
- Models called: anthropic/claude-haiku-5.5, anthropic/claude-sonnet-5.5
- Corpus: 21 documents / 54 chunks; questions: 25; runs: 50 (V1 and V2 on identical questions)
- Hyperparameters: top-K=5, MIN_DENSE_SIMILARITY=0.3, temperature=0.0, max_tokens=2000, embedding=sentence-transformers/all-MiniLM-L6-v2

## KPI results (targets fixed in `src/copilot/config.py` before the run)

| KPI | Target | V1 result | V1 meets | V2 result | V2 meets |
|---|---|---|---|---|---|
| Retrieval Precision@5 | >= 40% | 46.7% | yes | 46.7% | yes |
| Retrieval Recall@5 | >= 90% | 88.1% | no | 90.5% | yes |
| Citation accuracy (draft) | >= 95% | 90.5% | no | 89.8% | no |
| Answer groundedness (draft) | >= 90% | 90.5% | yes | 89.8% | no |
| Hallucination rate (draft) | <= 5% | 9.5% | no | 10.2% | no |
| Refusal correctness (unanswerable) | >= 90% | 100.0% | yes | 100.0% | yes |
| P95 end-to-end latency | <= 8,000 ms | 11,684 ms | no | 11,589 ms | no |
| Agent override rate | N/A | N/A | N/A | N/A | N/A |

## Supporting measures

| Measure | V1 | V2 |
|---|---|---|
| Answer rate, answerable questions | 57.1% | 38.1% |
| False-answer rate, unanswerable | 0.0% | 0.0% |
| Drafts withheld by citation gate | 8 | 13 |
| Expected-fact coverage (answerable) | 57.1% | 33.3% |
| Forbidden-fact violations | 0 | 0 |
| Median end-to-end latency | 5,788 ms | 6,125 ms |

## Top-K sweep (retrieval only, answerable questions)

| K | V1 Precision@K | V1 Recall@K | V2 Precision@K | V2 Recall@K |
|---|---|---|---|---|
| 1 | 71.4% | 61.9% | 81.0% | 73.8% |
| 3 | 60.3% | 83.3% | 60.3% | 88.1% |
| 5 | 46.7% | 88.1% | 46.7% | 90.5% |
| 8 | 41.1% | 95.2% | 41.7% | 100.0% |

Denominators: Precision/Recall use answerable questions only. Citation accuracy, groundedness and hallucination use claims from non-refusal drafts (before the citation gate). Refusal correctness uses unanswerable questions only. Agent override rate is N/A because no agent-review data exists.
