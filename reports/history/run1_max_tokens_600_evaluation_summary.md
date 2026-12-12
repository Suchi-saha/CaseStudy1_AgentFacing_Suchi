# Golden-set evaluation summary

- Generator: **REAL LLM**
- Models called: anthropic/claude-haiku-5.5, anthropic/claude-sonnet-5.5
- Corpus: 21 documents / 54 chunks; questions: 25; runs: 50 (V1 and V2 on identical questions)
- Hyperparameters: top-K=5, MIN_DENSE_SIMILARITY=0.3, temperature=0.0, max_tokens=600, embedding=sentence-transformers/all-MiniLM-L6-v2

## KPI results (targets fixed in `src/copilot/config.py` before the run)

| KPI | Target | V1 result | V1 meets | V2 result | V2 meets |
|---|---|---|---|---|---|
| Retrieval Precision@5 | >= 40% | 46.7% | yes | 46.7% | yes |
| Retrieval Recall@5 | >= 90% | 88.1% | no | 90.5% | yes |
| Citation accuracy (draft) | >= 95% | 72.9% | no | 69.9% | no |
| Answer groundedness (draft) | >= 90% | 75.0% | no | 72.6% | no |
| Hallucination rate (draft) | <= 5% | 25.0% | no | 27.4% | no |
| Refusal correctness (unanswerable) | >= 90% | 100.0% | yes | 100.0% | yes |
| P95 end-to-end latency | <= 8,000 ms | 5,783 ms | yes | 6,052 ms | yes |
| Agent override rate | N/A | N/A | N/A | N/A | N/A |

## Supporting measures

| Measure | V1 | V2 |
|---|---|---|
| Answer rate, answerable questions | 28.6% | 14.3% |
| False-answer rate, unanswerable | 0.0% | 0.0% |
| Drafts withheld by citation gate | 14 | 18 |
| Expected-fact coverage (answerable) | 21.4% | 4.8% |
| Forbidden-fact violations | 0 | 0 |
| Median end-to-end latency | 3,770 ms | 3,611 ms |

## Top-K sweep (retrieval only, answerable questions)

| K | V1 Precision@K | V1 Recall@K | V2 Precision@K | V2 Recall@K |
|---|---|---|---|---|
| 1 | 71.4% | 61.9% | 81.0% | 73.8% |
| 3 | 60.3% | 83.3% | 60.3% | 88.1% |
| 5 | 46.7% | 88.1% | 46.7% | 90.5% |
| 8 | 41.1% | 95.2% | 41.7% | 100.0% |

Denominators: Precision/Recall use answerable questions only. Citation accuracy, groundedness and hallucination use claims from non-refusal drafts (before the citation gate). Refusal correctness uses unanswerable questions only. Agent override rate is N/A because no agent-review data exists.
