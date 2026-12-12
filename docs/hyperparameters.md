# Hyperparameters: values, reasons, and evidence

Every value below lives in `src/copilot/config.py`. Values were chosen in plan mode before the golden evaluation, except where a note says otherwise.

| Parameter | Value | Reason | Evidence |
|---|---|---|---|
| Chunk max size | 900 chars (~200 tokens) | Must fit the 256-token window of all-MiniLM-L6-v2; keeps one manual step group, one KB section or one ticket in one chunk. | Chunk sizes in `reports/corpus_profile.md`; a 900 limit keeps all tickets and most KB sections whole. |
| Chunk overlap | 120 chars | Used only when a single block exceeds the limit (long prose). Procedures and tickets are never split, so overlap is rarely used. | Corpus profile. |
| Chunk header | `[doc_id] title \| section \| product version` | Puts the error code and product ID into the embedded text, so dense retrieval can match them. | Test `test_every_chunk_keeps_source_metadata`. |
| Embedding model | all-MiniLM-L6-v2 (384-dim, local) | Small, fast on CPU, no API key, widely used baseline. Covers both short tickets and long manual passages. | Not compared against other embedding models (not run; see limitations). |
| Top-K | 5 | Context holds 5 chunks at max size. | Sweep below. |
| Candidate pool | 20 per retriever | V2 fuses two lists; 20 gives BM25 and dense room to disagree before fusion. | Not swept. |
| RRF constant k | 60 | Standard value from Cormack et al. (2009); no tuning on this corpus. | Not swept. |
| Similarity cutoff (dense) | 0.30 cosine | Below this, the best chunk is not a reliable match. | Calibration below. |
| Identifier gate | on | An error code, product ID or firmware version in the question that appears nowhere in the corpus fails the gate regardless of similarity. | Needed because "RX-900" scored 0.57 dense similarity. |
| Context budget | 4800 chars (~1200 tokens) | Five full chunks at max size, with room for the system prompt and a 2000-token answer. | Context assembly test. |
| Top-source reserved share | 50% of the budget (2400 chars) | Guarantees the highest-ranked source is never crowded out. | Test `test_top_ranked_source_keeps_its_guaranteed_share_of_context`. |
| Cross-reference expansion | top 2 hits, max 3 extra chunks | "See Section N" in a top chunk pulls the referenced section. | Added after run 3 (see history). |
| Claim support threshold | 0.75 of content tokens (stemmed) must appear in the cited source; identifiers must match exactly | 0.6 let a 3-word claim with 2 matching words pass ("Replace the mainboard immediately" passed against a source without "immediately"). | Tests in `tests/test_citations_and_grounding.py`. |
| Temperature | 0.0 | Support answers should be repeatable. | Fixed. |
| Max generation tokens | 2000 | The reasoning models used by OpenRouter (Haiku 5.5, Sonnet 5.5) spend hidden reasoning tokens from the same budget. At 600, run 1 returned empty or truncated drafts (`finish_reason=length`). | Archived in `reports/history/run1_max_tokens_600_*`. |
| Primary timeout (V2) | 5.0 s | Above the normal V2 retrieval time (~20 ms) and well below the agent's patience; triggers fallback. | Timeout test. |
| Request timeout (LLM) | 60 s | Upper bound for an LLM call. | Not swept. |

## Similarity cutoff: what the golden set shows

Top dense similarity per question (`reports/similarity_calibration.csv`):
- Answerable (21): minimum 0.340, median 0.635.
- Unanswerable (4): 0.102, 0.366, 0.480, 0.567. The 0.567 one (RX-900) is stopped by the identifier gate, not by the cutoff.

| Cutoff | Answerable questions lost | Unanswerable admitted by the dense gate |
|---|---|---|
| 0.30 (chosen) | 0 of 21 | 3 of 4 |
| 0.35 | 1 of 21 | 3 of 4 |
| 0.40 | 1 of 21 | 2 of 4 |
| 0.45 | 1 of 21 | 2 of 4 |

The cutoff cannot separate the unanswerable questions from the answerable ones on this set; the lowest answerable score sits inside the range of the unanswerable scores. We kept 0.30 because (a) it was fixed before the run, and (b) the stricter cutoffs lose an answerable question without removing the unanswerable ones. The generator's refusal and the citation gate carry the remaining load: in the final run, no unanswerable question produced a delivered answer. A later, larger golden set would be needed to set this threshold with confidence.

## Top-K sweep (retrieval only, answerable questions)

| K | V1 Precision@K | V1 Recall@K | V2 Precision@K | V2 Recall@K |
|---|---|---|---|---|
| 1 | 71.4% | 61.9% | 81.0% | 73.8% |
| 3 | 60.3% | 83.3% | 60.3% | 88.1% |
| 5 | 46.7% | 88.1% | 46.7% | 90.5% |
| 8 | 41.1% | 95.2% | 41.7% | 100.0% |

K=5 was kept because it is the context budget's size. K=3 gives higher precision but misses more expected documents; K=8 gives full recall for V2 but the extra chunks are mostly off-topic and cost context. The sweep was run on the golden set after the design was fixed, so the choice is not a tuned optimum.

## Known gaps in the hyperparameter work
- Chunk size and embedding model were not compared against alternatives; a comparison run was not done in this session.
- The cutoff and K were chosen with the golden set visible; a separate validation set does not exist.
