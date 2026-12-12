# Hyperparameter sweep (retrieval only, golden set)

Answerable questions only for Precision/Recall (K = 5). Similarity columns cover all questions.

| configuration                 |   chunks |   V1_precision_at_5 |   V1_recall_at_5 |   V2_precision_at_5 |   V2_recall_at_5 |   answerable_top_sim_min |   answerable_top_sim_median |   unanswerable_top_sim_max |
|:------------------------------|---------:|--------------------:|-----------------:|--------------------:|-----------------:|-------------------------:|----------------------------:|---------------------------:|
| chunk 600 / MiniLM            |       57 |              0.4952 |           0.881  |              0.5143 |           0.881  |                   0.3397 |                      0.6397 |                     0.5671 |
| chunk 900 / MiniLM (shipped)  |       56 |              0.4667 |           0.881  |              0.4667 |           0.9048 |                   0.3397 |                      0.6347 |                     0.5671 |
| chunk 1200 / MiniLM           |       56 |              0.4667 |           0.881  |              0.4667 |           0.9048 |                   0.3397 |                      0.6347 |                     0.5671 |
| chunk 900 / bge-small-en-v1.5 |       56 |              0.4857 |           0.9048 |              0.5238 |           0.9524 |                   0.6569 |                      0.7812 |                     0.7195 |

The shipped configuration is marked. Differences of a few hundredths on 21 questions are within noise; a difference is only treated as real if it is consistent across V1, V2 and the similarity separation.
