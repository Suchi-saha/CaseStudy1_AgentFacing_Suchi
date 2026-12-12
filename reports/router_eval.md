# Router evaluation (V1, answerable golden questions, real models)

Generator: **REAL LLM**. Costs are OpenRouter-reported usage.cost.

| policy          |   groundedness |   citation_valid_rate |   delivered_rate |   p95_ms |   total_cost_usd |   cost_per_question_usd | model_mix                                                      |   cascades |
|:----------------|---------------:|----------------------:|-----------------:|---------:|-----------------:|------------------------:|:---------------------------------------------------------------|-----------:|
| always Model A  |         0.9241 |                     1 |           0.619  |    21977 |          0.1352  |                0.006438 | anthropic/claude-haiku-5.5: 13, anthropic/claude-sonnet-5.5: 8 |          8 |
| always Model B  |         0.8678 |                     1 |           0.4286 |    11946 |          0.29862 |                0.01422  | anthropic/claude-sonnet-5.5: 21                                |          0 |
| routed (policy) |         0.8613 |                     1 |           0.381  |    13553 |          0.25168 |                0.011985 | anthropic/claude-sonnet-5.5: 17, anthropic/claude-haiku-5.5: 4 |          6 |

Routed vs always-Model-B: groundedness ratio 0.99 (target >= 0.95), cost ratio 0.84 (target <= 0.40).

Target met: **no**.

Sample size is 21 questions; differences of one or two questions are not meaningful.
