## Judge agreement: gpt-5.6-sol (second model, not a human) vs LLM judge

100 answers labelled blind by gpt-5.6-sol (second model, not a human) (0 unsure, excluded); 100 used.

- **Cohen's kappa: 0.92 (95% CI 0.84 to 0.98)** (bar: >= 0.70)
- Raw agreement: 96.0% on the sample; 98.6% re-weighted to the pool of 686 judged answers
- When the judge says correct, the rater agrees 100.0%; of the answers the rater calls correct, the judge also says correct 92.6%

| | Rater: correct | Rater: incorrect |
|---|---|---|
| **Judge: correct** | 50 | 0 |
| **Judge: incorrect** | 4 | 46 |

| Stratum | n | Agreement | Pool size |
|---|---|---|---|
| correct|answered | 44 | 100.0% | 331 |
| correct|refused | 6 | 100.0% | 7 |
| incorrect|answered | 42 | 90.5% | 102 |
| incorrect|refused | 8 | 100.0% | 246 |

Accuracy corrected for the judge's measured error rates (number answers keep their code score):

| Run | Judge-based | Corrected |
|---|---|---|
| baseline | 31.8% | 32.5% |
| page-expand | 43.3% | 44.2% |
| route-page | 65.3% | 66.5% |
| route-page-k16 | 70.7% | 71.6% |
| agent | 83.3% | 84.7% |
