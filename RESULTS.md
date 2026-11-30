# Results

Each row is one change, measured on the same 150 FinanceBench questions.
The first row is the baseline. Every later change is compared with it.

## Retrieval (free, no LLM)

Dense search only (`bge-base-en-v1.5`, 1,000-char chunks, 50,905 chunks over 84 filings).
"Evidence page in top-k" = at least one FinanceBench evidence page is among the k chunks returned.
95% bootstrap CIs over the 150 questions.

| k | All 84 filings searched | Search limited to the right filing (oracle) | Right filing in top-k (all searched) |
|---|---|---|---|
| 1 | 14.7% (9.3-20.7) | 32.0% (24.7-39.3) | 41.3% |
| 4 | 32.0% (24.7-39.3) | 56.0% (48.0-64.0) | 73.3% |
| 8 | **42.7% (34.7-50.7)** | **67.3% (60.0-74.7)** | 82.0% |
| 16 | 56.7% (48.7-64.7) | 76.7% (70.0-83.3) | 92.0% |
| 32 | 65.3% (58.0-72.7) | | 93.3% |

Findings:
- At k=8 (the baseline setting), the evidence page is missing for more than half the questions.
  So baseline answer accuracy can be at most about 43% from retrieved evidence.
- 18% of the time, no chunk from the right filing is in the top 8. Many filings use the same
  words ("total revenue", "capital expenditures"), so vector search mixes up companies and years.
- Limiting search to the right filing raises recall@8 from 42.7% to 67.3%, and the CIs do not overlap.
  This is an *oracle* upper bound: it uses the true filing name. Next, the agent must find the
  company and year from the question itself (a `search(query, company, year)` tool).
- Even inside the right filing, a third of evidence pages are missed at k=8. Next candidates:
  keyword search for exact line items, a reranker, and table-aware chunks.

## End-to-end

Baseline: dense top-8 over all filings, one LLM call. Answers by `gpt-5.6-luna` (reasoning effort medium),
judged by `gpt-5.6-terra`. 150 questions x 3 runs; 95% bootstrap CIs resample questions.

| Metric | Baseline |
|---|---|
| **Accuracy** | **31.1% (24.0-38.4)** |
| - metrics-generated | 25.3% (14.0-38.0) |
| - domain-relevant | 28.0% (16.0-40.7) |
| - novel-generated | 40.0% (27.3-53.3) |
| Accuracy when the evidence page was retrieved | 56.8% |
| Accuracy when the evidence page was missed | 12.0% |
| Accuracy of answers it did not refuse | 76.2% |
| Refusals (every question is answerable) | 59.8% |
| Citation precision | 39.2% (31.3-47.4) |
| Citation recall | 32.6% |
| Judge agreement with the ±1% code check (n=156) | 98.7% |
| Answer cost per question | $0.0004 |
| Total cost, 450 answers + 450 judgments | $0.94 |
| Latency p50 / p95 | 2.1 s / 3.9 s |

Run-to-run stability: the three runs scored 30.7%, 32.0% and 30.7%. Only 6 of 150 questions changed outcome between runs.

## What failed and why

**1. The main failure is refusal, not hallucination.** The model refuses 60% of the time. When it does answer,
it is right 76% of the time. It refuses far more when the evidence page was not retrieved (76%) than when it was (38%).
So the model is grounded: it says "missing" instead of guessing from memory.

**2. Retrieval returns part of a page, and the answer needs the whole page.** In run 0, 24 answers were refusals
even though an evidence page was retrieved. In 24 of the 25 retrieved evidence pages behind them, only some of the
page's chunks were retrieved. Example: the cash flow statement header was retrieved, but the capex line was in
another chunk of the same page. 13 of these 24 questions also needed a second page (for example the balance sheet
plus the cash flow statement), and only one was retrieved.

**3. The evidence-page metric is strict.** When the evidence page was missed, the model still answered 62 times
and was right in half of them. Filings repeat numbers (the statements, MD&A, the next year's 10-K), so a correct
number can come from a page that FinanceBench did not label. Retrieval recall and citation precision are therefore
lower bounds.

**4. The judge looks reliable on the easy case.** On number answers it agrees with the ±1% code check 98.7% of the time.
This does not yet show that it is reliable on sentence answers; that needs hand labels.

Next experiments, each measured against this baseline:
- Return the whole page for each retrieved chunk ("small-to-big" retrieval). Addresses failure 2 directly.
- Filter search by the company and year named in the question.
- Keyword search fused with vector search, then a reranker.
