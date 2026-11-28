# Results

Each row is one change, measured on the same 150 FinanceBench questions.
Week 1 is the baseline. Every later change is compared with it.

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
- At k=8 (the week-1 setting), the evidence page is missing for more than half the questions.
  So the week-1 answer accuracy can be at most about 43% from retrieved evidence.
- 18% of the time, no chunk from the right filing is in the top 8. Many filings use the same
  words ("total revenue", "capital expenditures"), so vector search mixes up companies and years.
- Limiting search to the right filing raises recall@8 from 42.7% to 67.3%, and the CIs do not overlap.
  This is an *oracle* upper bound: it uses the true filing name. In week 2 the agent must find the
  company and year from the question itself (a `search(query, company, year)` tool).
- Even inside the right filing, a third of evidence pages are missed at k=8. Candidates for week 2:
  keyword search for exact line items, a reranker, and table-aware chunks.

## End-to-end

_Filled in after the first paid run._

## What failed and why

_Filled in from traces of wrong answers._
