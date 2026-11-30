"""Bootstrap confidence intervals.

Idea: the 150 questions are one sample of all possible questions. To see how much the
score would move with a different sample, draw 150 questions WITH replacement many
times and recompute the score each time. The middle 95% of those scores is the 95% CI.
"""

import numpy as np


def bootstrap_ci(scores, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """scores: shape (n_questions,) or (n_runs, n_questions); NaN = missing (an error).
    Resamples QUESTIONS (columns). Repeated runs of one question stay together, because
    they are not independent samples."""
    m = np.atleast_2d(np.asarray(scores, dtype=float))
    keep = ~np.all(np.isnan(m), axis=0)
    m = m[:, keep]
    if m.shape[1] == 0:
        return float("nan"), float("nan"), float("nan")
    per_q = np.nanmean(m, axis=0)  # average over runs, one value per question
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_q), size=(n_boot, len(per_q)))
    boots = per_q[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(per_q.mean()), float(lo), float(hi)


def percentile(values, q: float) -> float:
    v = [x for x in values if x is not None]
    return float(np.percentile(v, q)) if v else float("nan")


def paired_bootstrap_diff(a, b, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """CI for mean(b) - mean(a) when a and b score the SAME questions.

    Pairing removes the question-difficulty noise that both systems share, so the CI is
    much narrower than comparing two separate CIs. Each array: (n_questions,) or
    (n_runs, n_questions); columns must be the same questions in the same order."""
    pa = np.nanmean(np.atleast_2d(np.asarray(a, dtype=float)), axis=0)
    pb = np.nanmean(np.atleast_2d(np.asarray(b, dtype=float)), axis=0)
    keep = ~(np.isnan(pa) | np.isnan(pb))
    d = pb[keep] - pa[keep]
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi)
