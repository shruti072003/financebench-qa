import math

import numpy as np

from fbqa.evals.stats import bootstrap_ci


def test_ci_contains_mean_and_is_ordered():
    scores = np.array([1] * 60 + [0] * 40)
    mean, lo, hi = bootstrap_ci(scores)
    assert mean == 0.6
    assert lo < mean < hi
    assert 0.48 < lo < 0.53 and 0.67 < hi < 0.72  # ~ ±1.96 * sqrt(.6*.4/100)


def test_ci_is_deterministic_with_seed():
    s = np.random.default_rng(1).integers(0, 2, 150)
    assert bootstrap_ci(s, seed=3) == bootstrap_ci(s, seed=3)


def test_nan_questions_are_dropped_not_counted_as_zero():
    mean, _, _ = bootstrap_ci([1, 1, float("nan"), 0])
    assert math.isclose(mean, 2 / 3)


def test_multiple_runs_average_per_question():
    runs = [[1, 0, 1], [1, 1, 1]]  # question 2 is right in one of two runs
    mean, _, _ = bootstrap_ci(runs)
    assert math.isclose(mean, (1 + 0.5 + 1) / 3)


def test_paired_diff_is_narrower_than_unpaired_when_questions_share_difficulty():
    from fbqa.evals.stats import paired_bootstrap_diff
    rng = np.random.default_rng(0)
    easy = rng.integers(0, 2, 150)            # shared question difficulty
    a = easy.copy()
    b = easy.copy(); b[:15] = 1               # b fixes some questions
    d, lo, hi = paired_bootstrap_diff(a, b)
    assert d > 0 and lo > 0                   # paired test sees a real gain
    _, alo, ahi = bootstrap_ci(a)
    assert (hi - lo) < (ahi - alo)
