"""Uncertainty reporting. A rate without an interval is not a measurement."""

from __future__ import annotations

import pytest

from lang2act.stats import mean_ci, significant, two_proportion_p, wilson


def test_wilson_does_not_claim_certainty_from_a_perfect_score():
    """The reason Wilson is used instead of the normal approximation.

    30/30 under the normal approximation is [1.0, 1.0] -- it asserts certainty
    from thirty samples. That is the specific wrong claim this project must not
    make, since its v1 headline is a perfect score.
    """
    ci = wilson(30, 30)
    assert ci.point == 1.0
    assert 0.85 < ci.low < 0.90
    assert ci.high == pytest.approx(1.0)


def test_wilson_interval_narrows_as_n_grows():
    widths = [wilson(n // 2, n).high - wilson(n // 2, n).low for n in (10, 100, 1000)]
    assert widths[0] > widths[1] > widths[2]


def test_wilson_is_bounded_and_contains_the_point_estimate():
    for k, n in ((0, 10), (1, 10), (5, 10), (9, 10), (10, 10), (0, 1), (1, 1)):
        ci = wilson(k, n)
        assert 0.0 <= ci.low <= ci.point <= ci.high <= 1.0


def test_wilson_handles_an_empty_sample():
    ci = wilson(0, 0)
    assert (ci.point, ci.low, ci.high, ci.n) == (0.0, 0.0, 0.0, 0)


def test_wilson_clamps_successes_to_the_sample_size():
    assert wilson(12, 10).point == 1.0


def test_pct_formatting_carries_the_interval():
    text = wilson(81, 90).pct()
    assert text.startswith("90.0%")
    assert "[" in text and "," in text


def test_two_proportion_p_detects_a_real_gap_and_ignores_a_small_one():
    # A 90-vs-40 point gap over 50 trials each is not noise.
    assert two_proportion_p(45, 50, 20, 50) < 0.001
    # Four points over fifty trials each is.
    assert two_proportion_p(26, 50, 24, 50) > 0.5


def test_identical_rates_are_never_significant():
    assert two_proportion_p(10, 20, 10, 20) == pytest.approx(1.0)
    assert not significant(10, 20, 10, 20)


def test_two_proportion_p_is_symmetric():
    a = two_proportion_p(30, 50, 15, 50)
    b = two_proportion_p(15, 50, 30, 50)
    assert a == pytest.approx(b)


def test_mean_ci_on_a_constant_sample_has_zero_width():
    mean, low, high = mean_ci([5.0, 5.0, 5.0, 5.0])
    assert mean == 5.0 and low == pytest.approx(5.0) and high == pytest.approx(5.0)


def test_mean_ci_of_a_single_sample_is_a_point():
    assert mean_ci([3.0]) == (3.0, 3.0, 3.0)


def test_mean_ci_of_nothing_is_zero():
    assert mean_ci([]) == (0.0, 0.0, 0.0)
