from itertools import combinations

import numpy as np
import pytest

from nvtrack.validation.pbo import probability_of_backtest_overfitting


def naive_logits(m: np.ndarray, s: int, metric: str) -> np.ndarray:
    """CSCV straight from the definition, recomputing every split from the rows."""
    blocks = np.array_split(np.arange(m.shape[0]), s)
    out = []
    for chosen in combinations(range(s), s // 2):
        rows_in = np.concatenate([blocks[b] for b in chosen])
        rows_out = np.concatenate([blocks[b] for b in range(s) if b not in chosen])

        def score(rows):
            x = m[rows]
            if metric == "mean":
                return x.mean(axis=0)
            return x.mean(axis=0) / x.std(axis=0, ddof=1)

        best = np.argmax(score(rows_in))
        oos = score(rows_out)
        rank = (oos < oos[best]).sum() + ((oos == oos[best]).sum() + 1) / 2
        omega = rank / (m.shape[1] + 1)
        out.append(np.log(omega / (1 - omega)))
    return np.array(out)


@pytest.mark.parametrize("metric", ["sharpe", "mean"])
def test_matches_a_direct_implementation(metric):
    m = np.random.default_rng(0).normal(0.001, 0.02, (203, 7))  # blocks of unequal size
    result = probability_of_backtest_overfitting(m, 6, metric)
    expected = naive_logits(m, 6, metric)
    np.testing.assert_allclose(result.logits, expected)
    assert result.n_combinations == 20
    assert result.pbo == pytest.approx(np.mean(expected <= 0))


def test_chunking_does_not_change_the_answer():
    m = np.random.default_rng(1).normal(0, 1, (160, 5))
    whole = probability_of_backtest_overfitting(m, 8)
    pieces = probability_of_backtest_overfitting(m, 8, chunk_size=7)
    np.testing.assert_array_equal(whole.logits, pieces.logits)
    # matrix products of other shapes may add in another order: equal to rounding
    np.testing.assert_allclose(whole.out_of_sample_best, pieces.out_of_sample_best, rtol=1e-12)
    np.testing.assert_allclose(whole.in_sample_best, pieces.in_sample_best, rtol=1e-12)


def test_pure_noise_is_overfit_about_half_the_time():
    values = [
        probability_of_backtest_overfitting(
            np.random.default_rng(seed).normal(0, 0.02, (400, 20)), 8
        ).pbo
        for seed in range(40)
    ]
    assert 0.4 <= np.mean(values) <= 0.6


def test_a_genuinely_better_configuration_is_not_overfit():
    m = np.random.default_rng(2).normal(0, 0.02, (800, 10))
    m[:, 3] += 0.01
    result = probability_of_backtest_overfitting(m, 16)
    assert result.n_combinations == 12870
    assert result.pbo == 0.0
    assert result.probability_of_loss == 0.0


def test_a_strategy_out_of_the_market_scores_zero_not_noise():
    rng = np.random.default_rng(3)
    m = rng.normal(0, 0.02, (320, 4))
    m[:, 0] = 0.0  # never invested (excess returns)
    m[:160, 1] = 0.0  # invested only in the second half
    result = probability_of_backtest_overfitting(m, 8)
    assert np.isfinite(result.logits).all()
    assert np.isfinite(result.in_sample_best).all()


def test_identical_configurations_share_the_middle_rank():
    column = np.random.default_rng(4).normal(0, 1, 64)
    m = np.column_stack([column, column, column])
    result = probability_of_backtest_overfitting(m, 4)
    np.testing.assert_allclose(result.logits, 0.0)  # rank 2 of 3: exactly the median
    assert result.pbo == 1.0


def test_rounding_differences_still_count_as_ties():
    column = np.random.default_rng(4).normal(0, 1, 64)
    m = np.column_stack([column, column * (1 + 4e-16), column])  # same strategy, rounded apart
    result = probability_of_backtest_overfitting(m, 4)
    np.testing.assert_allclose(result.logits, 0.0)


def test_an_infinite_selection_ties_only_with_another_infinity():
    rng = np.random.default_rng(5)
    m = rng.normal(0, 1, (64, 3))
    m[:, 0] = 0.01  # constant positive return: Sharpe is +inf in every block set
    result = probability_of_backtest_overfitting(m, 4)
    # selected every time, and alone at the top out of sample: rank 3 of 3
    np.testing.assert_allclose(result.logits, np.log(0.75 / 0.25))
    assert result.pbo == 0.0


def test_rejects_bad_inputs():
    m = np.zeros((64, 3))
    with pytest.raises(ValueError, match="even"):
        probability_of_backtest_overfitting(m, 5)
    with pytest.raises(ValueError, match="2 rows per partition"):
        probability_of_backtest_overfitting(m[:10], 8)
    with pytest.raises(ValueError, match="N >= 2"):
        probability_of_backtest_overfitting(m[:, :1], 4)
    with pytest.raises(ValueError, match="finite"):
        probability_of_backtest_overfitting(np.full((64, 3), np.nan), 4)
    with pytest.raises(ValueError, match="metric"):
        probability_of_backtest_overfitting(m, 4, "sortino")
