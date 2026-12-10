import numpy as np
import pytest

from bayesian_dialysis_risk.preprocess import standardize_train_test


def test_training_statistics_only_and_binary_unchanged():
    train = np.array([[10, 0], [20, 1], [30, 0]])
    test = np.array([[40, 1], [50, 0]])
    train_original, test_original = train.copy(), test.copy()

    train_std, test_std = standardize_train_test(train, test, standardize_indices=[0])

    mean = train[:, 0].mean()
    sd = train[:, 0].std(ddof=0)
    np.testing.assert_allclose(train_std[:, 0], (train[:, 0] - mean) / sd)
    np.testing.assert_allclose(test_std[:, 0], (test[:, 0] - mean) / sd)
    np.testing.assert_array_equal(train_std[:, 1], train[:, 1])
    np.testing.assert_array_equal(test_std[:, 1], test[:, 1])
    np.testing.assert_array_equal(train, train_original)
    np.testing.assert_array_equal(test, test_original)


def test_empty_indices_returns_independent_copies():
    train = np.array([[1, 0], [2, 1]])
    test = np.array([[3, 0]])
    a, b = standardize_train_test(train, test, standardize_indices=[])
    np.testing.assert_array_equal(a, train)
    np.testing.assert_array_equal(b, test)
    assert not np.shares_memory(a, train)
    assert not np.shares_memory(b, test)


@pytest.mark.parametrize("indices", [[-1], [2], [0, 0], [0.5], [True]])
def test_invalid_indices(indices):
    with pytest.raises(ValueError):
        standardize_train_test(
            np.ones((3, 2)), np.ones((2, 2)), standardize_indices=indices
        )
