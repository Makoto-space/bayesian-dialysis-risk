# tests/test_standardize_numeric.py

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import NotFittedError

from bayesian_dialysis_risk.preprocess import standardize_numeric


def test_standardize_numeric_infers_numeric_columns():
    """Numeric columns should be standardized when numeric_cols is omitted."""
    df = pd.DataFrame(
        {
            "age": [40, 50, 60, 70],
            "gfr": [90, 80, 70, 60],
            "sex": ["F", "M", "F", "M"],
        }
    )

    df_out, scaler, cols = standardize_numeric(df)

    assert cols == ["age", "gfr"]
    assert isinstance(scaler, StandardScaler)
    np.testing.assert_allclose(df_out[cols].mean().to_numpy(), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        df_out[cols].std(ddof=0).to_numpy(),
        [1.0, 1.0],
        atol=1e-12,
    )
    assert df_out["sex"].tolist() == ["F", "M", "F", "M"]


def test_standardize_numeric_excludes_specified_columns():
    """exclude_cols should leave selected numeric columns unchanged."""
    df = pd.DataFrame(
        {
            "age": [40, 50, 60, 70],
            "target": [0, 1, 0, 1],
        }
    )

    df_out, _, cols = standardize_numeric(df, exclude_cols=["target"])

    assert cols == ["age"]
    assert df_out["target"].tolist() == [0, 1, 0, 1]
    np.testing.assert_allclose(df_out["age"].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(df_out["age"].std(ddof=0), 1.0, atol=1e-12)


def test_standardize_numeric_uses_explicit_numeric_cols():
    """numeric_cols should restrict which numeric columns are standardized."""
    df = pd.DataFrame(
        {
            "age": [40, 50, 60, 70],
            "gfr": [90, 80, 70, 60],
            "target": [0, 1, 0, 1],
        }
    )

    df_out, _, cols = standardize_numeric(df, numeric_cols=["age"])

    assert cols == ["age"]
    np.testing.assert_allclose(df_out["age"].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(df_out["age"].std(ddof=0), 1.0, atol=1e-12)
    assert df_out["gfr"].tolist() == [90, 80, 70, 60]
    assert df_out["target"].tolist() == [0, 1, 0, 1]


def test_standardize_numeric_raises_for_missing_numeric_cols():
    """Missing explicit numeric columns should raise KeyError."""
    df = pd.DataFrame({"age": [40, 50, 60]})

    with pytest.raises(KeyError, match="numeric_cols contains missing columns"):
        standardize_numeric(df, numeric_cols=["age", "missing_col"])


def test_standardize_numeric_raises_for_non_numeric_explicit_cols():
    """Explicit numeric_cols must contain numeric columns only."""
    df = pd.DataFrame(
        {
            "age": [40, 50, 60],
            "sex": ["F", "M", "F"],
        }
    )

    with pytest.raises(TypeError, match="numeric_cols contains non-numeric columns"):
        standardize_numeric(df, numeric_cols=["age", "sex"])


def test_standardize_numeric_fit_false_uses_existing_scaler():
    """fit=False should transform with an already-fitted scaler."""
    train = pd.DataFrame({"age": [40, 50, 60, 70]})
    test = pd.DataFrame({"age": [50, 60]})

    train_out, scaler, cols = standardize_numeric(train, fit=True)
    test_out, returned_scaler, returned_cols = standardize_numeric(
        test,
        numeric_cols=cols,
        scaler=scaler,
        fit=False,
    )

    expected = scaler.transform(test[cols])

    np.testing.assert_allclose(test_out[cols].to_numpy(), expected)
    assert returned_scaler is scaler
    assert returned_cols == cols

    # The training output is checked to avoid an unused variable and to confirm fitting.
    np.testing.assert_allclose(train_out[cols].mean().to_numpy(), [0.0], atol=1e-12)


def test_standardize_numeric_fit_false_with_unfitted_scaler_raises():
    """fit=False with an unfitted scaler should raise sklearn's NotFittedError."""
    df = pd.DataFrame({"age": [40, 50, 60]})
    scaler = StandardScaler()

    with pytest.raises(NotFittedError):
        standardize_numeric(df, scaler=scaler, fit=False)


def test_standardize_numeric_all_excluded_returns_unchanged():
    """If all numeric columns are excluded, no standardization should be applied.
    The original scaler and an empty column list should be returned."""
    df = pd.DataFrame({"target": [0, 1, 0, 1]})
    scaler = StandardScaler()

    df_out, returned_scaler, cols = standardize_numeric(
        df,
        exclude_cols=["target"],
        scaler=scaler,
    )

    assert cols == []
    assert returned_scaler is scaler
    pd.testing.assert_frame_equal(df_out, df)


def test_standardize_numeric_copy_true_does_not_modify_input():
    """copy=True should leave the original DataFrame unchanged."""
    df = pd.DataFrame({"age": [40, 50, 60, 70]})
    df_original = df.copy(deep=True)

    df_out, _, _ = standardize_numeric(df, copy=True)

    pd.testing.assert_frame_equal(df, df_original)
    assert not df_out.equals(df_original)


def test_standardize_numeric_copy_false_modifies_input_in_place():
    """copy=False should modify and return the same DataFrame object."""
    df = pd.DataFrame({"age": [40, 50, 60, 70]})

    df_out, _, cols = standardize_numeric(df, copy=False)

    assert df_out is df
    assert cols == ["age"]
    np.testing.assert_allclose(df["age"].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(df["age"].std(ddof=0), 1.0, atol=1e-12)


def test_standardize_numeric_promotes_integer_columns_to_float():
    """Standardized integer columns should be converted to floating dtype."""
    df = pd.DataFrame({"age": [40, 50, 60, 70]})

    df_out, _, cols = standardize_numeric(df)

    assert cols == ["age"]
    assert pd.api.types.is_float_dtype(df_out["age"])
