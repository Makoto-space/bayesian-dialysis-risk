# tests/test_detect_categorical_candidates.py

import pandas as pd
import pytest

from bayesian_dialysis_risk.preprocess import detect_categorical_candidates


def test_detects_low_unique_numeric_column():
    """Numeric columns with low cardinality should be flagged."""
    df = pd.DataFrame(
        {
            "binary_numeric": [0, 1, 0, 1, 1],
            "continuous": [1.1, 2.2, 3.3, 4.4, 5.5],
        }
    )

    result = detect_categorical_candidates(df, unique_threshold=2)

    assert "binary_numeric" in result["column"].tolist()
    assert "continuous" not in result["column"].tolist()


def test_detects_object_category_string_and_bool_columns():
    """Object, category, string, and bool columns should be flagged."""
    df = pd.DataFrame(
        {
            "object_col": ["A", "B", "A"],
            "category_col": pd.Series(["low", "high", "low"], dtype="category"),
            "string_col": pd.Series(["x", "y", "x"], dtype="string"),
            "bool_col": [True, False, True],
            "continuous": [1.1, 2.2, 3.3],
        }
    )

    result = detect_categorical_candidates(df, unique_threshold=1)
    detected = set(result["column"])

    assert "object_col" in detected
    assert "category_col" in detected
    assert "string_col" in detected
    assert "bool_col" in detected
    assert "continuous" not in detected


def test_include_object_false_does_not_flag_high_cardinality_object():
    """High-cardinality object columns should not be flagged.
    This holds when include_object=False."""
    df = pd.DataFrame(
        {
            "id_text": ["id1", "id2", "id3", "id4", "id5"],
            "numeric_binary": [0, 1, 0, 1, 0],
        }
    )

    result = detect_categorical_candidates(
        df,
        unique_threshold=2,
        include_object=False,
    )

    detected = set(result["column"])
    assert "id_text" not in detected
    assert "numeric_binary" in detected


def test_include_bool_false_still_flags_bool_if_low_unique():
    """Bool columns can still be flagged by low cardinality.
    This can happen even when include_bool=False."""
    df = pd.DataFrame({"bool_col": [True, False, True]})

    result = detect_categorical_candidates(
        df,
        unique_threshold=2,
        include_bool=False,
    )

    assert "bool_col" in result["column"].tolist()
    assert "n_unique <= 2" in result.loc[0, "reason"]


def test_exclude_cols_skips_specified_columns():
    """exclude_cols should remove specified columns from detection."""
    df = pd.DataFrame(
        {
            "gender": ["Male", "Female", "Female"],
            "disease": [0, 1, 0],
        }
    )

    result = detect_categorical_candidates(df, exclude_cols=["gender"])

    detected = set(result["column"])
    assert "gender" not in detected
    assert "disease" in detected


def test_preview_limit_controls_unique_values_preview_length():
    """unique_values_preview should be truncated to preview_limit."""
    df = pd.DataFrame({"category": ["A", "B", "C", "D", "E"]})

    result = detect_categorical_candidates(
        df,
        unique_threshold=10,
        preview_limit=3,
    )

    preview = result.loc[result["column"] == "category", "unique_values_preview"].iloc[
        0
    ]
    assert preview == ["A", "B", "C"]


def test_missing_count_is_reported():
    """Missing values should be counted in the missing column."""
    df = pd.DataFrame({"category": ["A", None, "B", None]})

    result = detect_categorical_candidates(df)

    missing = result.loc[result["column"] == "category", "missing"].iloc[0]
    assert missing == 2


def test_raises_for_invalid_unique_threshold():
    """unique_threshold must be at least 1."""
    df = pd.DataFrame({"x": [1, 2, 3]})

    with pytest.raises(ValueError, match="unique_threshold must be at least 1"):
        detect_categorical_candidates(df, unique_threshold=0)


def test_raises_for_invalid_preview_limit():
    """preview_limit must be at least 1."""
    df = pd.DataFrame({"x": [1, 2, 3]})

    with pytest.raises(ValueError, match="preview_limit must be at least 1"):
        detect_categorical_candidates(df, preview_limit=0)


def test_returns_empty_dataframe_when_no_candidates():
    """Return an empty DataFrame when no columns satisfy candidate rules."""
    df = pd.DataFrame(
        {
            "continuous_1": [1.1, 2.2, 3.3, 4.4],
            "continuous_2": [10.1, 20.2, 30.3, 40.4],
        }
    )

    result = detect_categorical_candidates(
        df,
        unique_threshold=1,
        include_object=False,
        include_bool=False,
    )

    assert result.empty
