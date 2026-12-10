"""
Generic preprocessing utilities for tabular medical analytics.

The functions in this module are intentionally lightweight and suitable for
reuse in case studies or a future medical-analytics-toolkit package.
"""

from __future__ import annotations

from dataclasses import dataclass

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class PreprocessResult:
    df_standardized: pd.DataFrame
    X: np.ndarray
    y: np.ndarray
    feature_names: List[str]
    scaler: StandardScaler
    numeric_cols: List[str]


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset."""
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {file_path}. "
            "Download the dataset and place it under data/raw/."
        )

    return pd.read_csv(file_path)


def validate_columns(
    df: pd.DataFrame,
    required_columns: Sequence[str],
) -> None:
    """Validate that required columns exist in the DataFrame."""
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(
            f"The following required columns are missing: {missing_columns}"
        )


def summarize_binary_columns(
    df: pd.DataFrame,
    binary_cols: Sequence[str],
) -> dict[str, pd.Series]:
    """Return count tables for configured binary columns."""
    validate_columns(df, binary_cols)

    count_tables = {}
    for col in binary_cols:
        count_tables[col] = df[col].value_counts(dropna=False).sort_index()

    return count_tables


def validate_target_column(
    df: pd.DataFrame,
    config: Mapping[str, Any],
) -> None:
    """Check that the configured target column exists."""
    target = config["columns"]["target"]

    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' was not found. "
            f"Available columns: {list(df.columns)}"
        )


def prepare_features_and_target(
    df: pd.DataFrame,
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into feature matrix X and target vector y."""
    validate_target_column(df, config)

    target = config["columns"]["target"]
    drop_features = config["columns"]["drop_features"]

    missing_drop_features = [col for col in drop_features if col not in df.columns]
    if missing_drop_features:
        raise ValueError(
            f"drop_features contains missing columns: {missing_drop_features}"
        )

    feature_df = df.drop(columns=[target, *drop_features])
    target_series = df[target]

    return feature_df, target_series


def infer_feature_columns(
    X: pd.DataFrame,
    config: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    """Infer or validate numeric and categorical feature columns."""
    numeric_features = config["columns"]["numeric_features"]
    categorical_features = config["columns"]["categorical_features"]

    if numeric_features is None:
        numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    else:
        missing = [col for col in numeric_features if col not in X.columns]
        if missing:
            raise ValueError(f"numeric_features contains missing columns: {missing}")
        numeric_features = list(numeric_features)

    if categorical_features is None:
        categorical_features = [col for col in X.columns if col not in numeric_features]
    else:
        missing = [col for col in categorical_features if col not in X.columns]
        if missing:
            raise ValueError(
                f"categorical_features contains missing columns: {missing}"
            )
        categorical_features = list(categorical_features)

    overlap = sorted(set(numeric_features) & set(categorical_features))
    if overlap:
        raise ValueError(f"Features cannot be both numeric and categorical: {overlap}")

    return numeric_features, categorical_features


def make_one_hot_encoder(
    config: Mapping[str, Any],
) -> OneHotEncoder:
    """Create a OneHotEncoder that works across common scikit-learn versions."""
    kwargs = {
        "drop": config["preprocessing"]["one_hot_drop"],
        "handle_unknown": config["preprocessing"]["handle_unknown"],
    }

    try:
        return OneHotEncoder(sparse_output=False, **kwargs)
    except TypeError:
        return OneHotEncoder(sparse=False, **kwargs)


def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    config: Mapping[str, Any],
) -> ColumnTransformer:
    """Build the ColumnTransformer used before logistic regression."""
    transformers = []

    if numeric_features:
        numeric_transformer = (
            StandardScaler()
            if config["preprocessing"]["standardize_numeric"]
            else "passthrough"
        )
        transformers.append(("num", numeric_transformer, numeric_features))

    if categorical_features:
        categorical_transformer = make_one_hot_encoder(config)
        transformers.append(("cat", categorical_transformer, categorical_features))

    if not transformers:
        raise ValueError("No features were provided for modeling.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def detect_categorical_candidates(
    df: pd.DataFrame,
    *,
    unique_threshold: int = 10,
    include_object: bool = True,
    include_bool: bool = True,
    exclude_cols: Optional[Sequence[str]] = None,
    preview_limit: int = 20,
) -> pd.DataFrame:
    """Identify columns that are plausible categorical variables.

    A column is flagged when it has a small number of distinct non-missing values,
    or when its dtype is object/category/string. Boolean columns can also be
    included because they are often binary indicators.

    Parameters
    ----------
    df:
        Input DataFrame.
    unique_threshold:
        Columns with ``n_unique <= unique_threshold`` are flagged.
    include_object:
        Whether to flag object/category/string columns.
    include_bool:
        Whether to flag boolean columns.
    exclude_cols:
        Columns to skip.
    preview_limit:
        Number of unique values to show in the preview column.

    Returns
    -------
    pandas.DataFrame
        One row per candidate column.
    """
    if unique_threshold < 1:
        raise ValueError("unique_threshold must be at least 1.")
    if preview_limit < 1:
        raise ValueError("preview_limit must be at least 1.")

    exclude = set(exclude_cols or [])
    rows = []

    for col in df.columns:
        if col in exclude:
            continue

        series = df[col]
        n_unique = int(series.nunique(dropna=True))
        dtype_name = str(series.dtype)

        is_object_like = (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_categorical_dtype(series)
            or pd.api.types.is_string_dtype(series)
        )
        is_bool_like = pd.api.types.is_bool_dtype(series)

        reason = []
        if n_unique <= unique_threshold:
            reason.append(f"n_unique <= {unique_threshold}")
        if include_object and is_object_like:
            reason.append("object/category/string dtype")
        if include_bool and is_bool_like:
            reason.append("boolean dtype")

        if reason:
            preview = series.dropna().unique()[:preview_limit].tolist()
            rows.append(
                {
                    "column": col,
                    "dtype": dtype_name,
                    "n_unique": n_unique,
                    "missing": int(series.isna().sum()),
                    "reason": "; ".join(reason),
                    "unique_values_preview": preview,
                }
            )

    return pd.DataFrame(rows)


def standardize_numeric(
    df: pd.DataFrame,
    *,
    exclude_cols: Optional[Sequence[str]] = None,
    numeric_cols: Optional[Sequence[str]] = None,
    scaler: Optional[StandardScaler] = None,
    fit: bool = True,
    copy: bool = True,
) -> Tuple[pd.DataFrame, StandardScaler, List[str]]:
    """Z-standardize numeric columns while leaving excluded columns unchanged.

    Parameters
    ----------
    df:
        Input DataFrame.
    exclude_cols:
        Columns that must not be standardized, such as target and binary indicators.
    numeric_cols:
        Optional explicit list of numeric columns to standardize. When omitted,
        numeric columns are inferred from the DataFrame.
    scaler:
        Optional fitted or unfitted sklearn scaler. ``StandardScaler`` is used
        by default.
    fit:
        If True, call ``fit_transform``. If False, call ``transform`` using an
        already-fitted scaler.
    copy:
        Whether to copy ``df`` before modifying.

    Returns
    -------
    tuple
        ``(df_out, scaler, standardized_columns)``.
    """
    df_out = df.copy() if copy else df
    exclude = set(exclude_cols or [])

    if numeric_cols is None:
        selected_cols = df_out.select_dtypes(include=[np.number]).columns.tolist()
    else:
        missing = [col for col in numeric_cols if col not in df_out.columns]
        if missing:
            raise KeyError(f"numeric_cols contains missing columns: {missing}")
        non_numeric = [
            col
            for col in numeric_cols
            if not pd.api.types.is_numeric_dtype(df_out[col])
        ]
        if non_numeric:
            raise TypeError(f"numeric_cols contains non-numeric columns: {non_numeric}")
        selected_cols = list(numeric_cols)

    standardized_cols = [col for col in selected_cols if col not in exclude]

    if scaler is None:
        scaler = StandardScaler()

    if not standardized_cols:
        return df_out, scaler, standardized_cols

    # StandardScaler outputs floats. In pandas 2.x, you cannot assign floats
    # into int columns.
    # Bulk assignment ``df.loc[:, cols] = subset.astype(float)`` can still fail
    # to promote dtype
    # per column (path that writes into the original int block), so promote
    # column-by-column.
    for col in standardized_cols:
        df_out[col] = df_out[col].astype(np.float64)

    values = df_out[standardized_cols]
    if fit:
        df_out.loc[:, standardized_cols] = scaler.fit_transform(values)
    else:
        df_out.loc[:, standardized_cols] = scaler.transform(values)

    return df_out, scaler, standardized_cols


def standardize_train_test(
    X_train: np.ndarray,
    X_test: np.ndarray,
    *,
    standardize_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Scale selected columns using only training-fold statistics.

    Return float copies; unselected columns (e.g. binary features) are unchanged.
    An empty index sequence skips scaling.
    """
    train = np.array(X_train, dtype=float, copy=True)
    test = np.array(X_test, dtype=float, copy=True)
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]:
        raise ValueError("Train and test must be 2D with the same column count.")
    indices = list(standardize_indices)
    if any(
        not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
        for i in indices
    ):
        raise ValueError("Standardization indices must be integers.")
    if len(set(indices)) != len(indices) or any(
        i < 0 or i >= train.shape[1] for i in indices
    ):
        raise ValueError("Standardization indices must be unique and in range.")
    if not indices:
        return train, test
    scaler = StandardScaler()
    train[:, indices] = scaler.fit_transform(train[:, indices])
    test[:, indices] = scaler.transform(test[:, indices])
    return train, test


def get_target_group(
    df: pd.DataFrame,
    target_col: str,
    target_value: object,
) -> pd.DataFrame:
    """Extract rows for a specific target value."""
    validate_columns(df, [target_col])
    return df.loc[df[target_col] == target_value].copy()


def make_design_matrix(
    df: pd.DataFrame,
    *,
    target_col: str = "Dialysis_Needed",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Create ``X``, ``y`` and feature names from a tabular binary-outcome dataset."""
    if target_col not in df.columns:
        raise KeyError(f"target_col is not present in df.columns: {target_col}")

    feature_names = [col for col in df.columns if col != target_col]
    X = df[feature_names].to_numpy(dtype=float)
    y = df[target_col].to_numpy(dtype=int)
    return X, y, feature_names


def preprocess_pipeline(
    file_path: str,
    *,
    exclude_cols: Sequence[str] = (
        "Diabetes",
        "Hypertension",
        "CKD_Status",
        "Dialysis_Needed",
    ),
    target_col: str = "Dialysis_Needed",
) -> PreprocessResult:
    """Run the case-study preprocessing flow: load, standardize, and build arrays."""
    df = pd.read_csv(file_path)
    df_std, scaler, numeric_cols = standardize_numeric(df, exclude_cols=exclude_cols)
    X, y, feature_names = make_design_matrix(df_std, target_col=target_col)
    return PreprocessResult(
        df_standardized=df_std,
        X=X,
        y=y,
        feature_names=feature_names,
        scaler=scaler,
        numeric_cols=numeric_cols,
    )
