from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from bayesian_dialysis_risk.preprocess import build_preprocessor


def build_model_pipeline(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    config: Mapping[str, Any],
) -> Pipeline:
    """Build a preprocessing + logistic regression pipeline."""
    preprocessor = build_preprocessor(numeric_features, categorical_features, config)

    classifier = LogisticRegression(
        solver=config["model"]["solver"],
        max_iter=config["model"]["max_iter"],
        class_weight=config["model"]["class_weight"],
        random_state=config["model"]["random_state"],
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("classifier", classifier),
        ]
    )


def get_transformed_feature_names(
    model: Pipeline,
) -> np.ndarray:
    """Get feature names after ColumnTransformer preprocessing."""
    preprocessor = model.named_steps["preprocess"]

    try:
        return preprocessor.get_feature_names_out()
    except (AttributeError, NotFittedError):
        feature_names: list[str] = []

        for name, transformer, columns in preprocessor.transformers_:
            if name == "remainder" and transformer == "drop":
                continue

            if transformer == "passthrough":
                feature_names.extend(columns)
            elif hasattr(transformer, "get_feature_names_out"):
                feature_names.extend(transformer.get_feature_names_out(columns))
            else:
                feature_names.extend(columns)

        return np.array(feature_names)


def extract_logistic_coefficients(
    model: Pipeline,
) -> pd.DataFrame:
    """Extract logistic regression coefficients and odds ratios."""
    feature_names = get_transformed_feature_names(model)
    coefficients = model.named_steps["classifier"].coef_.ravel()

    coef_df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "odds_ratio": np.exp(coefficients),
            "abs_coefficient": np.abs(coefficients),
        }
    )

    return coef_df.sort_values("abs_coefficient", ascending=False).reset_index(
        drop=True
    )
