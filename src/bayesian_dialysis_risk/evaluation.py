from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline


def get_positive_class_probability(
    model: Pipeline,
    X: pd.DataFrame,
    config: Mapping[str, Any],
) -> np.ndarray:
    """Return predicted probabilities for the configured positive class."""
    positive_label = config["columns"]["positive_label"]
    classes = model.named_steps["classifier"].classes_

    if positive_label not in classes:
        raise ValueError(
            f"positive_label={positive_label} was not found in fitted model "
            f"classes: {classes}"
        )

    positive_index = list(classes).index(positive_label)
    return model.predict_proba(X)[:, positive_index]


def predict_with_threshold(
    model: Pipeline,
    X: pd.DataFrame,
    config: Mapping[str, Any],
) -> np.ndarray:
    """Convert predicted probabilities to class labels using CONFIG threshold."""
    threshold = config["evaluation"]["classification_threshold"]
    positive_label = config["columns"]["positive_label"]
    negative_label = config["columns"]["negative_label"]

    y_proba = get_positive_class_probability(model, X, config)
    return np.where(y_proba >= threshold, positive_label, negative_label)


def evaluate_classifier(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: ArrayLike,
    config: Mapping[str, Any],
) -> dict[str, object]:
    """Compute common classification outputs."""
    y_pred = predict_with_threshold(model, X_test, config)
    y_proba = get_positive_class_probability(model, X_test, config)

    classification_report_df = pd.DataFrame(
        classification_report(
            y_test,
            y_pred,
            output_dict=True,
            zero_division=0,
        )
    ).T.round(config["evaluation"]["report_digits"])

    return {
        "y_pred": y_pred,
        "y_proba": y_proba,
        "classification_report": classification_report_df,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
