"""Fast CV regression tests; replace MCMC with known posterior samples."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from bayesian_dialysis_risk import bayesian_model, ppc


@pytest.fixture
def data():
    X = np.column_stack((np.arange(12, dtype=float) ** 2, np.arange(12) % 2))
    y = np.array([0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1])
    return X, y


def fake_idata():
    return SimpleNamespace(
        posterior={
            "alpha": SimpleNamespace(values=np.array([[-1.0, 0.7, 0.1]])),
            "beta": SimpleNamespace(
                values=np.array([[[1.0, -0.3], [-0.7, 0.4], [0.5, 0.2]]])
            ),
        }
    )


def expected_folds(X, y):
    for tr, te in StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(
        X, y
    ):
        scaler = StandardScaler().fit(X[tr, :1])
        xtr, xte = X[tr].copy(), X[te].copy()
        xtr[:, :1] = scaler.transform(xtr[:, :1])
        xte[:, :1] = scaler.transform(xte[:, :1])
        pred = expit(
            np.array([[-1.0], [0.7], [0.1]])
            + np.array([[1.0, -0.3], [-0.7, 0.4], [0.5, 0.2]]) @ xte.T
        ).mean(axis=0)
        yield tr, te, xtr, pred


def test_roc_ap_curves_and_metrics_share_oof_predictions(monkeypatch, data):
    X, y = data
    fits = []

    def fake_fit(xtr, ytr, cfg, **kwargs):
        fits.append((xtr.copy(), ytr.copy()))
        return None, fake_idata()

    monkeypatch.setattr(bayesian_model, "fit_logit_model", fake_fit)
    result = ppc.run_roc_pr_stratified_kfold_cv(
        X,
        y,
        {},
        standardize_indices=[0],
        n_splits=3,
        n_draws_for_auc=1,
        random_seed=42,
        return_oof=True,
    )
    expected = np.full(len(y), np.nan)
    for fold, (tr, te, xtr, pred) in enumerate(expected_folds(X, y)):
        expected[te] = pred
        np.testing.assert_allclose(fits[fold][0], xtr)
        np.testing.assert_array_equal(fits[fold][1], y[tr])
    assert len(fits) == 3
    np.testing.assert_allclose(result[12], expected)
    assert result[6] == pytest.approx(roc_auc_score(y, expected))
    assert result[9] == pytest.approx(average_precision_score(y, expected))
    fpr, tpr, _ = roc_curve(y, expected)
    precision, recall, _ = precision_recall_curve(y, expected)
    for actual, target in zip(result[2:6], (fpr, tpr, precision, recall)):
        np.testing.assert_allclose(actual, target)
    # All posterior draws contribute to point predictions even when only one
    # draw per fold is retained for descriptive metric distributions.
    assert len(result[0]) == len(result[1]) == 3


def test_dca_fold_local_scaling(monkeypatch, data):
    X, y = data
    fits = []

    def fake_fit(xtr, ytr, cfg, **kwargs):
        fits.append((xtr.copy(), ytr.copy()))
        return None, fake_idata()

    monkeypatch.setattr(bayesian_model, "fit_logit_model", fake_fit)
    yc, pc = ppc.run_dca_stratified_kfold_cv(
        X, y, {}, standardize_indices=[0], n_splits=3, random_seed=42
    )
    labels, predictions = [], []
    for fold, (tr, te, xtr, pred) in enumerate(expected_folds(X, y)):
        np.testing.assert_allclose(fits[fold][0], xtr)
        np.testing.assert_array_equal(fits[fold][1], y[tr])
        labels.extend(y[te])
        predictions.extend(pred)
    assert len(fits) == 3
    np.testing.assert_array_equal(yc, labels)
    np.testing.assert_allclose(pc, predictions)


def test_calibration_scales_before_mcmc(monkeypatch, data):
    X, y = data
    tr, _, expected, _ = next(expected_folds(X, y))

    class StopAfterFirstFit(Exception):
        pass

    def check_fit(xtr, ytr, cfg, **kwargs):
        np.testing.assert_allclose(xtr, expected)
        np.testing.assert_array_equal(ytr, y[tr])
        raise StopAfterFirstFit

    monkeypatch.setattr(bayesian_model, "fit_logit_model", check_fit)
    with pytest.raises(StopAfterFirstFit):
        ppc.run_calibration_stratified_kfold_cv(
            X, y, {}, standardize_indices=[0], n_splits=3, random_seed=42
        )
