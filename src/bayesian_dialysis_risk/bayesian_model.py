"""
model.py
- Build and fit a Bayesian logistic regression in PyMC
(prefer NumPyro backend when available).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pymc as pm


def maybe_import_sample_numpyro_nuts():
    """
    Return ``sample_numpyro_nuts`` when PyMC's NumPyro backend is available;
    otherwise ``None``.
    """
    try:
        from pymc.sampling.jax import sample_numpyro_nuts  # type: ignore

        return sample_numpyro_nuts
    except Exception:
        return None


def build_logit_model(
    X: np.ndarray,
    y: np.ndarray,
    cfg: Dict[str, Any],
) -> pm.Model:
    """
    Build a logistic regression PyMC model from ``cfg``.

    Example ``cfg``:
      {"alpha_mu": -4.3, "alpha_sigma": 1.0,
       "prior_family": "normal"|"studentt",
       "sigma_beta": 1.0,
       "shrinkage": True/False,
       "df_t": 3,
       "tau_sigma": 1.0}
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    n_features = X.shape[1]

    with pm.Model() as model:
        alpha = pm.Normal(
            "alpha", mu=float(cfg["alpha_mu"]), sigma=float(cfg["alpha_sigma"])
        )

        if bool(cfg.get("shrinkage", False)):
            tau_sigma = float(cfg.get("tau_sigma", 1.0))
            tau = pm.HalfNormal("tau", sigma=tau_sigma)
            beta = pm.Normal("beta", mu=0.0, sigma=tau, shape=n_features)
        else:
            prior_family = str(cfg.get("prior_family", "normal")).lower()
            sigma_beta = float(cfg.get("sigma_beta", 1.0))
            if prior_family == "studentt":
                df_t = int(cfg.get("df_t", 3))
                beta = pm.StudentT(
                    "beta", nu=df_t, mu=0.0, sigma=sigma_beta, shape=n_features
                )
            else:
                beta = pm.Normal("beta", mu=0.0, sigma=sigma_beta, shape=n_features)

        logit_p = alpha + pm.math.dot(X, beta)
        pm.Bernoulli("y_obs", logit_p=logit_p, observed=y)

    return model


def fit_logit_model(
    X: np.ndarray,
    y: np.ndarray,
    cfg: Dict[str, Any],
    *,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.9,
    random_seed: int = 42,
    cores: int = 1,
) -> Tuple[pm.Model, Any]:
    """
    Run MCMC for a single configuration and return ``(model, idata)``.

    Prefer ``sample_numpyro_nuts`` when the NumPyro backend is available;
    otherwise fall back to ``pm.sample``.
    """
    model = build_logit_model(X, y, cfg)
    sample_numpyro_nuts = maybe_import_sample_numpyro_nuts()

    with model:
        if sample_numpyro_nuts is not None:
            idata = sample_numpyro_nuts(
                model=model,
                draws=draws,
                tune=tune,
                chains=chains,
                target_accept=target_accept,
                random_seed=random_seed,
            )
        else:
            idata = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                target_accept=target_accept,
                random_seed=random_seed,
                return_inferencedata=True,
                cores=cores,
            )

    return model, idata
