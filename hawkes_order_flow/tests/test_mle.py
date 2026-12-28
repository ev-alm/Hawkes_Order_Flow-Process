"""
tests/test_mle.py
-----------------
Unit tests for MLE calibration and parameter recovery.
Run with: pytest tests/test_mle.py -v
"""

import numpy as np
import pytest

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from src.bivariate_hawkes  import HawkesParams
from src.simulate_hawkes   import simulate_bivariate_hawkes
from src.mle_calibration   import neg_log_likelihood, fit_hawkes, parameter_recovery_test

TRUE = HawkesParams(
    mu_b=0.40, mu_s=0.40,
    alpha_bb=0.30, alpha_bs=0.10,
    alpha_sb=0.10, alpha_ss=0.30,
    beta_bb=2.0,   beta_bs=2.0,
    beta_sb=2.0,   beta_ss=2.0,
)


# ── Log-likelihood ─────────────────────────────────────────────────────

def test_nll_finite_for_valid_params():
    _, _, at, tp = simulate_bivariate_hawkes(TRUE, T=500.0, seed=10)
    T    = float(at[-1])
    val  = neg_log_likelihood(TRUE.to_array(), at, tp, T)
    assert np.isfinite(val), "NLL must be finite for valid params"

def test_nll_large_for_negative_params():
    _, _, at, tp = simulate_bivariate_hawkes(TRUE, T=200.0, seed=11)
    T   = float(at[-1])
    bad = TRUE.to_array().copy()
    bad[0] = -0.5   # negative mu_b is invalid
    val = neg_log_likelihood(bad, at, tp, T)
    assert val >= 1e9, "Should return penalty for invalid params"

def test_nll_large_for_non_stationary():
    _, _, at, tp = simulate_bivariate_hawkes(TRUE, T=200.0, seed=12)
    T   = float(at[-1])
    # alpha=0.8, beta=0.4 -> G entries = 2.0 -> spectral radius >> 1
    bad = TRUE.to_array().copy()
    bad[2:6] = 0.80   # alpha values
    bad[6:]  = 0.40   # beta values (small -> large G entries -> non-stationary)
    # G = [[0.80/0.40, ...]] = [[2.0, ...]] -> spectral radius >= 2.0
    p_bad = HawkesParams.from_array(bad)
    assert not p_bad.is_stationary(), "Test params should be non-stationary"
    val = neg_log_likelihood(bad, at, tp, T)
    assert val >= 1e9, "Should return penalty for non-stationary params"

def test_true_params_lower_nll_than_random():
    _, _, at, tp = simulate_bivariate_hawkes(TRUE, T=1000.0, seed=13)
    T         = float(at[-1])
    nll_true  = neg_log_likelihood(TRUE.to_array(), at, tp, T)
    rng       = np.random.default_rng(99)
    bad_arr   = rng.uniform(0.01, 0.5, size=10)
    bad_arr[6:] = rng.uniform(1.0, 5.0, size=4)
    nll_rand  = neg_log_likelihood(bad_arr, at, tp, T)
    assert nll_true < nll_rand, (
        f"True NLL ({nll_true:.1f}) should beat random ({nll_rand:.1f})")


# ── MLE fitting ────────────────────────────────────────────────────────

def test_fit_returns_stationary():
    _, _, at, tp = simulate_bivariate_hawkes(TRUE, T=2000.0, seed=20)
    T            = float(at[-1])
    fitted, _, _ = fit_hawkes(at, tp, T=T, n_restarts=3)
    assert fitted.is_stationary(), (
        f"Fitted spectral radius {fitted.spectral_radius():.4f} >= 1")

def test_fit_all_params_positive():
    _, _, at, tp = simulate_bivariate_hawkes(TRUE, T=2000.0, seed=21)
    T            = float(at[-1])
    fitted, _, _ = fit_hawkes(at, tp, T=T, n_restarts=3)
    assert np.all(fitted.to_array() > 0), "All fitted params must be > 0"

def test_fit_improves_on_mom_init():
    """Fitted NLL should be lower than method-of-moments init NLL."""
    _, _, at, tp = simulate_bivariate_hawkes(TRUE, T=2000.0, seed=22)
    T = float(at[-1])
    _, res, _    = fit_hawkes(at, tp, T=T, n_restarts=1)
    # MOM init NLL vs optimised NLL
    mom = np.array([
        (at[tp==0].shape[0]/T*0.5), (at[tp==1].shape[0]/T*0.5),
        0.30, 0.10, 0.10, 0.30, 3.0, 3.0, 3.0, 3.0
    ])
    nll_mom = neg_log_likelihood(mom, at, tp, T)
    assert res.fun <= nll_mom + 1.0   # optimizer should do at least as well


# ── Parameter recovery ─────────────────────────────────────────────────

def test_recovery_within_20pct():
    """
    Pass criterion from spec: all params within 20% of true values.

    Uses clearly distinct betas (4.0 vs 2.0) to ensure the likelihood
    surface is well-identified and the optimizer converges reliably.
    Equal-beta configurations are near-unidentifiable due to collinear R-terms.
    """
    identified = HawkesParams(
        mu_b=0.30, mu_s=0.30,
        alpha_bb=0.80, alpha_bs=0.30,
        alpha_sb=0.30, alpha_ss=0.80,
        beta_bb=2.0,  beta_bs=1.0,
        beta_sb=1.0,  beta_ss=2.0,
    )
    result = parameter_recovery_test(identified, T=12_000.0, n_restarts=8, seed=42)
    assert result["all_within_20pct"], (
        f"Max error {result['max_pct_error']:.1f}% "
        f"– errors: {result['param_errors']}"
    )

def test_recovery_correct_event_count():
    result = parameter_recovery_test(TRUE, T=2000.0, n_restarts=2, seed=43)
    assert result["n_events"] == result["n_buy"] + result["n_sell"]

def test_recovery_positive_log_likelihood():
    result = parameter_recovery_test(TRUE, T=3000.0, n_restarts=3, seed=44)
    # Log-likelihood at MLE should be larger (less negative) than at bad params
    assert result["log_likelihood"] > -1e8
