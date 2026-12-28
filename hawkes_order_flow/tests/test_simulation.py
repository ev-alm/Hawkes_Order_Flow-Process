"""
tests/test_simulation.py
------------------------
Unit tests for Ogata thinning simulation and stationarity checks.
Run with: pytest tests/test_simulation.py -v
"""

import numpy as np
import pytest

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from src.bivariate_hawkes import HawkesParams
from src.simulate_hawkes  import simulate_bivariate_hawkes, verify_simulation

# ── Standard stationary test parameters ──────────────────────────────
P = HawkesParams(
    mu_b=0.5,  mu_s=0.5,
    alpha_bb=0.30, alpha_bs=0.10,
    alpha_sb=0.10, alpha_ss=0.30,
    beta_bb=2.0,  beta_bs=2.0,
    beta_sb=2.0,  beta_ss=2.0,
)

# ── Stationarity ──────────────────────────────────────────────────────

def test_spectral_radius_below_one():
    assert P.spectral_radius() < 1.0

def test_is_stationary_flag():
    assert P.is_stationary()

def test_non_stationary_raises():
    bad = HawkesParams(
        mu_b=0.5, mu_s=0.5,
        alpha_bb=0.9, alpha_bs=0.8,
        alpha_sb=0.8, alpha_ss=0.9,
        beta_bb=1.0,  beta_bs=1.0,
        beta_sb=1.0,  beta_ss=1.0,
    )
    assert not bad.is_stationary()
    with pytest.raises(ValueError, match="spectral radius"):
        simulate_bivariate_hawkes(bad, T=100.0)

# ── Output types and shapes ───────────────────────────────────────────

def test_output_types():
    bt, st, at, tp = simulate_bivariate_hawkes(P, T=200.0, seed=0)
    for arr in (bt, st, at, tp):
        assert isinstance(arr, np.ndarray)

def test_all_types_binary():
    _, _, _, tp = simulate_bivariate_hawkes(P, T=500.0, seed=1)
    assert set(np.unique(tp)).issubset({0, 1})

def test_chronological_order():
    _, _, at, _ = simulate_bivariate_hawkes(P, T=500.0, seed=2)
    assert np.all(np.diff(at) > 0), "Events must be strictly ordered"

def test_events_within_horizon():
    T = 300.0
    bt, st, at, _ = simulate_bivariate_hawkes(P, T=T, seed=3)
    assert np.all(bt <= T) and np.all(bt >= 0)
    assert np.all(st <= T) and np.all(st >= 0)

def test_produces_many_events():
    _, _, at, _ = simulate_bivariate_hawkes(P, T=3600.0, seed=4)
    assert len(at) > 200

# ── Reproducibility ───────────────────────────────────────────────────

def test_same_seed_same_output():
    _, _, at1, tp1 = simulate_bivariate_hawkes(P, T=300.0, seed=77)
    _, _, at2, tp2 = simulate_bivariate_hawkes(P, T=300.0, seed=77)
    np.testing.assert_array_equal(at1, at2)
    np.testing.assert_array_equal(tp1, tp2)

def test_different_seeds_differ():
    _, _, at1, _ = simulate_bivariate_hawkes(P, T=300.0, seed=1)
    _, _, at2, _ = simulate_bivariate_hawkes(P, T=300.0, seed=2)
    assert not np.array_equal(at1, at2)

# ── Verify diagnostics ────────────────────────────────────────────────

def test_event_rate_within_30pct_of_theory():
    T          = 10_000.0
    bt, st, _, _ = simulate_bivariate_hawkes(P, T=T, seed=5)
    diag       = verify_simulation(bt, st, P, T)
    assert diag["rate_error_b_pct"] < 30.0, (
        f"Buy rate error {diag['rate_error_b_pct']:.1f}% > 30%")
    assert diag["rate_error_s_pct"] < 30.0, (
        f"Sell rate error {diag['rate_error_s_pct']:.1f}% > 30%")

# ── Serialisation helpers ─────────────────────────────────────────────

def test_params_round_trip():
    arr = P.to_array()
    P2  = HawkesParams.from_array(arr)
    np.testing.assert_allclose(P2.to_array(), arr)
