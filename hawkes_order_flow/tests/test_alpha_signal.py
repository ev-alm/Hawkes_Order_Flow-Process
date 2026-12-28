"""
tests/test_alpha_signal.py
--------------------------
Unit tests for alpha signal generation, trading signals, and goodness-of-fit.
Run with: pytest tests/test_alpha_signal.py -v
"""

import numpy as np
import pytest

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from src.bivariate_hawkes  import HawkesParams
from src.simulate_hawkes   import simulate_bivariate_hawkes
from src.alpha_signal      import (
    compute_alpha_signals,
    generate_trading_signals,
    compute_goodness_of_fit,
)

P = HawkesParams(
    mu_b=0.5,  mu_s=0.5,
    alpha_bb=0.30, alpha_bs=0.10,
    alpha_sb=0.10, alpha_ss=0.30,
    beta_bb=2.0,   beta_bs=2.0,
    beta_sb=2.0,   beta_ss=2.0,
)


@pytest.fixture(scope="module")
def events():
    _, _, at, tp = simulate_bivariate_hawkes(P, T=2000.0, seed=42)
    return at, tp


# ── compute_alpha_signals ─────────────────────────────────────────────

def test_output_has_correct_columns(events):
    at, tp = events
    df = compute_alpha_signals(at, tp, P)
    required = {"time", "type", "lambda_b", "lambda_s",
                "alpha_raw", "alpha_smooth", "z_score"}
    assert required.issubset(set(df.columns))

def test_output_length_matches_events(events):
    at, tp = events
    df = compute_alpha_signals(at, tp, P)
    assert len(df) == len(at)

def test_intensities_strictly_positive(events):
    at, tp = events
    df = compute_alpha_signals(at, tp, P)
    assert np.all(df["lambda_b"].values > 0), "lambda_b must be > 0"
    assert np.all(df["lambda_s"].values > 0), "lambda_s must be > 0"

def test_alpha_raw_equals_lambda_diff(events):
    at, tp = events
    df = compute_alpha_signals(at, tp, P)
    expected = df["lambda_b"].values - df["lambda_s"].values
    np.testing.assert_allclose(df["alpha_raw"].values, expected, rtol=1e-9)

def test_ema_smooth_bounded_by_raw_range(events):
    at, tp = events
    df = compute_alpha_signals(at, tp, P, ema_alpha=0.1)
    raw_min = df["alpha_raw"].min()
    raw_max = df["alpha_raw"].max()
    assert df["alpha_smooth"].min() >= raw_min - 1e-9
    assert df["alpha_smooth"].max() <= raw_max + 1e-9

def test_time_column_matches_input(events):
    at, tp = events
    df = compute_alpha_signals(at, tp, P)
    np.testing.assert_array_equal(df["time"].values, at)


# ── generate_trading_signals ──────────────────────────────────────────

def test_signals_only_minus1_0_plus1(events):
    at, tp = events
    sdf = compute_alpha_signals(at, tp, P)
    tdf = generate_trading_signals(sdf)
    assert set(tdf["signal"].unique()).issubset({-1, 0, 1})

def test_signal_change_computed(events):
    at, tp = events
    sdf = compute_alpha_signals(at, tp, P)
    tdf = generate_trading_signals(sdf)
    assert "signal_change" in tdf.columns

def test_no_instant_reversal(events):
    """Should not flip from +1 directly to -1 in a single step."""
    at, tp = events
    sdf = compute_alpha_signals(at, tp, P)
    tdf = generate_trading_signals(sdf, entry_threshold=1.0, exit_threshold=0.3)
    sig = tdf["signal"].values
    # Consecutive difference should not be +/-2 (that would be +1->-1 or vice versa)
    diffs = np.abs(np.diff(sig))
    assert np.all(diffs <= 1), "Signal must not jump +1 -> -1 directly"

def test_symmetric_params_balanced_signals(events):
    """Symmetric parameters -> roughly equal long and short events."""
    at, tp = events
    sdf = compute_alpha_signals(at, tp, P)
    tdf = generate_trading_signals(sdf)
    n_long  = (tdf["signal"] ==  1).sum()
    n_short = (tdf["signal"] == -1).sum()
    if n_long + n_short > 20:
        ratio = n_long / (n_short + 1)
        assert 0.25 < ratio < 4.0, (
            f"Severely imbalanced: {n_long} long vs {n_short} short")


# ── compute_goodness_of_fit ───────────────────────────────────────────

def test_gof_returns_required_keys(events):
    at, tp = events
    gof = compute_goodness_of_fit(at, tp, P)
    for key in ("buy_ks_stat", "buy_ks_pval", "sell_ks_stat", "sell_ks_pval",
                "buy_passes", "sell_passes", "overall_pass"):
        assert key in gof, f"Missing key: {key}"

def test_gof_pval_in_0_1(events):
    at, tp = events
    gof = compute_goodness_of_fit(at, tp, P)
    for key in ("buy_ks_pval", "sell_ks_pval"):
        val = gof[key]
        if not np.isnan(val):
            assert 0.0 <= val <= 1.0, f"{key} = {val} outside [0,1]"

def test_gof_ks_stat_non_negative(events):
    at, tp = events
    gof = compute_goodness_of_fit(at, tp, P)
    for key in ("buy_ks_stat", "sell_ks_stat"):
        val = gof[key]
        if not np.isnan(val):
            assert val >= 0.0
