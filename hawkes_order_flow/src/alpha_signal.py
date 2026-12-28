"""
alpha_signal.py
---------------
Alpha signal generation from calibrated Hawkes intensities.

Signal definition:
    Alpha(t) = lambda_b(t) - lambda_s(t)

    Alpha(t) > 0  ->  buy pressure dominates  ->  LONG signal
    Alpha(t) < 0  ->  sell pressure dominates ->  SHORT signal

The raw alpha is smoothed with an EMA and converted to a rolling z-score
so that entry thresholds are scale-invariant.

Goodness-of-fit via the time-rescaling theorem:
    If lambda(t) is the true intensity, the compensator
        Lambda(t) = INT_0^t lambda(u) du
    rescales the point process to a unit Poisson process.
    The inter-event gaps of the rescaled process should be i.i.d. Exp(1).
    A KS test checks this; p-value > 0.05 means we cannot reject the fit.
"""

import numpy as np
import pandas as pd
from scipy import stats

from .bivariate_hawkes import HawkesParams, compute_recursive_sums


# ----------------------------------------------------------------------
# Alpha signal
# ----------------------------------------------------------------------

def compute_alpha_signals(
    event_times: np.ndarray,
    event_types: np.ndarray,   # 0=buy, 1=sell
    params:      HawkesParams,
    ema_alpha:   float = 0.05,
    z_window:    int   = 500,
) -> pd.DataFrame:
    """
    Compute lambda_b, lambda_s, raw alpha, EMA-smoothed alpha, and
    rolling z-score at every event in the sequence.

    Parameters
    ----------
    event_times : sorted event times (seconds)
    event_types : 0=buy, 1=sell
    params      : fitted HawkesParams
    ema_alpha   : EMA smoothing factor  (lower = smoother, range (0,1])
    z_window    : lookback window (events) for rolling z-score

    Returns
    -------
    pd.DataFrame with columns:
        time, type, lambda_b, lambda_s, alpha_raw, alpha_smooth, z_score
    """
    n = len(event_times)

    _, _, _, _, lambdas_b, lambdas_s = compute_recursive_sums(
        event_times, event_types, params
    )

    alpha_raw = lambdas_b - lambdas_s

    # EMA smoothing
    alpha_smooth    = np.zeros(n)
    alpha_smooth[0] = alpha_raw[0]
    for i in range(1, n):
        alpha_smooth[i] = (
            ema_alpha * alpha_raw[i]
            + (1.0 - ema_alpha) * alpha_smooth[i - 1]
        )

    # Rolling z-score
    z_window  = min(z_window, n // 4)
    z_score   = np.zeros(n)
    for i in range(z_window, n):
        window   = alpha_smooth[i - z_window : i]
        mu_w     = np.mean(window)
        sigma_w  = np.std(window) + 1e-12
        z_score[i] = (alpha_smooth[i] - mu_w) / sigma_w

    return pd.DataFrame({
        "time":         event_times,
        "type":         event_types,
        "lambda_b":     lambdas_b,
        "lambda_s":     lambdas_s,
        "alpha_raw":    alpha_raw,
        "alpha_smooth": alpha_smooth,
        "z_score":      z_score,
    })


# ----------------------------------------------------------------------
# Trading signals
# ----------------------------------------------------------------------

def generate_trading_signals(
    signal_df:       pd.DataFrame,
    entry_threshold: float = 1.0,
    exit_threshold:  float = 0.3,
) -> pd.DataFrame:
    """
    Convert z-score series into +1 / -1 / 0 position signals.

    Rules
    -----
    - Enter LONG  when z_score >  +entry_threshold (and flat)
    - Enter SHORT when z_score <  -entry_threshold (and flat)
    - Flip  directly if z crosses the opposite entry threshold
    - Exit  to FLAT  when |z_score| <  exit_threshold

    Returns
    -------
    Input DataFrame with added columns: signal, signal_change
    """
    df       = signal_df.copy()
    z        = df["z_score"].values
    n        = len(z)
    signals  = np.zeros(n, dtype=int)
    position = 0

    for i in range(1, n):
        zi = z[i]

        if position == 0:
            if zi >  entry_threshold:
                position =  1
            elif zi < -entry_threshold:
                position = -1

        elif position == 1:   # currently long
            if zi < -entry_threshold:
                position = -1   # flip to short
            elif abs(zi) < exit_threshold:
                position =  0   # exit to flat

        else:                  # currently short (-1)
            if zi >  entry_threshold:
                position =  1   # flip to long
            elif abs(zi) < exit_threshold:
                position =  0   # exit to flat

        signals[i] = position

    df["signal"]        = signals
    df["signal_change"] = df["signal"].diff().fillna(0).astype(int)
    return df


# ----------------------------------------------------------------------
# Goodness-of-fit (time-rescaling theorem)
# ----------------------------------------------------------------------

def compute_goodness_of_fit(
    event_times: np.ndarray,
    event_types: np.ndarray,
    params:      HawkesParams,
    T:           float = None,
) -> dict:
    """
    KS test via the time-rescaling theorem.

    Method
    ------
    For each stream (buy, sell), compute an approximation of the
    compensator gaps:
        tau_k = lambda(t_k) * dt_k       [trapezoidal approximation]

    Under the null that lambda(t) is the correct intensity, {tau_k}
    should be i.i.d. Exp(1).

    KS test H0: data ~ Exp(1). Reject if p-value < 0.05.

    Returns
    -------
    dict with KS statistics, p-values, and pass/fail per stream.
    """
    if T is None:
        T = float(event_times[-1])

    R_bb, R_bs, R_sb, R_ss, _, _ = compute_recursive_sums(
        event_times, event_types, params
    )
    nb = np.cumsum(event_types == 0) - (event_types == 0)   # buys strictly before event k
    ns = np.cumsum(event_types == 1) - (event_types == 1)   # sells strictly before event k
    t  = event_times

    # Exact compensators Lambda_i(t_k) for exponential kernels:
    #   Lambda_b(t_k) = mu_b*t_k + (a_bb/b_bb)(N_b - R_bb) + (a_bs/b_bs)(N_s - R_bs)
    Lam_b = (params.mu_b * t
             + params.alpha_bb / params.beta_bb * (nb - R_bb)
             + params.alpha_bs / params.beta_bs * (ns - R_bs))
    Lam_s = (params.mu_s * t
             + params.alpha_sb / params.beta_sb * (nb - R_sb)
             + params.alpha_ss / params.beta_ss * (ns - R_ss))

    buy_mask  = event_types == 0
    sell_mask = event_types == 1

    # Rescaled gaps between consecutive same-stream events ~ iid Exp(1) under the true model
    tau_b = np.diff(Lam_b[buy_mask])
    tau_s = np.diff(Lam_s[sell_mask])

    def _ks(tau):
        if len(tau) < 5:
            return np.nan, np.nan, False
        stat, pval = stats.kstest(tau, "expon")
        return float(stat), float(pval), bool(pval > 0.05)

    ks_b_stat, ks_b_pval, pass_b = _ks(tau_b)
    ks_s_stat, ks_s_pval, pass_s = _ks(tau_s)

    return {
        "buy_ks_stat":       ks_b_stat,
        "buy_ks_pval":       ks_b_pval,
        "buy_passes":        pass_b,
        "sell_ks_stat":      ks_s_stat,
        "sell_ks_pval":      ks_s_pval,
        "sell_passes":       pass_s,
        "n_rescaled_buy":    len(tau_b),
        "n_rescaled_sell":   len(tau_s),
        "overall_pass":      pass_b and pass_s,
    }
