"""
simulate_hawkes.py
------------------
Ogata's thinning algorithm for bivariate Hawkes process simulation.

Reference:
    Ogata, Y. (1981). On Lewis' simulation method for point processes.
    IEEE Transactions on Information Theory, 27(1), 23-31.

Algorithm (for the bivariate case)
------------------------------------
At current time t, with running A-terms tracking past influence:
  1. Compute M = lambda_b(t) + lambda_s(t)          [upper bound on intensity]
  2. Draw dt ~ Exp(M), advance candidate t' = t + dt
  3. If t' > T: stop
  4. Decay A-terms to t', recompute actual intensities lambda_b(t'), lambda_s(t')
  5. Draw U ~ Uniform(0, M)
     - If U <= lambda_b(t'):           accept as BUY  event, update A_bb, A_sb
     - elif U <= lambda_b + lambda_s:  accept as SELL event, update A_bs, A_ss
     - else:                           reject (thinning step)
  6. Set t = t', repeat

This runs in O(n) time because A-terms are maintained recursively.
"""

import numpy as np
from typing import Tuple
from .bivariate_hawkes import HawkesParams


# ----------------------------------------------------------------------
# Main simulator
# ----------------------------------------------------------------------

def simulate_bivariate_hawkes(
    params: HawkesParams,
    T: float,
    seed: int = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate a bivariate Hawkes process via Ogata's thinning algorithm.

    Parameters
    ----------
    params : HawkesParams
    T      : float  – total simulation window (seconds)
    seed   : int    – random seed for reproducibility

    Returns
    -------
    buy_times  : np.ndarray  – times of buy events
    sell_times : np.ndarray  – times of sell events
    all_times  : np.ndarray  – all events sorted chronologically
    all_types  : np.ndarray  – 0=buy, 1=sell, aligned with all_times
    """
    if not params.is_stationary():
        raise ValueError(
            f"Process not stationary – spectral radius = "
            f"{params.spectral_radius():.4f} >= 1.0. "
            f"Reduce alpha/beta ratios."
        )

    rng = np.random.default_rng(seed)

    buy_times  = []
    sell_times = []

    # Running A-terms (decayed cumulative past influence)
    # A_bb: contribution of past buys  to buy  intensity
    # A_bs: contribution of past sells to buy  intensity
    # A_sb: contribution of past buys  to sell intensity
    # A_ss: contribution of past sells to sell intensity
    A_bb = A_bs = A_sb = A_ss = 0.0
    t = 0.0

    while t < T:
        # --- current intensities ---
        lb = params.mu_b + params.alpha_bb * A_bb + params.alpha_bs * A_bs
        ls = params.mu_s + params.alpha_sb * A_sb + params.alpha_ss * A_ss
        M  = lb + ls

        # floor at baseline to avoid M=0
        M = max(M, params.mu_b + params.mu_s)

        # --- candidate next event time ---
        dt        = rng.exponential(1.0 / M)
        t_cand    = t + dt
        if t_cand > T:
            break

        # --- decay A-terms to candidate time ---
        A_bb_c = A_bb * np.exp(-params.beta_bb * dt)
        A_bs_c = A_bs * np.exp(-params.beta_bs * dt)
        A_sb_c = A_sb * np.exp(-params.beta_sb * dt)
        A_ss_c = A_ss * np.exp(-params.beta_ss * dt)

        # --- actual intensities at candidate ---
        lb_c = params.mu_b + params.alpha_bb * A_bb_c + params.alpha_bs * A_bs_c
        ls_c = params.mu_s + params.alpha_sb * A_sb_c + params.alpha_ss * A_ss_c

        # --- thinning step ---
        U = rng.uniform(0.0, M)

        # Update A-terms regardless (time has advanced)
        A_bb, A_bs, A_sb, A_ss = A_bb_c, A_bs_c, A_sb_c, A_ss_c
        t = t_cand

        if U <= lb_c:
            # Accept as BUY event
            buy_times.append(t_cand)
            A_bb += 1.0   # new buy excites future buys
            A_sb += 1.0   # new buy excites future sells
        elif U <= lb_c + ls_c:
            # Accept as SELL event
            sell_times.append(t_cand)
            A_bs += 1.0   # new sell excites future buys
            A_ss += 1.0   # new sell excites future sells
        # else: rejected — no event recorded

    buy_times  = np.array(buy_times,  dtype=float)
    sell_times = np.array(sell_times, dtype=float)

    # Merge and sort chronologically
    all_times = np.concatenate([buy_times, sell_times])
    all_types = np.concatenate([
        np.zeros(len(buy_times),  dtype=int),
        np.ones(len(sell_times),  dtype=int),
    ])
    idx       = np.argsort(all_times)
    all_times = all_times[idx]
    all_types = all_types[idx]

    return buy_times, sell_times, all_times, all_types


# ----------------------------------------------------------------------
# Simulation diagnostics
# ----------------------------------------------------------------------

def verify_simulation(
    buy_times:  np.ndarray,
    sell_times: np.ndarray,
    params:     HawkesParams,
    T:          float,
) -> dict:
    """
    Compare empirical event rates against theoretical unconditional rates.

    Theoretical unconditional rate vector Lambda satisfies:
        Lambda = (I - G)^{-1} * mu
    where G is the branching matrix and mu = [mu_b, mu_s].

    Returns
    -------
    dict with empirical rates, theoretical rates, % errors, stationarity info.
    """
    n_buy  = len(buy_times)
    n_sell = len(sell_times)

    emp_b = n_buy  / T
    emp_s = n_sell / T

    G     = params.branching_matrix()
    mu    = np.array([params.mu_b, params.mu_s])
    try:
        theory = np.linalg.solve(np.eye(2) - G, mu)
        th_b, th_s = theory
    except np.linalg.LinAlgError:
        th_b = th_s = np.nan

    err_b = abs(emp_b - th_b) / (th_b + 1e-12) * 100 if not np.isnan(th_b) else np.nan
    err_s = abs(emp_s - th_s) / (th_s + 1e-12) * 100 if not np.isnan(th_s) else np.nan

    return {
        "n_buy":               n_buy,
        "n_sell":              n_sell,
        "empirical_rate_b":    emp_b,
        "empirical_rate_s":    emp_s,
        "theoretical_rate_b":  th_b,
        "theoretical_rate_s":  th_s,
        "rate_error_b_pct":    err_b,
        "rate_error_s_pct":    err_s,
        "spectral_radius":     params.spectral_radius(),
        "is_stationary":       params.is_stationary(),
    }
