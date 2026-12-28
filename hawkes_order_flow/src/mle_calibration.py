"""
mle_calibration.py
------------------
Maximum Likelihood Estimation for the bivariate exponential-kernel Hawkes process.

Log-likelihood (to MAXIMISE):
-------------------------------
L = SUM_{k: type_k=buy}  log(lambda_b(t_k))
  + SUM_{k: type_k=sell} log(lambda_s(t_k))
  - INT_0^T lambda_b(u) du
  - INT_0^T lambda_s(u) du

Integral terms (analytical for exponential kernels):
-----------------------------------------------------
INT_0^T lambda_b(u) du
  = mu_b * T
  + SUM_{k: buy}  (alpha_bb / beta_bb) * (1 - exp(-beta_bb * (T - t_k)))
  + SUM_{k: sell} (alpha_bs / beta_bs) * (1 - exp(-beta_bs * (T - t_k)))

INT_0^T lambda_s(u) du
  = mu_s * T
  + SUM_{k: buy}  (alpha_sb / beta_sb) * (1 - exp(-beta_sb * (T - t_k)))
  + SUM_{k: sell} (alpha_ss / beta_ss) * (1 - exp(-beta_ss * (T - t_k)))

Log-space parametrisation used inside fit_hawkes:
-------------------------------------------------
The optimiser works in log-space for all 10 parameters:
    u_i = log(theta_i)   so   theta_i = exp(u_i)

This removes lower-bound constraints (all params > 0 is automatic) and,
critically, equalises gradient magnitudes across mu, alpha, and beta —
the raw beta gradient is ~100x smaller than mu/alpha, which causes L-BFGS-B
to treat beta as nearly flat and converge to wrong values.

scipy.optimize.minimize is called with method='L-BFGS-B' (gradient-based,
handles bound constraints) with multiple random restarts to escape local optima.
"""

import warnings
import numpy as np
from scipy.optimize import minimize, OptimizeResult
from typing import Optional, List, Tuple

from .bivariate_hawkes import HawkesParams, compute_recursive_sums


# ----------------------------------------------------------------------
# Log-likelihood (public interface — unchanged)
# ----------------------------------------------------------------------

def neg_log_likelihood(
    params_arr:  np.ndarray,
    event_times: np.ndarray,
    event_types: np.ndarray,
    T:           float,
) -> float:
    """
    Negative log-likelihood (minimised by scipy).

    Parameters
    ----------
    params_arr  : [mu_b, mu_s, alpha_bb, alpha_bs, alpha_sb, alpha_ss,
                   beta_bb, beta_bs, beta_sb, beta_ss]
    event_times : sorted event times (seconds)
    event_types : 0=buy, 1=sell
    T           : observation window

    Returns
    -------
    float – negative log-likelihood (large value = bad fit)
    """
    params = HawkesParams.from_array(params_arr)

    # Hard penalties for invalid parameter regions
    if np.any(params_arr <= 0.0):
        return 1e10
    if not params.is_stationary():
        return 1e10

    n = len(event_times)
    if n == 0:
        return 1e10

    # --- intensities at every event via recursive O(n) pass ---
    _, _, _, _, lambdas_b, lambdas_s = compute_recursive_sums(
        event_times, event_types, params
    )

    buy_mask  = event_types == 0
    sell_mask = event_types == 1

    # Clamp to avoid log(0)
    lb_at_buy  = np.maximum(lambdas_b[buy_mask],  1e-12)
    ls_at_sell = np.maximum(lambdas_s[sell_mask], 1e-12)

    log_sum = np.sum(np.log(lb_at_buy)) + np.sum(np.log(ls_at_sell))

    # --- analytical integral terms ---
    buy_times  = event_times[buy_mask]
    sell_times = event_times[sell_mask]

    tau_b = T - buy_times    # time remaining after each buy event
    tau_s = T - sell_times   # time remaining after each sell event

    integral_b = (
        params.mu_b * T
        + np.sum((params.alpha_bb / params.beta_bb) * (1 - np.exp(-params.beta_bb * tau_b)))
        + np.sum((params.alpha_bs / params.beta_bs) * (1 - np.exp(-params.beta_bs * tau_s)))
    )
    integral_s = (
        params.mu_s * T
        + np.sum((params.alpha_sb / params.beta_sb) * (1 - np.exp(-params.beta_sb * tau_b)))
        + np.sum((params.alpha_ss / params.beta_ss) * (1 - np.exp(-params.beta_ss * tau_s)))
    )

    ll = log_sum - integral_b - integral_s
    return -ll   # negate because we minimise


# ----------------------------------------------------------------------
# Log-space internal helpers
# ----------------------------------------------------------------------

# Log-space bounds: u_i = log(theta_i), so bounds are log of the original bounds.
# theta bounds: mu in (1e-6, 20), alpha in (1e-6, 0.95), beta in (1e-3, 200)
_LOG_BOUNDS = [
    (np.log(1e-6), np.log(20.0)),   # log mu_b
    (np.log(1e-6), np.log(20.0)),   # log mu_s
    (np.log(1e-6), np.log(0.95)),   # log alpha_bb
    (np.log(1e-6), np.log(0.95)),   # log alpha_bs
    (np.log(1e-6), np.log(0.95)),   # log alpha_sb
    (np.log(1e-6), np.log(0.95)),   # log alpha_ss
    (np.log(1e-3), np.log(200.0)),  # log beta_bb
    (np.log(1e-3), np.log(200.0)),  # log beta_bs
    (np.log(1e-3), np.log(200.0)),  # log beta_sb
    (np.log(1e-3), np.log(200.0)),  # log beta_ss
]

# Public bounds (original alpha parametrisation) — kept for neg_log_likelihood callers
_BOUNDS = [
    (1e-6, 20.0),   # mu_b
    (1e-6, 20.0),   # mu_s
    (1e-6, 0.95),   # alpha_bb
    (1e-6, 0.95),   # alpha_bs
    (1e-6, 0.95),   # alpha_sb
    (1e-6, 0.95),   # alpha_ss
    (1e-3, 200.0),  # beta_bb
    (1e-3, 200.0),  # beta_bs
    (1e-3, 200.0),  # beta_sb
    (1e-3, 200.0),  # beta_ss
]


def _nll_logspace(
    log_params:  np.ndarray,
    event_times: np.ndarray,
    event_types: np.ndarray,
    T:           float,
) -> float:
    """NLL wrapper that accepts log(params) and exponentiates before evaluation.

    Working in log-space equalises gradient magnitudes across all parameters,
    preventing L-BFGS-B from treating beta as effectively flat (its raw gradient
    is ~100x smaller than mu/alpha gradients).
    """
    params_arr = np.exp(log_params)
    return neg_log_likelihood(params_arr, event_times, event_types, T)


# ----------------------------------------------------------------------
# MLE fitting with multiple restarts (log-space optimisation)
# ----------------------------------------------------------------------

def fit_hawkes(
    event_times: np.ndarray,
    event_types: np.ndarray,
    T:           Optional[float] = None,
    n_restarts:  int = 5,
    seed:        int = 42,
) -> Tuple[HawkesParams, object, List]:
    """
    Fit bivariate Hawkes process via MLE with multiple L-BFGS-B restarts.

    Internally optimises in log(param) space so that gradient magnitudes
    are equalised across mu, alpha, and beta parameters. This prevents the
    near-zero beta gradients from causing L-BFGS-B to stall at wrong values.

    Parameters
    ----------
    event_times : sorted event times (seconds from start)
    event_types : 0=buy, 1=sell
    T           : observation window (defaults to last event time)
    n_restarts  : number of random initialisations
    seed        : RNG seed

    Returns
    -------
    fitted_params : HawkesParams  – MLE estimates
    best_result   : scipy OptimizeResult from best run (x in original param space)
    all_results   : list of OptimizeResult from every restart (x in log space)
    """
    if T is None:
        T = float(event_times[-1])

    rng    = np.random.default_rng(seed)
    n_buy  = int(np.sum(event_types == 0))
    n_sell = int(np.sum(event_types == 1))

    # Method-of-moments baseline guesses
    mu_b_mom = max(n_buy  / T * 0.5, 1e-4)
    mu_s_mom = max(n_sell / T * 0.5, 1e-4)

    # Beta heuristic: use the empirical event rate as a natural time scale.
    # Events arrive at ~mean_rate per second; decay of ~3-5x that is typical.
    mean_rate  = max((n_buy + n_sell) / T, 1e-3)
    beta_scale = mean_rate * 4.0   # rough centre for beta distribution

    def _make_log_x0(i):
        """Starting point in log(param) space."""
        if i == 0:
            # Structured first guess
            x0 = np.array([
                mu_b_mom, mu_s_mom,
                0.20, 0.05, 0.05, 0.20,
                beta_scale, beta_scale, beta_scale, beta_scale,
            ])
            return np.log(np.clip(x0, 1e-9, None))
        # Random restarts — sample in natural space then log-transform
        beta_lo = max(beta_scale * 0.1, 0.1)
        beta_hi = beta_scale * 8.0
        x0 = np.array([
            rng.uniform(mu_b_mom * 0.3, mu_b_mom * 2.0),
            rng.uniform(mu_s_mom * 0.3, mu_s_mom * 2.0),
            rng.uniform(0.05, 0.45),   # alpha_bb
            rng.uniform(0.01, 0.20),   # alpha_bs
            rng.uniform(0.01, 0.20),   # alpha_sb
            rng.uniform(0.05, 0.45),   # alpha_ss
            rng.uniform(beta_lo, beta_hi),  # beta_bb
            rng.uniform(beta_lo, beta_hi),  # beta_bs
            rng.uniform(beta_lo, beta_hi),  # beta_sb
            rng.uniform(beta_lo, beta_hi),  # beta_ss
        ])
        return np.log(np.clip(x0, 1e-9, None))

    best_result_raw  = None
    best_nll         = np.inf
    all_results      = []
    best_x_natural   = None

    for i in range(n_restarts):
        log_x0 = np.clip(
            _make_log_x0(i),
            [b[0] for b in _LOG_BOUNDS],
            [b[1] for b in _LOG_BOUNDS],
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(
                _nll_logspace,
                x0=log_x0,
                args=(event_times, event_types, T),
                method="L-BFGS-B",
                bounds=_LOG_BOUNDS,
                options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 2000},
            )

        all_results.append(res)

        if res.fun < best_nll:
            best_nll        = res.fun
            best_result_raw = res
            best_x_natural  = np.exp(res.x)

    # Expose best result with x in original (natural) param space
    best_result = OptimizeResult(
        fun=best_result_raw.fun,
        x=best_x_natural,
        success=best_result_raw.success,
        message=best_result_raw.message,
        nit=best_result_raw.nit,
        njev=best_result_raw.njev,
        status=best_result_raw.status,
    )

    fitted_params = HawkesParams.from_array(best_x_natural)
    return fitted_params, best_result, all_results


# ----------------------------------------------------------------------
# Parameter recovery test (for validation notebooks / unit tests)
# ----------------------------------------------------------------------

def parameter_recovery_test(
    true_params: HawkesParams,
    T:           float = 5000.0,
    n_restarts:  int   = 5,
    seed:        int   = 42,
) -> dict:
    """
    Simulate from known parameters, fit MLE, report % recovery errors.

    Pass criterion (per spec): all parameters within 20% of true values.

    Returns
    -------
    dict with true_params, fitted_params, param_errors, diagnostics
    """
    from .simulate_hawkes import simulate_bivariate_hawkes

    _, _, all_times, all_types = simulate_bivariate_hawkes(
        true_params, T=T, seed=seed
    )

    fitted, result, _ = fit_hawkes(
        all_times, all_types, T=T, n_restarts=n_restarts, seed=seed
    )

    param_names = [
        "mu_b", "mu_s",
        "alpha_bb", "alpha_bs", "alpha_sb", "alpha_ss",
        "beta_bb",  "beta_bs",  "beta_sb",  "beta_ss",
    ]
    true_arr   = true_params.to_array()
    fitted_arr = fitted.to_array()
    pct_errors = np.abs(fitted_arr - true_arr) / (np.abs(true_arr) + 1e-12) * 100.0

    return {
        "true_params":       true_params,
        "fitted_params":     fitted,
        "n_events":          len(all_times),
        "n_buy":             int(np.sum(all_types == 0)),
        "n_sell":            int(np.sum(all_types == 1)),
        "log_likelihood":    float(-result.fun),
        "optimizer_success": bool(result.success),
        "param_errors":      dict(zip(param_names, pct_errors.tolist())),
        "max_pct_error":     float(np.max(pct_errors)),
        "mean_pct_error":    float(np.mean(pct_errors)),
        "all_within_20pct":  bool(np.all(pct_errors < 20.0)),
    }
