"""
bivariate_hawkes.py
-------------------
Conditional intensity functions for the bivariate exponential-kernel Hawkes process.

Process definition:
    lambda_b(t) = mu_b + SUM_j alpha_bb * exp(-beta_bb*(t-t_j^b))
                       + SUM_j alpha_bs * exp(-beta_bs*(t-t_j^s))

    lambda_s(t) = mu_s + SUM_j alpha_sb * exp(-beta_sb*(t-t_j^b))
                       + SUM_j alpha_ss * exp(-beta_ss*(t-t_j^s))

Recursive O(n) computation via:
    R_bb(k) = exp(-beta_bb * dt) * (R_bb(k-1) + 1[type_{k-1}=buy])
    R_bs(k) = exp(-beta_bs * dt) * (R_bs(k-1) + 1[type_{k-1}=sell])
    R_sb(k) = exp(-beta_sb * dt) * (R_sb(k-1) + 1[type_{k-1}=buy])
    R_ss(k) = exp(-beta_ss * dt) * (R_ss(k-1) + 1[type_{k-1}=sell])
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class HawkesParams:
    """
    Parameters for bivariate exponential-kernel Hawkes process.

    Attributes
    ----------
    mu_b, mu_s       : baseline (exogenous) arrival rates
    alpha_bb         : buy  self-excitation coefficient
    alpha_bs         : sell -> buy  cross-excitation coefficient
    alpha_sb         : buy  -> sell cross-excitation coefficient
    alpha_ss         : sell self-excitation coefficient
    beta_bb          : decay rate for buy  self-excitation
    beta_bs          : decay rate for sell -> buy  excitation
    beta_sb          : decay rate for buy  -> sell excitation
    beta_ss          : decay rate for sell self-excitation
    """
    mu_b:     float
    mu_s:     float
    alpha_bb: float
    alpha_bs: float
    alpha_sb: float
    alpha_ss: float
    beta_bb:  float
    beta_bs:  float
    beta_sb:  float
    beta_ss:  float

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------
    def to_array(self) -> np.ndarray:
        return np.array([
            self.mu_b, self.mu_s,
            self.alpha_bb, self.alpha_bs,
            self.alpha_sb, self.alpha_ss,
            self.beta_bb, self.beta_bs,
            self.beta_sb, self.beta_ss,
        ])

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "HawkesParams":
        return cls(
            mu_b=arr[0],     mu_s=arr[1],
            alpha_bb=arr[2], alpha_bs=arr[3],
            alpha_sb=arr[4], alpha_ss=arr[5],
            beta_bb=arr[6],  beta_bs=arr[7],
            beta_sb=arr[8],  beta_ss=arr[9],
        )

    # ------------------------------------------------------------------
    # Stationarity
    # ------------------------------------------------------------------
    def branching_matrix(self) -> np.ndarray:
        """
        2x2 branching-ratio matrix G where G[i,j] = alpha_ij / beta_ij.
        Row 0 = buy process, row 1 = sell process.
        Col 0 = contribution from buy events, col 1 = from sell events.
        """
        return np.array([
            [self.alpha_bb / self.beta_bb, self.alpha_bs / self.beta_bs],
            [self.alpha_sb / self.beta_sb, self.alpha_ss / self.beta_ss],
        ])

    def spectral_radius(self) -> float:
        """Spectral radius of branching matrix. Must be < 1 for stationarity."""
        eigs = np.linalg.eigvals(self.branching_matrix())
        return float(np.max(np.abs(eigs)))

    def is_stationary(self) -> bool:
        return self.spectral_radius() < 1.0

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------
    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"HawkesParams(\n"
            f"  mu_b={self.mu_b:.4f},     mu_s={self.mu_s:.4f}\n"
            f"  alpha_bb={self.alpha_bb:.4f}, alpha_bs={self.alpha_bs:.4f}\n"
            f"  alpha_sb={self.alpha_sb:.4f}, alpha_ss={self.alpha_ss:.4f}\n"
            f"  beta_bb={self.beta_bb:.4f},  beta_bs={self.beta_bs:.4f}\n"
            f"  beta_sb={self.beta_sb:.4f},  beta_ss={self.beta_ss:.4f}\n"
            f"  spectral_radius={self.spectral_radius():.4f}\n"
            f")"
        )


# ----------------------------------------------------------------------
# Core intensity computation
# ----------------------------------------------------------------------

try:
    import numba

    @numba.njit(fastmath=True)
    def _compute_recursive_sums_fast(
        event_times: np.ndarray,
        event_types: np.ndarray,
        beta_bb: float,
        beta_bs: float,
        beta_sb: float,
        beta_ss: float,
    ):
        n = len(event_times)
        R_bb = np.zeros(n)
        R_bs = np.zeros(n)
        R_sb = np.zeros(n)
        R_ss = np.zeros(n)
        for k in range(1, n):
            dt = event_times[k] - event_times[k - 1]
            c = event_types[k - 1]
            is_buy = 1.0 if c == 0 else 0.0
            is_sell = 1.0 if c == 1 else 0.0
            R_bb[k] = np.exp(-beta_bb * dt) * (R_bb[k - 1] + is_buy)
            R_bs[k] = np.exp(-beta_bs * dt) * (R_bs[k - 1] + is_sell)
            R_sb[k] = np.exp(-beta_sb * dt) * (R_sb[k - 1] + is_buy)
            R_ss[k] = np.exp(-beta_ss * dt) * (R_ss[k - 1] + is_sell)
        return R_bb, R_bs, R_sb, R_ss

    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False


def compute_recursive_sums(
    event_times: np.ndarray,
    event_types: np.ndarray,   # 0 = buy, 1 = sell
    params: HawkesParams,
) -> tuple:
    """
    Compute the four recursive R-sums and the conditional intensities
    at every event time in O(n) time.

    R_bb(k) = SUM_{j<k, type_j=0} exp(-beta_bb * (t_k - t_j))
    R_bs(k) = SUM_{j<k, type_j=1} exp(-beta_bs * (t_k - t_j))
    R_sb(k) = SUM_{j<k, type_j=0} exp(-beta_sb * (t_k - t_j))
    R_ss(k) = SUM_{j<k, type_j=1} exp(-beta_ss * (t_k - t_j))

    Recursive update (event k-1 -> k):
        R_xx(k) = exp(-beta_xx * dt) * (R_xx(k-1) + 1[type_{k-1} == relevant_type])

    Returns
    -------
    R_bb, R_bs, R_sb, R_ss : np.ndarray shape (n,)
    lambdas_b, lambdas_s   : conditional intensities at each event, shape (n,)
    """
    if _HAS_NUMBA:
        R_bb, R_bs, R_sb, R_ss = _compute_recursive_sums_fast(
            event_times,
            event_types,
            float(params.beta_bb),
            float(params.beta_bs),
            float(params.beta_sb),
            float(params.beta_ss),
        )
    else:
        n = len(event_times)
        R_bb = np.zeros(n)
        R_bs = np.zeros(n)
        R_sb = np.zeros(n)
        R_ss = np.zeros(n)

        for k in range(1, n):
            dt  = event_times[k] - event_times[k - 1]
            c   = event_types[k - 1]          # type of the *previous* event
            is_buy  = int(c == 0)
            is_sell = int(c == 1)

            R_bb[k] = np.exp(-params.beta_bb * dt) * (R_bb[k - 1] + is_buy)
            R_bs[k] = np.exp(-params.beta_bs * dt) * (R_bs[k - 1] + is_sell)
            R_sb[k] = np.exp(-params.beta_sb * dt) * (R_sb[k - 1] + is_buy)
            R_ss[k] = np.exp(-params.beta_ss * dt) * (R_ss[k - 1] + is_sell)

    lambdas_b = params.mu_b + params.alpha_bb * R_bb + params.alpha_bs * R_bs
    lambdas_s = params.mu_s + params.alpha_sb * R_sb + params.alpha_ss * R_ss

    return R_bb, R_bs, R_sb, R_ss, lambdas_b, lambdas_s

