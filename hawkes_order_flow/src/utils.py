"""
utils.py
--------
Data loading, preprocessing, and statistical utilities.

Key functions
-------------
download_binance_trades   : pull tick data from Binance REST API
load_trades_csv           : load previously saved CSV
preprocess_trades         : convert raw Binance DataFrame -> event arrays
generate_synthetic_prices : Kyle-impact price model for backtesting
train_test_split_events   : temporal 70/30 split (no shuffling)
diebold_mariano_test      : DM test for equal predictive accuracy
"""

import time
import numpy as np
import pandas as pd
from typing import Optional, Tuple

try:
    import requests
    _HAS_REQUESTS = True
except ImportError:
    _HAS_REQUESTS = False


# ----------------------------------------------------------------------
# Binance data download
# ----------------------------------------------------------------------

def download_binance_trades(
    symbol:    str = "BTCUSDT",
    days:      int = 7,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Download recent tick-by-tick trades from Binance REST API.

    Binance convention
    ------------------
    isBuyerMaker = True  ->  SELL-initiated trade  (market sell, maker was buyer)
    isBuyerMaker = False ->  BUY-initiated trade   (market buy,  taker was buyer)

    Parameters
    ----------
    symbol    : Binance trading pair, e.g. "BTCUSDT"
    days      : approximate number of days to download
    save_path : if given, save result to this CSV path

    Returns
    -------
    pd.DataFrame with columns: timestamp_ms, price, qty, is_buyer_maker
    """
    if not _HAS_REQUESTS:
        raise ImportError("Install requests: pip install requests")

    endpoint  = "https://api.binance.com/api/v3/trades"
    all_rows  = []
    last_id   = None
    n_batches = 0
    max_batches = days * 24 * 4   # ~15 min per batch at 1000 trades/batch

    print(f"Downloading {days} days of {symbol} tick data from Binance...")

    while n_batches < max_batches:
        params = {"symbol": symbol, "limit": 1000}
        if last_id is not None:
            params["fromId"] = last_id

        try:
            resp = requests.get(endpoint, params=params, timeout=15)
            resp.raise_for_status()
            batch = resp.json()
        except Exception as exc:
            print(f"  API error on batch {n_batches}: {exc}")
            time.sleep(2.0)
            break

        if not batch:
            break

        all_rows.extend(batch)
        last_id   = batch[-1]["id"] + 1
        n_batches += 1

        if n_batches % 20 == 0:
            print(f"  {len(all_rows):,} trades downloaded...")

        time.sleep(0.12)   # stay well within Binance rate limits

    if not all_rows:
        raise ValueError("No data downloaded — check symbol name and network.")

    df = pd.DataFrame(all_rows)
    df = df.rename(columns={
        "time":         "timestamp_ms",
        "price":        "price",
        "qty":          "qty",
        "isBuyerMaker": "is_buyer_maker",
    })
    df["timestamp_ms"]   = pd.to_numeric(df["timestamp_ms"])
    df["price"]          = pd.to_numeric(df["price"])
    df["qty"]            = pd.to_numeric(df["qty"])
    df["is_buyer_maker"] = df["is_buyer_maker"].astype(bool)
    df = df.sort_values("timestamp_ms").reset_index(drop=True)

    print(f"Downloaded {len(df):,} trades.")

    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Saved to {save_path}")

    return df[["timestamp_ms", "price", "qty", "is_buyer_maker"]]


def load_trades_csv(filepath: str) -> pd.DataFrame:
    """Load previously saved Binance trade CSV."""
    df = pd.read_csv(filepath)
    df["timestamp_ms"]   = pd.to_numeric(df["timestamp_ms"])
    df["price"]          = pd.to_numeric(df["price"])
    df["is_buyer_maker"] = df["is_buyer_maker"].astype(bool)
    return df.sort_values("timestamp_ms").reset_index(drop=True)


# ----------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------

def preprocess_trades(
    df:               pd.DataFrame,
    warmup_seconds:   float = 60.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert raw Binance trades DataFrame into event arrays.

    Parameters
    ----------
    df             : output of download_binance_trades or load_trades_csv
    warmup_seconds : discard first N seconds (let intensity warm up)

    Returns
    -------
    event_times : float np.ndarray – seconds since first trade
    event_types : int   np.ndarray – 0=buy, 1=sell
    prices      : float np.ndarray – mid-price proxy at each event
    """
    df = df.copy().sort_values("timestamp_ms").reset_index(drop=True)

    # Convert ms -> seconds
    t0            = float(df["timestamp_ms"].iloc[0])
    df["time_s"]  = (df["timestamp_ms"] - t0) / 1000.0

    # Warmup removal
    df = df[df["time_s"] >= warmup_seconds].reset_index(drop=True)

    # Direction mapping
    # is_buyer_maker=True  -> sell-initiated -> type 1
    # is_buyer_maker=False -> buy-initiated  -> type 0
    df["type"] = df["is_buyer_maker"].apply(lambda x: 1 if x else 0)

    # Drop duplicate timestamps (keep first)
    df = df.drop_duplicates(subset=["timestamp_ms"]).reset_index(drop=True)

    event_times = df["time_s"].values.astype(np.float64)
    event_types = df["type"].values.astype(np.int32)
    prices      = df["price"].values.astype(np.float64)

    return event_times, event_types, prices


# ----------------------------------------------------------------------
# Synthetic prices (for testing without live data)
# ----------------------------------------------------------------------

def generate_synthetic_prices(
    event_times:        np.ndarray,
    event_types:        np.ndarray,
    initial_price:      float = 30_000.0,
    vol_per_event:      float = 0.0001,
    impact_coeff:       float = 0.00003,
    seed:               int   = 42,
) -> np.ndarray:
    """
    Synthetic price series with simple Kyle-style market impact.

    price_{i+1} = price_i + impact * direction + noise

    Parameters
    ----------
    vol_per_event  : noise std as fraction of price per event
    impact_coeff   : directional price impact as fraction of price per event
    """
    rng    = np.random.default_rng(seed)
    n      = len(event_times)
    prices = np.empty(n)
    prices[0] = initial_price

    for i in range(1, n):
        direction = 1.0 if event_types[i] == 0 else -1.0
        noise     = rng.normal(0.0, vol_per_event)  * prices[i - 1]
        impact    = impact_coeff * direction * prices[i - 1]
        prices[i] = prices[i - 1] + impact + noise

    return prices


# ----------------------------------------------------------------------
# Train / test split
# ----------------------------------------------------------------------

def train_test_split_events(
    event_times: np.ndarray,
    event_types: np.ndarray,
    prices:      np.ndarray,
    train_pct:   float = 0.70,
) -> tuple:
    """
    Temporal 70/30 split — no shuffling (essential for time-series data).

    Test times are re-normalised to start from 0 so MLE T parameter
    is correctly set during out-of-sample calibration.

    Returns
    -------
    (train_times, train_types, train_prices),
    (test_times,  test_types,  test_prices)
    """
    n     = len(event_times)
    split = int(n * train_pct)

    train = (event_times[:split], event_types[:split], prices[:split])

    test_times  = event_times[split:].copy()
    test_types  = event_types[split:]
    test_prices = prices[split:]

    if len(test_times) > 0:
        test_times = test_times - test_times[0]   # re-normalise to 0

    return train, (test_times, test_types, test_prices)


# ----------------------------------------------------------------------
# Diebold-Mariano test
# ----------------------------------------------------------------------

def diebold_mariano_test(
    errors_hawkes: np.ndarray,
    errors_ofi:    np.ndarray,
    h:             int = 1,
) -> dict:
    """
    Diebold-Mariano test for equal predictive accuracy.

    H0: both models have equal predictive accuracy (squared loss).
    H1: Hawkes is more accurate (one-sided).

    Parameters
    ----------
    errors_hawkes : forecast errors from Hawkes alpha model
    errors_ofi    : forecast errors from naive OFI baseline
    h             : forecast horizon (used for Newey-West correction)

    Returns
    -------
    dict with dm_statistic, p_value, model1_better, interpretation
    """
    from scipy import stats

    d        = errors_ofi ** 2 - errors_hawkes ** 2   # loss differential
    n        = len(d)
    d_mean   = np.mean(d)
    d_c      = d - d_mean

    # Newey-West variance with h-1 lags
    var_d    = np.var(d, ddof=1)
    for lag in range(1, h):
        gamma = np.mean(d_c[lag:] * d_c[:-lag])
        var_d += 2.0 * (1.0 - lag / h) * gamma

    var_d    = max(var_d, 1e-12)
    dm_stat  = d_mean / np.sqrt(var_d / n)

    # One-sided p-value: P(Z > dm_stat) under H0
    p_value  = float(1.0 - stats.norm.cdf(dm_stat))

    return {
        "dm_statistic":          float(dm_stat),
        "p_value":               p_value,
        "loss_differential_mean": float(d_mean),
        "hawkes_better":         p_value < 0.05,
        "interpretation": (
            "Hawkes significantly outperforms OFI (p < 0.05)"
            if p_value < 0.05 else
            "No statistically significant difference (p >= 0.05)"
        ),
    }
