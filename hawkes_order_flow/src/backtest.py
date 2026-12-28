"""
backtest.py
-----------
Event-level backtesting engine for the Hawkes alpha strategy.

Assumptions
-----------
- Market orders; fills at bid/ask (adverse to us).
- Transaction cost = spread_bps / 2 per side (half-spread per leg).
- One trade per signal change (no intra-bar scaling).
- Unit position size (fraction of initial capital per trade).

Also contains:
- compute_ofi_benchmark : naive Order Flow Imbalance baseline strategy
- compute_performance_metrics : Sharpe, drawdown, hit rate, etc.
- cost_sweep : Sharpe vs transaction cost sweep (robustness check)
"""

import numpy as np
import pandas as pd
from typing import Optional

from .alpha_signal import generate_trading_signals


# ----------------------------------------------------------------------
# Hawkes alpha strategy backtest
# ----------------------------------------------------------------------

def run_backtest(
    signal_df:         pd.DataFrame,
    prices:            Optional[np.ndarray] = None,
    spread_bps:        float = 2.0,
    max_hold_events:   int   = 200,
    initial_capital:   float = 10_000.0,
    trade_size_frac:   float = 0.01,
    entry_threshold:   float = 1.0,
    exit_threshold:    float = 0.3,
) -> dict:
    """
    Backtest the Hawkes alpha strategy.

    Parameters
    ----------
    signal_df        : output of compute_alpha_signals (with z_score column)
    prices           : price array aligned with signal_df rows.
                       If None, a synthetic random-walk price is generated.
    spread_bps       : half-spread transaction cost per side in basis points
    max_hold_events  : force-close after this many events (prevents stale positions)
    initial_capital  : starting portfolio value ($)
    trade_size_frac  : fraction of capital per trade leg
    entry_threshold  : z-score magnitude to enter
    exit_threshold   : z-score magnitude to exit

    Returns
    -------
    dict with equity_curve, trades DataFrame, metrics dict, annotated signal_df
    """
    df = generate_trading_signals(signal_df, entry_threshold, exit_threshold)
    n  = len(df)

    if prices is None:
        rng     = np.random.default_rng(99)
        returns = rng.normal(0, 0.0001, n)
        prices  = 100.0 * np.exp(np.cumsum(returns))

    prices = np.asarray(prices, dtype=float)

    half_spread = spread_bps / 10_000.0 / 2.0
    cost_per_trade = half_spread * 2.0  # round-trip (entry + exit each one side)

    cash          = initial_capital
    position      = 0           # -1, 0, +1
    entry_price   = 0.0
    entry_time    = 0.0
    hold_count    = 0
    equity_curve  = np.zeros(n)
    trades        = []

    for i in range(n):
        price    = prices[i]
        sig      = int(df["signal"].iloc[i])
        sig_chg  = int(df["signal_change"].iloc[i])

        # Mark-to-market
        unrealised = (
            position * (price - entry_price) * trade_size_frac * initial_capital
            if position != 0 else 0.0
        )
        equity_curve[i] = cash + unrealised

        if position != 0:
            hold_count += 1

        # Force-close timeout
        if position != 0 and hold_count >= max_hold_events:
            close_px = price * (1.0 + half_spread * position)
            pnl      = position * (close_px - entry_price) * trade_size_frac * initial_capital
            cash    += pnl - cost_per_trade * initial_capital * trade_size_frac
            trades.append({
                "open_time":   entry_time,
                "close_time":  df["time"].iloc[i],
                "direction":   position,
                "entry_price": entry_price,
                "exit_price":  close_px,
                "pnl":         pnl,
                "hold_events": hold_count,
                "reason":      "timeout",
            })
            position   = 0
            hold_count = 0

        # Signal-driven trade
        if sig_chg != 0:
            # Close existing position first
            if position != 0:
                close_px = price * (1.0 + half_spread * position)
                pnl      = position * (close_px - entry_price) * trade_size_frac * initial_capital
                cash    += pnl - cost_per_trade * initial_capital * trade_size_frac
                trades.append({
                    "open_time":   entry_time,
                    "close_time":  df["time"].iloc[i],
                    "direction":   position,
                    "entry_price": entry_price,
                    "exit_price":  close_px,
                    "pnl":         pnl,
                    "hold_events": hold_count,
                    "reason":      "signal",
                })
                position   = 0
                hold_count = 0

            # Open new position if signal is non-zero
            if sig != 0:
                entry_price = price * (1.0 + half_spread * (-sig))  # adverse fill
                position    = sig
                entry_time  = float(df["time"].iloc[i])
                hold_count  = 0

    # Close any open position at end of data
    if position != 0:
        close_px = prices[-1] * (1.0 + half_spread * position)
        pnl      = position * (close_px - entry_price) * trade_size_frac * initial_capital
        cash    += pnl
        trades.append({
            "open_time":   entry_time,
            "close_time":  float(df["time"].iloc[-1]),
            "direction":   position,
            "entry_price": entry_price,
            "exit_price":  close_px,
            "pnl":         pnl,
            "hold_events": hold_count,
            "reason":      "end_of_data",
        })

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=["open_time", "close_time", "direction",
                 "entry_price", "exit_price", "pnl", "hold_events", "reason"]
    )

    metrics = compute_performance_metrics(equity_curve, trades_df, initial_capital)

    return {
        "equity_curve": equity_curve,
        "event_times":  df["time"].values,
        "signals":      df["signal"].values,
        "trades":       trades_df,
        "metrics":      metrics,
        "signal_df":    df,
    }


# ----------------------------------------------------------------------
# Naive OFI benchmark
# ----------------------------------------------------------------------

def compute_ofi_benchmark(
    event_times:     np.ndarray,
    event_types:     np.ndarray,
    prices:          np.ndarray,
    ofi_window:      int   = 500,
    spread_bps:      float = 2.0,
    initial_capital: float = 10_000.0,
    trade_size_frac: float = 0.01,
    entry_z:         float = 1.0,
    exit_z:          float = 0.3,
) -> dict:
    """
    Naive Order Flow Imbalance (OFI) benchmark strategy.

    OFI(t) = (n_buy - n_sell) / window   in rolling event window
    Normalised to z-score; same entry/exit rules as Hawkes strategy.

    Used for DM-test comparison and Sharpe ratio benchmark.
    """
    n         = len(event_times)
    half_spread = spread_bps / 10_000.0 / 2.0

    # Rolling OFI
    ofi     = np.zeros(n)
    z_ofi   = np.zeros(n)
    zw      = min(ofi_window, n // 4)

    for i in range(ofi_window, n):
        types_w  = event_types[i - ofi_window : i]
        ofi[i]   = (np.sum(types_w == 0) - np.sum(types_w == 1)) / ofi_window

    for i in range(zw, n):
        w        = ofi[i - zw : i]
        mu_w     = np.mean(w)
        sig_w    = np.std(w) + 1e-12
        z_ofi[i] = (ofi[i] - mu_w) / sig_w

    # Strategy loop (same logic as Hawkes)
    cash         = initial_capital
    position     = 0
    entry_price  = 0.0
    entry_time   = 0.0
    equity_curve = np.zeros(n)
    trades       = []

    for i in range(n):
        price = prices[i]
        z     = z_ofi[i]

        unrealised = (
            position * (price - entry_price) * trade_size_frac * initial_capital
            if position != 0 else 0.0
        )
        equity_curve[i] = cash + unrealised

        prev_pos = position

        if position == 0:
            if z >  entry_z:  position =  1
            elif z < -entry_z: position = -1
        elif position == 1:
            if z < -entry_z:  position = -1
            elif abs(z) < exit_z: position = 0
        else:
            if z >  entry_z:  position =  1
            elif abs(z) < exit_z: position = 0

        # Record trade on position change
        if position != prev_pos:
            if prev_pos != 0:
                close_px = price * (1.0 + half_spread * prev_pos)
                pnl      = prev_pos * (close_px - entry_price) * trade_size_frac * initial_capital
                cash    += pnl
                trades.append({"direction": prev_pos, "pnl": pnl})
            if position != 0:
                entry_price = price * (1.0 + half_spread * (-position))
                entry_time  = float(event_times[i])

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(columns=["direction", "pnl"])
    metrics   = compute_performance_metrics(equity_curve, trades_df, initial_capital)

    return {
        "ofi":          ofi,
        "z_ofi":        z_ofi,
        "equity_curve": equity_curve,
        "trades":       trades_df,
        "metrics":      metrics,
    }


# ----------------------------------------------------------------------
# Performance metrics
# ----------------------------------------------------------------------

def compute_performance_metrics(
    equity_curve:    np.ndarray,
    trades_df:       pd.DataFrame,
    initial_capital: float,
    events_per_day:  int = 86_400,
) -> dict:
    """
    Compute comprehensive performance metrics from an equity curve.

    Sharpe is annualised assuming `events_per_day` events per trading day
    and 252 trading days per year.
    """
    returns = np.diff(equity_curve) / (equity_curve[:-1] + 1e-12)
    returns = returns[np.isfinite(returns)]

    # Annualised Sharpe
    if len(returns) > 1 and np.std(returns) > 1e-12:
        ann_factor = np.sqrt(events_per_day * 252)
        sharpe     = np.mean(returns) / np.std(returns) * ann_factor
    else:
        sharpe = 0.0

    # Maximum drawdown
    peak       = np.maximum.accumulate(equity_curve)
    drawdown   = (equity_curve - peak) / (peak + 1e-12)
    max_dd     = float(np.min(drawdown))

    # Total return
    total_ret  = (equity_curve[-1] - initial_capital) / initial_capital

    # Trade-level metrics
    if not trades_df.empty and "pnl" in trades_df.columns:
        n_trades    = len(trades_df)
        winners     = (trades_df["pnl"] > 0).sum()
        hit_rate    = winners / n_trades if n_trades else 0.0
        avg_pnl     = float(trades_df["pnl"].mean())
        avg_win     = float(trades_df.loc[trades_df["pnl"] > 0, "pnl"].mean()) if winners > 0 else 0.0
        avg_loss    = float(trades_df.loc[trades_df["pnl"] <= 0, "pnl"].mean()) if (n_trades - winners) > 0 else 0.0
        pf          = abs(avg_win / avg_loss) if avg_loss != 0 else np.inf
    else:
        n_trades = hit_rate = avg_pnl = avg_win = avg_loss = 0
        pf = 0.0

    return {
        "sharpe_ratio":      float(sharpe),
        "max_drawdown":      max_dd,
        "total_return":      float(total_ret),
        "n_trades":          int(n_trades),
        "hit_rate":          float(hit_rate),
        "avg_pnl_per_trade": float(avg_pnl),
        "avg_win":           float(avg_win),
        "avg_loss":          float(avg_loss),
        "profit_factor":     float(pf),
        "final_equity":      float(equity_curve[-1]),
    }


# ----------------------------------------------------------------------
# Transaction cost sweep
# ----------------------------------------------------------------------

def cost_sweep(
    signal_df:       pd.DataFrame,
    prices:          np.ndarray,
    cost_range_bps:  np.ndarray = None,
    initial_capital: float      = 10_000.0,
) -> pd.DataFrame:
    """
    Re-run backtest across a range of transaction costs.

    Returns DataFrame with columns: cost_bps, sharpe, total_return,
    max_drawdown, hit_rate, n_trades.

    Per spec: strategy should remain profitable from 0.5 bps to 5 bps.
    """
    if cost_range_bps is None:
        cost_range_bps = np.arange(0.5, 5.5, 0.5)

    rows = []
    for c in cost_range_bps:
        res = run_backtest(
            signal_df,
            prices=prices,
            spread_bps=c,
            initial_capital=initial_capital,
        )
        m = res["metrics"]
        rows.append({
            "cost_bps":    c,
            "sharpe":      m["sharpe_ratio"],
            "total_return": m["total_return"],
            "max_drawdown": m["max_drawdown"],
            "hit_rate":    m["hit_rate"],
            "n_trades":    m["n_trades"],
        })

    return pd.DataFrame(rows)
