"""
DEX Backtester
==============
An event-driven backtester for on-chain / DEX strategies.

Design priorities, in order:
  1. No look-ahead bias. Signals are computed on bar t and executed at bar t+1's
     open. If you break this, your results are fiction.
  2. Honest cost modelling. On-chain, slippage against pool depth is usually the
     dominant cost -- larger than the swap fee and gas combined. It is modelled
     from the constant-product curve against the pool's reported liquidity.
  3. Out-of-sample discipline. Every run splits into train/test. A strategy that
     only works on the train half is a curve-fit, not an edge.

Data format (CSV), one file per token/pair, ascending by timestamp:
    timestamp,open,high,low,close,volume_usd,liquidity_usd
Timestamps may be ISO strings or unix seconds.

Usage:
    python dex_backtester.py --demo
    python dex_backtester.py --csv pair.csv --strategy momentum
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------


@dataclass
class CostModel:
    """
    Execution costs for an AMM swap.

    swap_fee_bps : the pool's fee (30 bps = Uniswap v2 standard).
    gas_usd      : flat cost per transaction, both entry and exit.
    extra_bps    : buffer for MEV/sandwiching, failed-tx retries, priority fees.
    """

    swap_fee_bps: float = 30.0
    gas_usd: float = 0.50
    extra_bps: float = 10.0

    def price_impact_frac(self, trade_usd: float, liquidity_usd: float) -> float:
        """
        Fraction of value lost to price impact on a constant-product AMM.

        For pool reserves (Rq, Rb) with x*y=k, a trade of size dx receives
        Rq/(Rq+dx) of the ideal spot-price amount. So the loss fraction is
        dx/(Rq+dx). Reported "liquidity" is the total pool value (both sides),
        so the quote-side reserve is roughly half of it.

        This is the single most important line in the backtester. A $5k trade
        into a $20k pool loses ~33% to impact on entry alone, and the same
        again on exit. Most DEX strategies die right here.
        """
        if liquidity_usd <= 0:
            return 1.0
        reserve_quote = liquidity_usd / 2.0
        return trade_usd / (reserve_quote + trade_usd)

    def total_cost_frac(self, trade_usd: float, liquidity_usd: float) -> float:
        """Total proportional cost of one swap (impact + fee + buffer)."""
        impact = self.price_impact_frac(trade_usd, liquidity_usd)
        fees = (self.swap_fee_bps + self.extra_bps) / 10_000.0
        return min(impact + fees, 0.99)

    def apply_buy(self, cash_usd: float, liquidity_usd: float) -> tuple[float, float]:
        """Spend cash_usd. Returns (position_value_usd, cost_usd)."""
        cash_after_gas = max(cash_usd - self.gas_usd, 0.0)
        cost_frac = self.total_cost_frac(cash_after_gas, liquidity_usd)
        position = cash_after_gas * (1.0 - cost_frac)
        return position, cash_usd - position

    def apply_sell(self, position_usd: float, liquidity_usd: float) -> tuple[float, float]:
        """Liquidate position_usd. Returns (cash_out_usd, cost_usd)."""
        cost_frac = self.total_cost_frac(position_usd, liquidity_usd)
        cash = position_usd * (1.0 - cost_frac) - self.gas_usd
        cash = max(cash, 0.0)
        return cash, position_usd - cash


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


class Strategy:
    """
    Base class. Implement generate_signals to return a Series of target
    exposure in [0, 1] aligned to the input index.

    CRITICAL: the value at index t may only use data up to and including t.
    The engine shifts signals by one bar before execution, but a strategy that
    peeks inside its own calculation will still leak the future.
    """

    name = "base"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        raise NotImplementedError


class BuyAndHold(Strategy):
    """Benchmark. If your strategy can't beat this, it has no edge."""

    name = "buy_and_hold"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=df.index)


class Momentum(Strategy):
    """
    Long when fast MA > slow MA and the pool has enough depth to trade.
    The classic trend-follower -- works in trending regimes, bleeds in chop.
    """

    name = "momentum"

    def __init__(self, fast: int = 12, slow: int = 48, min_liquidity: float = 25_000):
        self.fast, self.slow = fast, slow
        self.min_liquidity = min_liquidity

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        fast = df["close"].rolling(self.fast).mean()
        slow = df["close"].rolling(self.slow).mean()
        sig = (fast > slow).astype(float)
        sig[df["liquidity_usd"] < self.min_liquidity] = 0.0
        return sig.fillna(0.0)


class MeanReversion(Strategy):
    """
    Long when price is stretched below its own mean by z_entry sigma,
    flat again once it reverts to z_exit. Fades noise, gets run over by trends.
    """

    name = "mean_reversion"

    def __init__(self, lookback: int = 48, z_entry: float = -2.0, z_exit: float = -0.25,
                 min_liquidity: float = 25_000):
        self.lookback, self.z_entry, self.z_exit = lookback, z_entry, z_exit
        self.min_liquidity = min_liquidity

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        mean = df["close"].rolling(self.lookback).mean()
        std = df["close"].rolling(self.lookback).std()
        z = (df["close"] - mean) / std.replace(0, np.nan)

        sig = np.zeros(len(df))
        holding = False
        for i, zi in enumerate(z.to_numpy()):
            if np.isnan(zi):
                sig[i] = 0.0
                continue
            if not holding and zi <= self.z_entry:
                holding = True
            elif holding and zi >= self.z_exit:
                holding = False
            sig[i] = 1.0 if holding else 0.0

        out = pd.Series(sig, index=df.index)
        out[df["liquidity_usd"] < self.min_liquidity] = 0.0
        return out


class BreakoutWithStops(Strategy):
    """
    Breakout entry with an ATR-style stop and take-profit -- the closest
    analogue to the meme-coin ladder, expressed so it can be measured.
    """

    name = "breakout"

    def __init__(self, lookback: int = 24, stop_pct: float = 0.25,
                 take_profit_pct: float = 1.0, min_liquidity: float = 25_000):
        self.lookback = lookback
        self.stop_pct = stop_pct
        self.take_profit_pct = take_profit_pct
        self.min_liquidity = min_liquidity

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        highs = df["high"].rolling(self.lookback).max().shift(1)
        close = df["close"].to_numpy()
        breakout = (df["close"] > highs).to_numpy()
        liq_ok = (df["liquidity_usd"] >= self.min_liquidity).to_numpy()

        sig = np.zeros(len(df))
        entry_price = None
        for i in range(len(df)):
            if entry_price is None:
                if breakout[i] and liq_ok[i]:
                    entry_price = close[i]
                    sig[i] = 1.0
            else:
                ret = close[i] / entry_price - 1.0
                if ret <= -self.stop_pct or ret >= self.take_profit_pct:
                    entry_price = None
                    sig[i] = 0.0
                else:
                    sig[i] = 1.0
        return pd.Series(sig, index=df.index)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    metrics: dict
    strategy: str
    label: str = ""

    def __str__(self) -> str:
        m = self.metrics
        head = f"{self.strategy}" + (f" [{self.label}]" if self.label else "")
        return (
            f"\n{head}\n"
            f"{'-' * len(head)}\n"
            f"  Total return      {m['total_return']:>10.1%}\n"
            f"  Ann. return       {m['annual_return']:>10.1%}\n"
            f"  Ann. volatility   {m['annual_vol']:>10.1%}\n"
            f"  Sharpe            {m['sharpe']:>10.2f}\n"
            f"  Max drawdown      {m['max_drawdown']:>10.1%}\n"
            f"  Trades            {m['n_trades']:>10d}\n"
            f"  Win rate          {m['win_rate']:>10.1%}\n"
            f"  Profit factor     {m['profit_factor']:>10.2f}\n"
            f"  Cost drag         {m['cost_drag']:>10.1%}  <- lost to slippage+fees\n"
        )


class Backtester:
    def __init__(self, costs: CostModel | None = None, initial_capital: float = 1_000.0,
                 bars_per_year: float | None = None):
        self.costs = costs or CostModel()
        self.initial_capital = initial_capital
        # None = infer from the data's own timestamps (correct for 1m/15m/1h/1d)
        self.bars_per_year = bars_per_year

    def run(self, df: pd.DataFrame, strategy: Strategy, label: str = "") -> BacktestResult:
        df = validate_data(df)
        raw_signal = strategy.generate_signals(df)

        # THE anti-look-ahead line: a signal computed from bar t's close can
        # only be acted on at bar t+1. Delete this shift and every strategy
        # below becomes magically profitable and completely worthless.
        signal = raw_signal.shift(1).fillna(0.0)

        cash = self.initial_capital
        units = 0.0                # token units held
        equity = np.zeros(len(df))
        total_costs = 0.0
        trades: list[dict] = []
        open_trade: dict | None = None

        opens = df["open"].to_numpy()
        closes = df["close"].to_numpy()
        liq = df["liquidity_usd"].to_numpy()
        sig = signal.to_numpy()
        idx = df.index

        for i in range(len(df)):
            px_exec = opens[i]
            want_in = sig[i] > 0.5
            is_in = units > 0

            if want_in and not is_in and cash > self.costs.gas_usd:
                pos_usd, cost = self.costs.apply_buy(cash, liq[i])
                if pos_usd > 0:
                    units = pos_usd / px_exec
                    total_costs += cost
                    cash = 0.0
                    open_trade = {
                        "entry_time": idx[i], "entry_price": px_exec,
                        "entry_cost": cost, "size_usd": pos_usd,
                    }

            elif is_in and not want_in:
                pos_usd = units * px_exec
                cash_out, cost = self.costs.apply_sell(pos_usd, liq[i])
                total_costs += cost
                if open_trade is not None:
                    pnl = cash_out - (open_trade["size_usd"] + open_trade["entry_cost"])
                    open_trade.update({
                        "exit_time": idx[i], "exit_price": px_exec,
                        "exit_cost": cost, "pnl_usd": pnl,
                        "return_pct": cash_out / (open_trade["size_usd"] + open_trade["entry_cost"]) - 1.0,
                    })
                    trades.append(open_trade)
                    open_trade = None
                cash = cash_out
                units = 0.0

            equity[i] = cash + units * closes[i]

        # Force-close any open position at the final close for accounting.
        if units > 0 and open_trade is not None:
            pos_usd = units * closes[-1]
            cash_out, cost = self.costs.apply_sell(pos_usd, liq[-1])
            total_costs += cost
            pnl = cash_out - (open_trade["size_usd"] + open_trade["entry_cost"])
            open_trade.update({
                "exit_time": idx[-1], "exit_price": closes[-1], "exit_cost": cost,
                "pnl_usd": pnl,
                "return_pct": cash_out / (open_trade["size_usd"] + open_trade["entry_cost"]) - 1.0,
                "forced_close": True,
            })
            trades.append(open_trade)

        eq = pd.Series(equity, index=idx)
        trades_df = pd.DataFrame(trades)
        bpy = self.bars_per_year or infer_bars_per_year(idx)
        metrics = compute_metrics(eq, trades_df, total_costs,
                                  self.initial_capital, bpy)
        return BacktestResult(eq, trades_df, metrics, strategy.name, label)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def infer_bars_per_year(index: pd.DatetimeIndex) -> float:
    """
    Work out the bar size from the index so Sharpe/annualised figures are right.
    Hardcoding 8760 (hourly) onto 15-minute data inflates Sharpe by ~2x.
    """
    if len(index) < 3:
        return 8760.0
    deltas = pd.Series(index).diff().dropna()
    median_sec = deltas.dt.total_seconds().median()
    if median_sec <= 0:
        return 8760.0
    return (365.25 * 24 * 3600) / median_sec


def compute_metrics(equity: pd.Series, trades: pd.DataFrame, total_costs: float,
                    initial_capital: float, bars_per_year: float) -> dict:
    rets = equity.pct_change().fillna(0.0)
    total_return = equity.iloc[-1] / initial_capital - 1.0

    n_bars = max(len(equity), 1)
    years = n_bars / bars_per_year
    if years > 0 and equity.iloc[-1] > 0:
        annual_return = (equity.iloc[-1] / initial_capital) ** (1 / years) - 1.0
    else:
        annual_return = -1.0

    annual_vol = rets.std() * math.sqrt(bars_per_year)
    sharpe = (rets.mean() * bars_per_year) / annual_vol if annual_vol > 0 else 0.0

    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    max_dd = drawdown.min()

    if len(trades) and "pnl_usd" in trades:
        wins = trades[trades["pnl_usd"] > 0]["pnl_usd"]
        losses = trades[trades["pnl_usd"] <= 0]["pnl_usd"]
        win_rate = len(wins) / len(trades)
        profit_factor = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
    else:
        win_rate, profit_factor = 0.0, 0.0

    return {
        "total_return": float(total_return),
        "annual_return": float(annual_return),
        "annual_vol": float(annual_vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_dd),
        "n_trades": int(len(trades)),
        "win_rate": float(win_rate),
        "profit_factor": float(profit_factor),
        "cost_drag": float(total_costs / initial_capital),
        "final_equity": float(equity.iloc[-1]),
    }


# ---------------------------------------------------------------------------
# Data handling
# ---------------------------------------------------------------------------


REQUIRED_COLS = ["open", "high", "low", "close", "volume_usd", "liquidity_usd"]


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
    if df[["open", "high", "low", "close"]].le(0).any().any():
        raise ValueError("non-positive prices found -- clean the data first")
    if df[REQUIRED_COLS].isna().any().any():
        raise ValueError("NaNs in required columns -- clean the data first")
    return df


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    ts_col = next((c for c in ("timestamp", "time", "date") if c in df.columns), None)
    if ts_col is None:
        raise ValueError("no timestamp/time/date column found")
    ts = df[ts_col]
    if pd.api.types.is_numeric_dtype(ts):
        unit = "ms" if ts.iloc[0] > 1e11 else "s"
        df.index = pd.to_datetime(ts, unit=unit)
    else:
        df.index = pd.to_datetime(ts)
    return validate_data(df.drop(columns=[ts_col]))


def train_test_split(df: pd.DataFrame, train_frac: float = 0.6):
    cut = int(len(df) * train_frac)
    return df.iloc[:cut], df.iloc[cut:]


def make_synthetic_data(n_bars: int = 3000, seed: int = 42,
                        liquidity_usd: float = 60_000) -> pd.DataFrame:
    """
    Synthetic price path for smoke-testing the engine only.

    This is a random walk with a couple of trend regimes. It is NOT a substitute
    for real data and results on it mean nothing about a strategy's edge. It
    exists to prove the plumbing works.
    """
    rng = np.random.default_rng(seed)
    drift = np.zeros(n_bars)
    for start, end, d in [(400, 900, 0.0016), (1400, 1700, -0.0018), (2200, 2700, 0.0011)]:
        drift[start:end] = d
    shocks = rng.normal(0, 0.028, n_bars) + drift
    close = 100 * np.exp(np.cumsum(shocks))

    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.010, n_bars)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.010, n_bars)))
    volume = np.abs(rng.normal(50_000, 20_000, n_bars))
    liq = liquidity_usd * (1 + 0.3 * np.sin(np.linspace(0, 12, n_bars)))

    idx = pd.date_range("2024-01-01", periods=n_bars, freq="h")
    return pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close,
        "volume_usd": volume, "liquidity_usd": liq,
    }, index=idx)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


STRATEGIES = {
    "buy_and_hold": BuyAndHold,
    "momentum": Momentum,
    "mean_reversion": MeanReversion,
    "breakout": BreakoutWithStops,
}


def run_suite(df: pd.DataFrame, costs: CostModel, capital: float = 1_000.0) -> None:
    train, test = train_test_split(df)
    bt = Backtester(costs=costs, initial_capital=capital)

    print("=" * 62)
    print(f"Bars: {len(df)}  |  Train: {len(train)}  Test: {len(test)}")
    print(f"Capital: ${capital:,.0f}  |  Pool liquidity (median): "
          f"${df['liquidity_usd'].median():,.0f}")
    impact = costs.price_impact_frac(capital, df["liquidity_usd"].median())
    print(f"Round-trip cost on a full-size trade: ~{2 * impact:.1%} to impact alone")
    print("=" * 62)

    for name, cls in STRATEGIES.items():
        strat_train, strat_test = cls(), cls()
        print(bt.run(train, strat_train, label="TRAIN"))
        print(bt.run(test, strat_test, label="TEST (out-of-sample)"))
        print("." * 62)

    print("\nRead the TEST rows, not the TRAIN rows. A strategy that looks good")
    print("on train and falls apart on test is fitted noise. Compare everything")
    print("against buy_and_hold -- beating it is the actual bar.\n")


def main() -> None:
    p = argparse.ArgumentParser(description="DEX strategy backtester")
    p.add_argument("--csv", help="path to OHLCV+liquidity CSV")
    p.add_argument("--demo", action="store_true", help="run on synthetic data")
    p.add_argument("--capital", type=float, default=1_000.0)
    p.add_argument("--swap-fee-bps", type=float, default=30.0)
    p.add_argument("--gas-usd", type=float, default=0.50)
    p.add_argument("--extra-bps", type=float, default=10.0)
    args = p.parse_args()

    costs = CostModel(swap_fee_bps=args.swap_fee_bps, gas_usd=args.gas_usd,
                      extra_bps=args.extra_bps)

    if args.demo:
        print("\n*** SYNTHETIC DATA -- plumbing test only, results are meaningless ***")
        df = make_synthetic_data()
    elif args.csv:
        df = load_csv(args.csv)
    else:
        p.error("supply --csv PATH or --demo")

    run_suite(df, costs, capital=args.capital)


if __name__ == "__main__":
    main()
