"""
New-pool sampler -- measuring the one number the strategy depends on
====================================================================
What fraction of NEW pools reach 2x before hitting a stop, in the first hours
of life? Every "most 2x happen in 30 minutes" observation is drawn from tokens
that already 2x'd. This measures the full population instead.

Two modes.

COLLECT (run on a schedule, e.g. every 15 min via cron):
    Snapshots GeckoTerminal's new_pools feed and appends every pool it sees to
    a registry. Pools are recorded at DISCOVERY time, before their fate is
    known. This is what makes the sample survivorship-free: the ones that die
    stay in the registry.

        python newpool_sampler.py --collect --network base

MEASURE (run later, once pools have had time to live or die):
    Pulls 15-minute candles for every registered pool and runs barrier analysis
    from each pool's first bar.

        python newpool_sampler.py --measure --network base --hold-bars 8

Why the collect step is unavoidable: the new_pools endpoint only shows what is
new right now. You cannot ask it what was new last week. Either you collect
forward for a few days, or you pull PairCreated events from chain/Dune. This
does the former; it needs 3-7 days of collection before MEASURE means anything.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone

import numpy as np

import gecko_fetch as gf
from dex_backtester import CostModel

REGISTRY = "registry_{network}.csv"
REG_FIELDS = ["pool_address", "name", "created_at", "first_seen",
              "liquidity_at_discovery", "price_at_discovery"]


# ---------------------------------------------------------------------------
# Collect
# ---------------------------------------------------------------------------


def load_registry(path: str) -> dict[str, dict]:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {r["pool_address"]: r for r in csv.DictReader(f)}


def save_registry(path: str, reg: dict[str, dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REG_FIELDS)
        w.writeheader()
        for r in reg.values():
            w.writerow({k: r.get(k, "") for k in REG_FIELDS})


def collect(network: str, min_liquidity: float = 3_000) -> None:
    path = REGISTRY.format(network=network)
    reg = load_registry(path)
    before = len(reg)

    pools = gf.discover_pools(network, "new", limit=100)
    now = datetime.now(timezone.utc).isoformat()

    added = 0
    for p in pools:
        addr = p["pool_address"]
        if not addr or addr in reg:
            continue
        if p["liquidity_usd"] < min_liquidity:
            continue          # below this, nothing is tradeable anyway
        reg[addr] = {
            "pool_address": addr,
            "name": p["name"],
            "created_at": p["created_at"],
            "first_seen": now,
            "liquidity_at_discovery": p["liquidity_usd"],
            "price_at_discovery": p["price_usd"],
        }
        added += 1

    save_registry(path, reg)
    print(f"[{now}] {network}: saw {len(pools)}, added {added} new, "
          f"registry {before} -> {len(reg)}")
    if added == 0 and before == 0:
        print("  (nothing recorded -- check --min-liquidity or the network id)")


# ---------------------------------------------------------------------------
# Measure
# ---------------------------------------------------------------------------


def barrier_from_entry(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                       entry_i: int, target: float, stop_pct: float,
                       hold_bars: int) -> tuple[str, int, float]:
    """One trade from entry_i. Loss checked before win (conservative on ties)."""
    entry = c[entry_i]
    up, dn = entry * target, entry * (1 - stop_pct)
    end = min(entry_i + hold_bars, len(c) - 1)
    for j in range(entry_i + 1, end + 1):
        if l[j] <= dn:
            return "loss", j - entry_i, (1 - stop_pct)
        if h[j] >= up:
            return "win", j - entry_i, target
    return "timeout", max(end - entry_i, 1), c[end] / entry


def measure(network: str, target: float, stop_pct: float, hold_bars: int,
            aggregate: int, max_pools: int, entry_delay_bars: int,
            capital: float) -> None:
    path = REGISTRY.format(network=network)
    reg = load_registry(path)
    if not reg:
        print(f"registry {path} is empty -- run --collect for a few days first")
        return

    pools = list(reg.values())[:max_pools]
    costs = CostModel()

    outcomes = {"win": 0, "loss": 0, "timeout": 0}
    net_rets: list[float] = []
    bars_held: list[int] = []
    skipped = 0

    print(f"measuring {len(pools)} pools | target={target:g}x stop=-{stop_pct:.0%} "
          f"hold={hold_bars} bars of {aggregate}m | entry {entry_delay_bars} bars after open\n")

    for i, p in enumerate(pools, 1):
        addr = p["pool_address"]
        try:
            rows = gf.fetch_ohlcv(network, addr, "minute", aggregate,
                                  max_bars=hold_bars + entry_delay_bars + 20)
        except Exception as e:
            print(f"  [{i}/{len(pools)}] {addr[:10]} fetch failed: {e}")
            skipped += 1
            continue

        if len(rows) < entry_delay_bars + 2:
            skipped += 1
            continue

        arr = np.array([[float(x) for x in r] for r in rows])
        o, hh, ll, cc = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
        if min(cc) <= 0:
            skipped += 1
            continue

        liq = float(p["liquidity_at_discovery"] or 0)
        if liq <= 0:
            # Dune-sourced registries carry the creation event but not pool
            # depth. Look it up rather than skipping the pool, otherwise the
            # survivorship-free sample gets silently thrown away.
            try:
                liq = gf.pool_details(network, addr)["liquidity_usd"]
            except Exception:
                liq = 0.0
        if liq <= 0:
            skipped += 1
            continue

        entry_i = min(entry_delay_bars, len(cc) - 2)
        outcome, bars, gross_mult = barrier_from_entry(
            o, hh, ll, cc, entry_i, target, stop_pct, hold_bars)

        pos, _ = costs.apply_buy(capital, liq)
        cash, _ = costs.apply_sell(pos * gross_mult, liq)
        net = cash / capital - 1.0

        outcomes[outcome] += 1
        net_rets.append(net)
        bars_held.append(bars)

        print(f"  [{i}/{len(pools)}] {p['name'][:24]:<24} {outcome:>7} "
              f"{bars:>3} bars  net {net:>+7.1%}  liq ${liq:>9,.0f}")

    n = len(net_rets)
    if n == 0:
        print("\nno measurable pools -- registry may be too fresh")
        return

    arr = np.array(net_rets)
    hit = outcomes["win"] / n
    breakeven = stop_pct / ((target - 1) + stop_pct)

    print("\n" + "=" * 64)
    print(f"POPULATION RESULT  ({n} pools, {skipped} skipped)")
    print("=" * 64)
    print(f"  reached {target:g}x         {outcomes['win']:>5d}  ({hit:.1%})")
    print(f"  stopped out           {outcomes['loss']:>5d}  ({outcomes['loss']/n:.1%})")
    print(f"  timed out             {outcomes['timeout']:>5d}  ({outcomes['timeout']/n:.1%})")
    print(f"  break-even hit rate needed   {breakeven:.1%}")
    print(f"  mean net return / trade      {arr.mean():>+.1%}")
    print(f"  median net return / trade    {np.median(arr):>+.1%}")
    print(f"  median bars held             {np.median(bars_held):.0f} "
          f"({np.median(bars_held)*aggregate:.0f} min)")
    print("=" * 64)
    if hit > breakeven and arr.mean() > 0:
        print("  POSITIVE expectancy on this sample.")
        print("  Check the sample size -- under ~200 pools this is noise.")
    else:
        print("  NEGATIVE expectancy. Adjusting the target will not fix a")
        print("  hit rate this far below break-even; the entry rule has to change.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--collect", action="store_true")
    p.add_argument("--measure", action="store_true")
    p.add_argument("--network", default="base")
    p.add_argument("--target", type=float, default=2.0)
    p.add_argument("--stop", type=float, default=0.35)
    p.add_argument("--hold-bars", type=int, default=8, help="8 x 15m = 2 hours")
    p.add_argument("--aggregate", type=int, default=15, help="candle size in minutes")
    p.add_argument("--entry-delay-bars", type=int, default=1,
                   help="bars to wait after pool open before entering")
    p.add_argument("--max-pools", type=int, default=100)
    p.add_argument("--min-liquidity", type=float, default=3_000)
    p.add_argument("--capital", type=float, default=100.0)
    a = p.parse_args()

    if a.collect:
        collect(a.network, a.min_liquidity)
    elif a.measure:
        measure(a.network, a.target, a.stop, a.hold_bars, a.aggregate,
                a.max_pools, a.entry_delay_bars, a.capital)
    else:
        p.error("pick --collect or --measure")


if __name__ == "__main__":
    main()
