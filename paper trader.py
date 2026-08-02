"""
Paper trader
============
Runs the full live loop against real market data, with simulated fills and no
wallet. This is the dress rehearsal: same discovery, same filters, same entry
and exit logic that live trading will use, minus the money.

What it is actually testing is not profitability -- a week of trades is far too
few for that. It is testing plumbing:
  * does discovery return tradeable pools at the rate you expected?
  * how many candidates does each filter reject, and why?
  * do positions exit when they are supposed to, or do they hang?
  * does the loop survive rate limits, missing candles, dead pools?

Every rejected candidate is logged with its reason. If a filter is rejecting
80% of pools, the hit rate you measure applies to a population you are mostly
not trading, and your effective sample is far smaller than the registry says.

    python paper_trader.py --network base --capital 400
    python paper_trader.py --network base --report      # summarise the log

State persists to paper_state_{network}.json, so it survives restarts.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import gecko_fetch as gf
from dex_backtester import CostModel

STATE_FILE = "paper_state_{network}.json"
TRADE_LOG = "paper_trades_{network}.jsonl"
REJECT_LOG = "paper_rejects_{network}.jsonl"


# ---------------------------------------------------------------------------


@dataclass
class Config:
    target: float = 2.5
    stop_pct: float = 0.35
    max_hold_min: int = 120
    max_position_frac_of_pool: float = 0.005   # never exceed 0.5% of liquidity
    max_position_usd: float = 50.0
    max_concurrent: int = 6
    min_liquidity: float = 15_000
    min_buys_h1: int = 15
    min_buy_sell_ratio: float = 1.1
    max_pool_age_min: int = 180                # only genuinely new pools
    poll_seconds: int = 60


@dataclass
class Position:
    pool: str
    name: str
    entry_time: str
    entry_price: float
    size_usd: float
    liquidity_at_entry: float
    target_price: float
    stop_price: float
    peak_price: float = 0.0
    bars_held: int = 0


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def evaluate_candidate(pool: dict, cfg: Config) -> tuple[bool, str]:
    """
    Returns (accept, reason). Reason is recorded even on accept, so the reject
    histogram in --report is complete.

    NOTE: this does NOT include honeypot/rug contract checks. Those need chain
    access via the RPC and must be added before any live run -- paper trading
    cannot simulate a sell that reverts.
    """
    if pool["liquidity_usd"] < cfg.min_liquidity:
        return False, f"liquidity<{cfg.min_liquidity:g}"

    age = pool.get("age_min")
    if age is not None and age > cfg.max_pool_age_min:
        return False, "too_old"

    buys, sells = pool.get("buys_h1", 0), pool.get("sells_h1", 0)
    if buys < cfg.min_buys_h1:
        return False, f"buys<{cfg.min_buys_h1}"
    if sells > 0 and (buys / sells) < cfg.min_buy_sell_ratio:
        return False, "buy_sell_ratio"

    if pool["price_usd"] <= 0:
        return False, "no_price"

    return True, "accepted"


def position_size(cfg: Config, liquidity: float, free_cash: float) -> float:
    return min(cfg.max_position_usd,
               liquidity * cfg.max_position_frac_of_pool,
               free_cash)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def load_state(network: str, capital: float) -> dict:
    path = STATE_FILE.format(network=network)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"cash": capital, "start_capital": capital, "positions": {},
            "closed": 0, "wins": 0, "losses": 0, "timeouts": 0,
            "started": datetime.now(timezone.utc).isoformat()}


def save_state(network: str, st: dict) -> None:
    with open(STATE_FILE.format(network=network), "w") as f:
        json.dump(st, f, indent=2)


def log_jsonl(path: str, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------
# Discovery with the extra fields the filters need
# ---------------------------------------------------------------------------


def fetch_candidates(network: str) -> list[dict]:
    d = gf._get(f"/networks/{network}/new_pools", {"page": 1})
    now = datetime.now(timezone.utc)
    out = []
    for r in d.get("data", []):
        a = r["attributes"]
        txns = (a.get("transactions") or {}).get("h1") or {}
        created = a.get("pool_created_at")
        age_min = None
        if created:
            try:
                dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
                age_min = (now - dt).total_seconds() / 60
            except ValueError:
                pass
        out.append({
            "pool_address": a.get("address"),
            "name": a.get("name") or "?",
            "liquidity_usd": gf._f(a.get("reserve_in_usd")),
            "price_usd": gf._f(a.get("base_token_price_usd")),
            "buys_h1": int(txns.get("buys", 0) or 0),
            "sells_h1": int(txns.get("sells", 0) or 0),
            "age_min": age_min,
        })
    return out


def current_price(network: str, pool: str) -> float:
    try:
        d = gf._get(f"/networks/{network}/pools/{pool}")
        return gf._f(d["data"]["attributes"].get("base_token_price_usd"))
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def run(network: str, cfg: Config, capital: float, max_minutes: int | None,
        once: bool = False) -> None:
    """
    once=True runs a single cycle and exits. That makes this schedulable --
    cron, GitHub Actions, any task runner -- instead of needing a machine that
    stays awake. State lives in JSON, so each invocation picks up where the
    last left off.
    """
    st = load_state(network, capital)
    costs = CostModel(gas_usd=0.05)
    tlog = TRADE_LOG.format(network=network)
    rlog = REJECT_LOG.format(network=network)
    started = time.time()

    print(f"paper trading {network} | capital ${st['cash']:.2f} | "
          f"target {cfg.target:g}x stop -{cfg.stop_pct:.0%} "
          f"max_hold {cfg.max_hold_min}m" + ("  [single cycle]" if once else ""))
    if not once:
        print("Ctrl-C to stop; state is saved every cycle.\n")

    while True:
        if max_minutes and (time.time() - started) / 60 > max_minutes:
            print("\nreached --max-minutes, stopping")
            break

        now = datetime.now(timezone.utc)

        # ---- manage open positions -------------------------------------
        for pool, praw in list(st["positions"].items()):
            p = Position(**praw)
            px = current_price(network, pool)
            if px <= 0:
                print(f"  {p.name[:20]:<20} price unavailable (pool may be dead)")
                continue

            p.peak_price = max(p.peak_price, px)
            held_min = (now - datetime.fromisoformat(p.entry_time)).total_seconds() / 60

            outcome = None
            if px <= p.stop_price:
                outcome = "loss"
            elif px >= p.target_price:
                outcome = "win"
            elif held_min >= cfg.max_hold_min:
                outcome = "timeout"

            if outcome:
                gross = p.size_usd * (px / p.entry_price)
                cash_out, cost = costs.apply_sell(gross, p.liquidity_at_entry)
                st["cash"] += cash_out
                st["closed"] += 1
                st[{"win": "wins", "loss": "losses", "timeout": "timeouts"}[outcome]] += 1
                net = cash_out / p.size_usd - 1.0
                log_jsonl(tlog, {**asdict(p), "exit_time": now.isoformat(),
                                 "exit_price": px, "outcome": outcome,
                                 "held_min": round(held_min, 1),
                                 "cash_out": round(cash_out, 2),
                                 "net_return": round(net, 4)})
                del st["positions"][pool]
                print(f"  CLOSE {p.name[:20]:<20} {outcome:>7} "
                      f"{held_min:>5.0f}m  net {net:>+7.1%}  cash ${st['cash']:.2f}")
            else:
                p.bars_held += 1
                st["positions"][pool] = asdict(p)

        # ---- look for new entries --------------------------------------
        if len(st["positions"]) < cfg.max_concurrent:
            try:
                candidates = fetch_candidates(network)
            except Exception as e:
                print(f"  discovery failed: {e}")
                candidates = []

            reasons = Counter()
            for cand in candidates:
                addr = cand["pool_address"]
                if not addr or addr in st["positions"]:
                    continue
                ok, reason = evaluate_candidate(cand, cfg)
                reasons[reason] += 1
                if not ok:
                    log_jsonl(rlog, {"time": now.isoformat(), "pool": addr,
                                     "name": cand["name"], "reason": reason,
                                     "liquidity": cand["liquidity_usd"],
                                     "buys_h1": cand["buys_h1"]})
                    continue

                size = position_size(cfg, cand["liquidity_usd"], st["cash"])
                if size < 5.0:
                    continue

                pos_usd, cost = costs.apply_buy(size, cand["liquidity_usd"])
                if pos_usd <= 0:
                    continue
                st["cash"] -= size
                px = cand["price_usd"]
                st["positions"][addr] = asdict(Position(
                    pool=addr, name=cand["name"], entry_time=now.isoformat(),
                    entry_price=px, size_usd=pos_usd,
                    liquidity_at_entry=cand["liquidity_usd"],
                    target_price=px * cfg.target,
                    stop_price=px * (1 - cfg.stop_pct), peak_price=px))
                print(f"  OPEN  {cand['name'][:20]:<20} ${pos_usd:>6.2f}  "
                      f"liq ${cand['liquidity_usd']:>9,.0f}  "
                      f"buys/sells {cand['buys_h1']}/{cand['sells_h1']}")

                if len(st["positions"]) >= cfg.max_concurrent:
                    break

            if reasons:
                summary = "  ".join(f"{k}={v}" for k, v in reasons.most_common(5))
                print(f"  scanned {len(candidates)}: {summary}")

        equity = st["cash"] + sum(p["size_usd"] for p in st["positions"].values())
        print(f"  [{now:%H:%M}] open={len(st['positions'])} closed={st['closed']} "
              f"W/L/T={st['wins']}/{st['losses']}/{st['timeouts']} "
              f"equity~${equity:.2f}")
        save_state(network, st)
        if once:
            break
        time.sleep(cfg.poll_seconds)


# ---------------------------------------------------------------------------


def report(network: str) -> None:
    tlog, rlog = TRADE_LOG.format(network=network), REJECT_LOG.format(network=network)

    trades = []
    if os.path.exists(tlog):
        with open(tlog) as f:
            trades = [json.loads(l) for l in f if l.strip()]

    rejects = Counter()
    n_rej = 0
    if os.path.exists(rlog):
        with open(rlog) as f:
            for l in f:
                if l.strip():
                    rejects[json.loads(l)["reason"]] += 1
                    n_rej += 1

    print(f"\nPAPER RESULTS -- {network}")
    print("=" * 56)
    if not trades:
        print("no closed trades yet")
    else:
        wins = [t for t in trades if t["outcome"] == "win"]
        losses = [t for t in trades if t["outcome"] == "loss"]
        touts = [t for t in trades if t["outcome"] == "timeout"]
        rets = [t["net_return"] for t in trades]
        n = len(trades)
        print(f"  trades              {n:>8d}")
        print(f"  wins/losses/timeout {len(wins):>3d}/{len(losses)}/{len(touts)}")
        print(f"  hit rate            {len(wins)/n:>8.1%}")
        print(f"  mean net return     {sum(rets)/n:>+8.1%}")
        print(f"  median hold (min)   {sorted(t['held_min'] for t in trades)[n//2]:>8.0f}")
        print(f"\n  NOTE: {n} trades is far too few to judge edge. This number is")
        print(f"  here to confirm the loop works, not to justify going live.")

    print(f"\n  REJECTS ({n_rej} total)")
    for reason, cnt in rejects.most_common():
        pct = cnt / n_rej if n_rej else 0
        print(f"    {reason:<24} {cnt:>6d}  {pct:>6.1%}")
    if n_rej:
        accept_rate = len(trades) / (n_rej + len(trades))
        print(f"\n  acceptance rate {accept_rate:.1%} -- if this is very low, the")
        print(f"  population you measured is not the population you are trading.")
    print("=" * 56)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--network", default="base")
    p.add_argument("--capital", type=float, default=400.0)
    p.add_argument("--target", type=float, default=2.5)
    p.add_argument("--stop", type=float, default=0.35)
    p.add_argument("--max-hold-min", type=int, default=120)
    p.add_argument("--max-position", type=float, default=50.0)
    p.add_argument("--max-concurrent", type=int, default=6)
    p.add_argument("--min-liquidity", type=float, default=15_000)
    p.add_argument("--poll-seconds", type=int, default=60)
    p.add_argument("--max-minutes", type=int)
    p.add_argument("--once", action="store_true",
                   help="run one cycle and exit (for cron / GitHub Actions)")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()

    if a.report:
        report(a.network)
        return

    cfg = Config(target=a.target, stop_pct=a.stop, max_hold_min=a.max_hold_min,
                 max_position_usd=a.max_position, max_concurrent=a.max_concurrent,
                 min_liquidity=a.min_liquidity, poll_seconds=a.poll_seconds)
    try:
        run(a.network, cfg, a.capital, a.max_minutes, once=a.once)
    except KeyboardInterrupt:
        print("\nstopped -- state saved, run --report for a summary")


if __name__ == "__main__":
    main()
