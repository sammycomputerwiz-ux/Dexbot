"""
GeckoTerminal data fetcher
==========================
Pulls pool discovery + OHLCV from GeckoTerminal's free API and writes CSVs in
the exact format dex_backtester.py expects.

Free API, no key needed. Rate limit is 30 calls/min, so this throttles itself.

    python gecko_fetch.py --networks
    python gecko_fetch.py --network base --discover new --limit 20
    python gecko_fetch.py --network base --pool 0xPOOL --timeframe hour --out data/

IMPORTANT -- the liquidity column
---------------------------------
GeckoTerminal's OHLCV endpoint returns price and volume but NOT historical
liquidity. The backtester's slippage model needs per-bar pool depth. This
fetcher writes the pool's CURRENT reserve_in_usd into every row, which is an
approximation and biased optimistic: a pool that holds $200k today was probably
far thinner during the early bars you care about.

Use --liquidity-scale to stress-test that assumption. Running the same data at
1.0, 0.5, and 0.25 tells you whether a strategy has a real edge or is only
alive because you assumed deep pools. If it dies at 0.25, it will die live.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

# Free GeckoTerminal endpoint, or CoinGecko's paid /onchain endpoints if a key
# is set. Same underlying data; the paid path gives 300-500 calls/min instead of
# 30, and deeper history (6 months on Basic, back to 2021 on Analyst).
#
#   export COINGECKO_API_KEY=CG-xxxxxxxx
#
API_KEY = os.environ.get("COINGECKO_API_KEY", "").strip()

if API_KEY:
    BASE = "https://pro-api.coingecko.com/api/v3/onchain"
    HEADERS = {"Accept": "application/json", "x-cg-pro-api-key": API_KEY,
               "User-Agent": "dex-quant-bot/0.1"}
    MIN_INTERVAL = 0.25          # 300/min on Basic, leave headroom
else:
    BASE = "https://api.geckoterminal.com/api/v2"
    HEADERS = {"Accept": "application/json;version=20230302",
               "User-Agent": "dex-quant-bot/0.1"}
    MIN_INTERVAL = 2.1           # free tier is 30/min

_last_call = 0.0


def using_paid() -> bool:
    return bool(API_KEY)


def _get(path: str, params: dict | None = None, retries: int = 4) -> dict:
    """Rate-limited GET with backoff on 429/5xx."""
    global _last_call
    url = f"{BASE}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)

    for attempt in range(retries):
        wait = MIN_INTERVAL - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                _last_call = time.time()
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            _last_call = time.time()
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                backoff = 2 ** attempt * 3
                print(f"  HTTP {e.code}, retrying in {backoff}s")
                time.sleep(backoff)
                continue
            raise
        except urllib.error.URLError as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt * 3)
                continue
            raise RuntimeError(f"network error reaching GeckoTerminal: {e}") from e
    raise RuntimeError("exhausted retries")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def list_networks() -> list[dict]:
    out, page = [], 1
    while page <= 3:
        d = _get("/networks", {"page": page})
        rows = d.get("data", [])
        if not rows:
            break
        out.extend({"id": r["id"], "name": r["attributes"]["name"]} for r in rows)
        page += 1
    return out


def discover_pools(network: str, mode: str = "new", limit: int = 20) -> list[dict]:
    """
    mode: 'new' (newly created pools -- earliest signal an aggregator can give)
          'trending' (already moving)
    """
    path = f"/networks/{network}/{'new_pools' if mode == 'new' else 'trending_pools'}"
    d = _get(path, {"page": 1})
    pools = []
    for r in d.get("data", [])[:limit]:
        a = r["attributes"]
        pools.append({
            "pool_address": a.get("address"),
            "name": a.get("name"),
            "created_at": a.get("pool_created_at"),
            "liquidity_usd": _f(a.get("reserve_in_usd")),
            "volume_24h": _f((a.get("volume_usd") or {}).get("h24")),
            "price_usd": _f(a.get("base_token_price_usd")),
            "txns_24h": _txn_count(a),
        })
    return pools


def pool_details(network: str, pool: str) -> dict:
    d = _get(f"/networks/{network}/pools/{pool}")
    a = d["data"]["attributes"]
    return {
        "name": a.get("name"),
        "liquidity_usd": _f(a.get("reserve_in_usd")),
        "price_usd": _f(a.get("base_token_price_usd")),
        "created_at": a.get("pool_created_at"),
    }


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _txn_count(a: dict) -> int:
    t = (a.get("transactions") or {}).get("h24") or {}
    return int(t.get("buys", 0)) + int(t.get("sells", 0))


# ---------------------------------------------------------------------------
# OHLCV
# ---------------------------------------------------------------------------


def fetch_ohlcv(network: str, pool: str, timeframe: str = "hour", aggregate: int = 1,
                max_bars: int = 2000) -> list[list]:
    """
    Page backwards through history using before_timestamp.
    Returns rows ascending: [ts, open, high, low, close, volume_usd].

    Each call returns at most 1000 candles, newest first.
    """
    rows: list[list] = []
    before = None
    seen: set[int] = set()

    while len(rows) < max_bars:
        params = {"aggregate": aggregate, "limit": 1000, "currency": "usd"}
        if before:
            params["before_timestamp"] = before

        d = _get(f"/networks/{network}/pools/{pool}/ohlcv/{timeframe}", params)
        batch = (d.get("data", {}).get("attributes", {}) or {}).get("ohlcv_list", [])
        if not batch:
            break

        new = [r for r in batch if int(r[0]) not in seen]
        if not new:
            break
        for r in new:
            seen.add(int(r[0]))
        rows.extend(new)

        oldest = min(int(r[0]) for r in batch)
        if before is not None and oldest >= before:
            break          # no progress -- we've hit the start of history
        before = oldest
        print(f"  fetched {len(rows)} bars, oldest {time.strftime('%Y-%m-%d %H:%M', time.gmtime(oldest))}")

    rows.sort(key=lambda r: int(r[0]))
    return rows[:max_bars] if max_bars else rows


def write_csv(path: str, rows: list[list], liquidity_usd: float,
              liquidity_scale: float = 1.0) -> int:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    liq = liquidity_usd * liquidity_scale
    written = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "open", "high", "low", "close",
                    "volume_usd", "liquidity_usd"])
        for r in rows:
            ts, o, h, l, c, v = r[0], _f(r[1]), _f(r[2]), _f(r[3]), _f(r[4]), _f(r[5])
            if min(o, h, l, c) <= 0:
                continue                      # backtester rejects non-positive prices
            w.writerow([int(ts), o, h, l, c, v, liq])
            written += 1
    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="Fetch DEX data from GeckoTerminal")
    p.add_argument("--networks", action="store_true", help="list supported networks")
    p.add_argument("--network", default="base")
    p.add_argument("--discover", choices=["new", "trending"])
    p.add_argument("--pool", help="pool address to fetch OHLCV for")
    p.add_argument("--timeframe", default="hour", choices=["minute", "hour", "day"])
    p.add_argument("--aggregate", type=int, default=1)
    p.add_argument("--max-bars", type=int, default=2000)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--min-liquidity", type=float, default=10_000)
    p.add_argument("--liquidity-scale", type=float, default=1.0,
                   help="scale current liquidity when writing history (stress test: 0.5, 0.25)")
    p.add_argument("--out", default="data")
    p.add_argument("--fetch-all", action="store_true",
                   help="with --discover, also pull OHLCV for each pool found")
    args = p.parse_args()

    if args.networks:
        for n in list_networks():
            print(f"{n['id']:<24} {n['name']}")
        return

    if args.discover:
        pools = discover_pools(args.network, args.discover, args.limit)
        pools = [p_ for p_ in pools if p_["liquidity_usd"] >= args.min_liquidity]
        print(f"\n{len(pools)} pools on {args.network} ({args.discover}, "
              f"liquidity >= ${args.min_liquidity:,.0f})\n")
        for pl in pools:
            print(f"  {pl['pool_address']}  {pl['name'][:28]:<28} "
                  f"liq=${pl['liquidity_usd']:>12,.0f}  vol24=${pl['volume_24h']:>12,.0f}  "
                  f"tx24={pl['txns_24h']}")

        if args.fetch_all:
            for pl in pools:
                print(f"\nOHLCV {pl['name']}")
                rows = fetch_ohlcv(args.network, pl["pool_address"],
                                   args.timeframe, args.aggregate, args.max_bars)
                if not rows:
                    print("  no candles"); continue
                fn = os.path.join(args.out, f"{args.network}_{pl['pool_address'][:10]}.csv")
                n = write_csv(fn, rows, pl["liquidity_usd"], args.liquidity_scale)
                print(f"  wrote {n} bars -> {fn}")
        return

    if args.pool:
        info = pool_details(args.network, args.pool)
        print(f"{info['name']}  liquidity=${info['liquidity_usd']:,.0f}  "
              f"created={info['created_at']}")
        rows = fetch_ohlcv(args.network, args.pool, args.timeframe,
                           args.aggregate, args.max_bars)
        if not rows:
            print("no candles returned"); return
        fn = os.path.join(args.out, f"{args.network}_{args.pool[:10]}.csv")
        n = write_csv(fn, rows, info["liquidity_usd"], args.liquidity_scale)
        print(f"wrote {n} bars -> {fn}")
        print(f"\nliquidity_usd column = ${info['liquidity_usd'] * args.liquidity_scale:,.0f} "
              f"(current x {args.liquidity_scale}) -- APPROXIMATION, see module docstring")
        print(f"next: python dex_backtester.py --csv {fn}")
        return

    p.error("pick one: --networks, --discover, or --pool")


if __name__ == "__main__":
    main()
