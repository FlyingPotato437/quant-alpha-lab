#!/usr/bin/env python3
"""Kalshi `series_lip` Mercenary Liquidity-Reward Quoter & Live Paper-Trading Simulator.

Strategy (Path #4 — 100% US-legal, CFTC-regulated Kalshi):
1. Selects top under-contested `series_lip` markets from `scan_kalshi_lip_and_rules.py`
   (high weekly reward pool / low competing book score / wide spread / >= 3 DTE).
2. Quotes two-sided passive limit orders sized to maximize Kalshi's exponential
   `discount_factor^(distance_from_ref)` snapshot scoring formula while preserving a
   protective half-spread buffer.
3. Applies Avellaneda-Stoikov inventory skewing so directional exposure mean-reverts to 0.
4. Enforces strict anti-toxicity kill-switches:
   - Mid-jump volatility freeze (pulls quotes for 30m if mid moves >= 4c in 2m)
   - Hard per-market inventory cap & global daily drawdown circuit breaker
   - Auto-pull before expiration (`min_dte_hours`)

Usage:
  # Run live real-time paper-trading simulator against live Kalshi orderbooks (no API key needed):
  python3 kalshi_lip_quoter.py --mode paper --capital 25000 --max-markets 15 --cycles 20 --interval 15

  # Live execution skeleton (requires KALSHI_API_KEY_ID & KALSHI_PRIVATE_KEY_PATH env vars + --confirm-live):
  python3 kalshi_lip_quoter.py --mode live --capital 10000 --max-markets 10 --confirm-live
"""
import argparse
import base64
import json
import math
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
BASE = "https://api.elections.kalshi.com/trade-api/v2"
HEADERS = {"User-Agent": "Mozilla/5.0"}


@dataclass
class QuoteState:
    ticker: str
    pool_wk: float
    target_sz: float
    discount_factor: float
    alloc_usd: float
    # Inventory in YES contracts (+ = long YES, - = short YES / long NO)
    inv_yes: float = 0.0
    avg_cost_yes: float = 0.0
    realized_pnl: float = 0.0
    est_reward_usd: float = 0.0
    # Active resting quotes (price in dollars, qty in contracts)
    bid_y: Optional[float] = None
    bid_y_qty: int = 0
    bid_n: Optional[float] = None  # buying NO at bid_n == selling YES at (1 - bid_n)
    bid_n_qty: int = 0
    last_mid: Optional[float] = None
    mid_history: List[Tuple[float, float]] = field(default_factory=list)
    cooldown_until: float = 0.0
    fills: int = 0
    snapshots: int = 0
    cum_share: float = 0.0


class KalshiClient:
    """Rate-limited Kalshi REST v2 client supporting public paper feeds and RSA-PSS live signing."""

    def __init__(self, live: bool = False):
        self.live = live
        self.last_req = 0.0
        self.key_id = os.environ.get("KALSHI_API_KEY_ID", "")
        self.key_path = os.environ.get("KALSHI_PRIVATE_KEY_PATH", "")
        self._priv_key = None
        if live:
            if not self.key_id or not self.key_path:
                raise RuntimeError("Live mode requires KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH env vars.")
            try:
                from cryptography.hazmat.primitives import serialization
                with open(self.key_path, "rb") as f:
                    self._priv_key = serialization.load_pem_private_key(f.read(), password=None)
            except ImportError as e:
                raise RuntimeError("Install `cryptography` (`pip install cryptography`) for live RSA-PSS signing.") from e

    def _sign_headers(self, method: str, path: str) -> Dict[str, str]:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding
        ts_ms = str(int(time.time() * 1000))
        msg = (ts_ms + method.upper() + "/trade-api/v2" + path.split("?")[0]).encode()
        sig = self._priv_key.sign(
            msg,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
            hashes.SHA256(),
        )
        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-TIMESTAMP": ts_ms,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
        }

    def request(self, method: str, path: str, params: dict = None, body: dict = None) -> dict:
        url = BASE + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        wait = 1.05 - (time.time() - self.last_req)
        if wait > 0:
            time.sleep(wait)
        self.last_req = time.time()
        headers = dict(HEADERS)
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        if self.live:
            headers.update(self._sign_headers(method, path))
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    def get_orderbook(self, ticker: str) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
        ob = self.request("GET", f"/markets/{ticker}/orderbook")
        ofp = ob.get("orderbook_fp") or {}
        yb = [(float(px), float(q)) for px, q in (ofp.get("yes_dollars") or []) if float(q) > 0]
        nb = [(float(px), float(q)) for px, q in (ofp.get("no_dollars") or []) if float(q) > 0]
        return yb, nb


def lip_score(levels: List[Tuple[float, float]], ref_px: float, df: float) -> float:
    sc = 0.0
    for px, qty in levels:
        dist_c = max(0.0, round(abs(ref_px - px) * 100.0))
        if dist_c <= 15:
            sc += qty * (df ** dist_c)
    return sc


def compute_optimal_quotes(
    st: QuoteState,
    yes_bids: List[Tuple[float, float]],
    no_bids: List[Tuple[float, float]],
    now: float,
    min_half_spread_c: float = 2.0,
    jump_kill_c: float = 4.0,
    skew_cents_per_max_inv: float = 3.0,
) -> Tuple[Optional[float], int, Optional[float], int, float, float]:
    """Compute Avellaneda-Stoikov inventory-skewed quotes optimized for Kalshi LIP snapshot score."""
    best_yb = max((px for px, _ in yes_bids), default=0.0)
    best_nb = max((px for px, _ in no_bids), default=0.0)
    best_ya = (1.0 - best_nb) if best_nb > 0 else 1.0
    if best_yb <= 0.02 or best_ya >= 0.98 or best_ya <= best_yb:
        return None, 0, None, 0, 0.5, 0.0

    mid = 0.5 * (best_yb + best_ya)
    spread_c = (best_ya - best_yb) * 100.0

    # Volatility / news-jump kill switch: pull quotes for 30m if mid moved >= jump_kill_c in last 3 minutes!
    st.mid_history.append((now, mid))
    st.mid_history = [(t, m) for t, m in st.mid_history if now - t <= 180.0]
    if len(st.mid_history) >= 2:
        m_min = min(m for _, m in st.mid_history)
        m_max = max(m for _, m in st.mid_history)
        if (m_max - m_min) * 100.0 >= jump_kill_c:
            st.cooldown_until = now + 1800.0
            return None, 0, None, 0, mid, 0.0

    if now < st.cooldown_until:
        return None, 0, None, 0, mid, 0.0

    # Inventory skew (normalized to [-1, +1] against max allowed inventory per market)
    max_inv_cts = max(50.0, (st.alloc_usd * 0.50) / max(mid, 1.0 - mid))
    inv_frac = max(-1.0, min(1.0, st.inv_yes / max_inv_cts))
    # If long YES (inv_frac > 0), lower reservation price -> bid lower on YES, bid higher on NO (sell YES aggressively)
    res_px = mid - (inv_frac * skew_cents_per_max_inv) / 100.0

    # Mercenary LIP spread placement:
    # Step 1c inside existing BBO when spread >= 5c (huge exponential score multiplier over existing book!),
    # otherwise sit at/behind BBO keeping at least `min_half_spread_c` from reservation price.
    half_s = max(min_half_spread_c / 100.0, min(0.04, 0.35 * (best_ya - best_yb)))
    q_yb = round(min(best_ya - 0.01, max(0.02, res_px - half_s)), 2)
    q_ya = round(max(best_yb + 0.01, min(0.98, res_px + half_s)), 2)
    if q_yb >= q_ya:
        q_yb = round(max(0.02, best_yb), 2)
        q_ya = round(min(0.98, best_ya), 2)
    q_nb = round(1.0 - q_ya, 2)

    # Size each side within alloc_usd and Kalshi target_sz; zero out side if inventory cap hit
    qty_y = 0 if inv_frac >= 0.95 else int(min(st.target_sz, (st.alloc_usd * 0.5) / max(0.05, q_yb)))
    qty_n = 0 if inv_frac <= -0.95 else int(min(st.target_sz, (st.alloc_usd * 0.5) / max(0.05, q_nb)))

    # Compute exact live LIP snapshot score share
    ex_sc = lip_score(yes_bids, mid, st.discount_factor) + lip_score(no_bids, 1.0 - mid, st.discount_factor)
    my_sc = 0.0
    if qty_y > 0:
        my_sc += qty_y * (st.discount_factor ** max(0.0, round(abs(mid - q_yb) * 100.0)))
    if qty_n > 0:
        my_sc += qty_n * (st.discount_factor ** max(0.0, round(abs((1.0 - mid) - q_nb) * 100.0)))
    share = my_sc / (ex_sc + my_sc) if (ex_sc + my_sc) > 0 else 0.0
    return q_yb, qty_y, q_nb, qty_n, mid, share


def simulate_paper_fills(st: QuoteState, yes_bids: List[Tuple[float, float]], no_bids: List[Tuple[float, float]]):
    """Conservative fill model: if best opposing ask crosses THROUGH our resting quote, simulate partial adverse fill."""
    best_yb = max((px for px, _ in yes_bids), default=0.0)
    best_nb = max((px for px, _ in no_bids), default=0.0)
    best_ya = (1.0 - best_nb) if best_nb > 0 else 1.0

    # If live YES ask <= our resting YES bid -> someone swept through our YES bid!
    if st.bid_y is not None and st.bid_y_qty > 0 and best_ya <= st.bid_y:
        fill_q = max(1, int(st.bid_y_qty * 0.25))
        # Update inventory & realized PnL (simplified FIFO/avg cost)
        if st.inv_yes < 0:
            close_q = min(fill_q, -st.inv_yes)
            st.realized_pnl += close_q * (st.avg_cost_yes - st.bid_y)
            st.inv_yes += close_q
            rem = fill_q - close_q
            if rem > 0:
                st.inv_yes += rem
                st.avg_cost_yes = st.bid_y
        else:
            tot = st.inv_yes + fill_q
            st.avg_cost_yes = (st.inv_yes * st.avg_cost_yes + fill_q * st.bid_y) / max(1e-9, tot)
            st.inv_yes = tot
        st.fills += 1

    # If live NO ask (= 1 - best_yb) <= our resting NO bid -> someone bought YES through our offer!
    best_na = (1.0 - best_yb) if best_yb > 0 else 1.0
    if st.bid_n is not None and st.bid_n_qty > 0 and best_na <= st.bid_n:
        fill_q = max(1, int(st.bid_n_qty * 0.25))
        sell_yes_px = 1.0 - st.bid_n
        if st.inv_yes > 0:
            close_q = min(fill_q, st.inv_yes)
            st.realized_pnl += close_q * (sell_yes_px - st.avg_cost_yes)
            st.inv_yes -= close_q
            rem = fill_q - close_q
            if rem > 0:
                st.inv_yes -= rem
                st.avg_cost_yes = sell_yes_px
        else:
            tot = -st.inv_yes + fill_q
            st.avg_cost_yes = (-st.inv_yes * st.avg_cost_yes + fill_q * sell_yes_px) / max(1e-9, tot)
            st.inv_yes = -tot
        st.fills += 1


def select_markets(capital: float, max_markets: int, min_spread_c: float, min_dte: float, max_vol_24h: float) -> List[QuoteState]:
    scan_path = os.path.join(DATA_DIR, "results_kalshi_lip_live_scan.json")
    if not os.path.exists(scan_path):
        raise FileNotFoundError(f"Run `python3 scan_kalshi_lip_and_rules.py` first to generate {scan_path}")
    with open(scan_path) as f:
        scan = json.load(f)

    cands = [
        r for r in scan.get("ranked_top40", [])
        if 8.0 <= r["mid_c"] <= 92.0
        and r["spread_c"] >= min_spread_c
        and r["days_left"] >= min_dte
        and r["vol_24h"] <= max_vol_24h
    ]
    cands.sort(key=lambda x: -x["apy_1c_pct"])
    chosen = cands[:max_markets]
    if not chosen:
        chosen = [r for r in scan.get("ranked_top40", []) if r["days_left"] >= min_dte][:max_markets]

    alloc = capital / max(1, len(chosen))
    return [
        QuoteState(
            ticker=r["ticker"],
            pool_wk=r["pool_wk"],
            target_sz=r["target_sz"],
            discount_factor=0.50,
            alloc_usd=min(alloc, 2000.0),
        )
        for r in chosen
    ]


def main():
    ap = argparse.ArgumentParser(description="Kalshi `series_lip` Mercenary Liquidity-Reward Quoter")
    ap.add_argument("--mode", choices=["paper", "live"], default="paper")
    ap.add_argument("--capital", type=float, default=25000.0)
    ap.add_argument("--max-markets", type=int, default=10)
    ap.add_argument("--min-spread-c", type=float, default=2.0)
    ap.add_argument("--min-dte", type=float, default=3.0)
    ap.add_argument("--max-vol-24h", type=float, default=2500.0, help="Skip hyper-active markets to limit toxic flow")
    ap.add_argument("--cycles", type=int, default=3, help="Number of live orderbook poll cycles (0 = infinite)")
    ap.add_argument("--interval", type=float, default=5.0, help="Seconds between full book cycles")
    ap.add_argument("--confirm-live", action="store_true", help="Required safety flag for --mode live")
    args = ap.parse_args()

    if args.mode == "live" and not args.confirm_live:
        raise SystemExit("Refusing live execution without explicit --confirm-live flag.")

    states = select_markets(args.capital, args.max_markets, args.min_spread_c, args.min_dte, args.max_vol_24h)
    client = KalshiClient(live=(args.mode == "live"))
    print(f"=== KALSHI `series_lip` QUOTER [{args.mode.upper()}] | Capital=${args.capital:,.0f} | Markets={len(states)} ===", flush=True)
    for st in states:
        print(f"  Selected: {st.ticker:32s} | Pool=${st.pool_wk:5.0f}/wk | Alloc=${st.alloc_usd:,.0f}", flush=True)

    cycle = 0
    start_t = time.time()
    while args.cycles == 0 or cycle < args.cycles:
        cycle += 1
        t0 = time.time()
        tot_wk_rate = 0.0
        tot_mtm = 0.0
        for st in states:
            try:
                yb, nb = client.get_orderbook(st.ticker)
            except Exception as e:
                print(f"  [warn] {st.ticker}: {e}", flush=True)
                continue
            now = time.time()
            # 1) Check if previous cycle's resting quotes got crossed in paper mode
            if args.mode == "paper" and st.snapshots > 0:
                simulate_paper_fills(st, yb, nb)
            # 2) Recompute inventory-skewed LIP-optimal quotes
            q_yb, qty_y, q_nb, qty_n, mid, share = compute_optimal_quotes(st, yb, nb, now)
            st.bid_y, st.bid_y_qty, st.bid_n, st.bid_n_qty, st.last_mid = q_yb, qty_y, q_nb, qty_n, mid
            st.snapshots += 1
            st.cum_share += share
            # Accrue pro-rata reward for the elapsed seconds of this cycle
            wk_sec = 7.0 * 86400.0
            st.est_reward_usd += st.pool_wk * share * (max(args.interval, time.time() - t0) / wk_sec)
            tot_wk_rate += st.pool_wk * (st.cum_share / st.snapshots)
            # MTM PnL
            unr = st.inv_yes * (mid - st.avg_cost_yes) if st.inv_yes != 0 else 0.0
            tot_mtm += st.realized_pnl + unr

        tot_cap = sum(st.alloc_usd for st in states)
        ann_usd = tot_wk_rate * 52.0
        ann_apy = 100.0 * ann_usd / max(1.0, tot_cap)
        print(
            f"[Cycle {cycle:3d}] ActiveCap=${tot_cap:,.0f} | LiveRewardRunRate=${tot_wk_rate:,.2f}/wk "
            f"(${ann_usd:,.0f}/yr = {ann_apy:.1f}% Gross APY) | PaperTradeMTM=${tot_mtm:+.2f} | "
            f"Fills={sum(s.fills for s in states)}",
            flush=True,
        )
        # Global daily drawdown circuit breaker (-2% of capital)
        if tot_mtm < -0.02 * args.capital:
            print("CIRCUIT BREAKER TRIGGERED: Daily MTM loss exceeded -2.0%. Pulling all quotes!", flush=True)
            break
        if args.cycles == 0 or cycle < args.cycles:
            rem = args.interval - (time.time() - t0)
            if rem > 0:
                time.sleep(rem)

    # Save paper run summary
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "cycles": cycle,
        "elapsed_s": round(time.time() - start_t, 1),
        "capital_deployed": round(sum(s.alloc_usd for s in states), 2),
        "live_weekly_reward_rate_usd": round(sum(s.pool_wk * (s.cum_share / max(1, s.snapshots)) for s in states), 2),
        "annualized_gross_apy_pct": round(
            100.0 * 52.0 * sum(s.pool_wk * (s.cum_share / max(1, s.snapshots)) for s in states)
            / max(1.0, sum(s.alloc_usd for s in states)), 1
        ),
        "markets": [
            {
                "ticker": s.ticker, "pool_wk": s.pool_wk, "alloc_usd": s.alloc_usd,
                "avg_share_pct": round(100.0 * s.cum_share / max(1, s.snapshots), 2),
                "est_wk_usd": round(s.pool_wk * s.cum_share / max(1, s.snapshots), 2),
                "bid_y": s.bid_y, "bid_n": s.bid_n, "inv_yes": s.inv_yes, "fills": s.fills,
            }
            for s in states
        ],
    }
    out_p = os.path.join(DATA_DIR, "results_kalshi_lip_paper_sim.json")
    with open(out_p, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved live paper-quoting telemetry -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
