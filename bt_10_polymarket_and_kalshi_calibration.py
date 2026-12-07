#!/usr/bin/env python3
"""Iteration 2B: REAL Polymarket Empirical Backtest (Resolved Markets Calibration + Late-Bonding + Live NegRisk Arb Scanner).
Pulls hundreds of real closed Polymarket markets + CLOB `prices-history` (24h & 72h prior to close)
and scans live active multi-outcome NegRisk events for real sum-to-1 / arbitrage violations.
"""
import json
import math
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np

from bt_common import evaluate_trades, norm_cdf, print_table

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}


def get_json(url, pause=0.08):
    for a in range(4):
        time.sleep(pause)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=15) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except Exception:
            if a == 3:
                raise
            time.sleep(0.8 * (a + 1))


def main():
    print("=== 1. Fetching 350+ High-Volume Resolved Polymarket Markets + CLOB Price History ===", flush=True)
    markets = []
    seen_ids = set()
    for offset in range(0, 1200, 100):
        url = (
            f"https://gamma-api.polymarket.com/markets?closed=true&limit=100&offset={offset}"
            f"&volume_num_min=100000&end_date_min=2026-07-01T00:00:00Z&order=closedTime&ascending=false"
        )
        try:
            batch = get_json(url, pause=0.10)
        except Exception as e:
            print(f"  gamma err offset {offset}: {e}")
            break
        if not batch:
            break
        for m in batch:
            mid = m.get("id")
            if mid in seen_ids:
                continue
            seen_ids.add(mid)
            vol = float(m.get("volumeNum") or m.get("volume") or 0)
            if vol < 100000:
                continue
            try:
                outcomes = json.loads(m.get("outcomes", "[]")) if isinstance(m.get("outcomes"), str) else m.get("outcomes", [])
                opx = json.loads(m.get("outcomePrices", "[]")) if isinstance(m.get("outcomePrices"), str) else m.get("outcomePrices", [])
                tids = json.loads(m.get("clobTokenIds", "[]")) if isinstance(m.get("clobTokenIds"), str) else m.get("clobTokenIds", [])
            except Exception:
                continue
            if len(outcomes) != 2 or len(opx) != 2 or len(tids) != 2:
                continue
            p0, p1 = float(opx[0]), float(opx[1])
            if not ((p0 > 0.99 and p1 < 0.01) or (p1 > 0.99 and p0 < 0.01)):
                continue
            res_yes = p0 > 0.99
            ct = m.get("closedTime") or m.get("endDate") or ""
            if len(ct) < 10:
                continue
            # Also track if outcome is strictly Yes/No vs sports matchup (Team A vs Team B)
            is_yes_no = (outcomes[0].strip().lower() == "yes" and outcomes[1].strip().lower() == "no")
            markets.append({
                "id": mid, "slug": m.get("slug", ""), "question": m.get("question", ""),
                "closed_day": ct[:10], "closed_time": ct, "volume": vol,
                "yes_token": tids[0], "result_yes": res_yes, "is_yes_no": is_yes_no,
                "neg_risk": bool(m.get("negRisk")),
            })
        if len(markets) >= 360:
            break

    print(f"Collected {len(markets)} cleanly resolved Polymarket markets (vol >= $100k)", flush=True)

    # Fetch real historical CLOB prices-history for up to 340 markets
    enriched = []
    for m in markets[:340]:
        try:
            hist = get_json(
                f"https://clob.polymarket.com/prices-history?market={m['yes_token']}&interval=max&fidelity=60",
                pause=0.05,
            ).get("history", [])
        except Exception:
            continue
        if len(hist) < 20:
            continue
        # Anti-UMA-lookahead: find t_lock = first timestamp after which price stays permanently locked >=0.985 or <=0.015
        t_end = hist[-1]["t"]
        t_lock = t_end
        for idx in range(len(hist) - 1, -1, -1):
            px = float(hist[idx]["p"])
            if 0.015 < px < 0.985:
                t_lock = hist[min(idx + 1, len(hist) - 1)]["t"]
                break

        def price_at(t_target):
            best = None
            for pt in hist:
                if pt["t"] <= t_target:
                    best = float(pt["p"])
                else:
                    break
            return best

        # Pre-event causal snapshots (strictly BEFORE outcome lock!)
        p_pre72 = price_at(t_lock - 72 * 3600)
        p_pre24 = price_at(t_lock - 24 * 3600)
        p_pre12 = price_at(t_lock - 12 * 3600)
        # Raw late-stage snapshot (T-12h before final close, may include post-event bonding!)
        p_raw12 = price_at(t_end - 12 * 3600)
        if p_pre24 is None:
            continue
        m["p_pre72"] = p_pre72
        m["p_pre24"] = p_pre24
        m["p_pre12"] = p_pre12
        m["p_raw12"] = p_raw12
        m["span_h"] = round((t_lock - hist[0]["t"]) / 3600.0, 1)
        enriched.append(m)

    enriched.sort(key=lambda x: x["closed_time"])
    split = int(len(enriched) * 0.60)
    tr_m, oos_m = enriched[:split], enriched[split:]
    print(f"Enriched with pre-lock CLOB history: {len(enriched)} markets (Train={len(tr_m)}, OOS={len(oos_m)})", flush=True)
    if tr_m and oos_m:
        print(f"  Train span: {tr_m[0]['closed_day']}..{tr_m[-1]['closed_day']} | OOS span: {oos_m[0]['closed_day']}..{oos_m[-1]['closed_day']}", flush=True)

    # 1A. Calibration on STRICT Yes/No markets (excludes arbitrary Team A / Team B ordering!)
    print("\n=== POLYMARKET PRE-LOCK CALIBRATION (T-24h BEFORE LOCK, STRICT YES/NO MARKETS ONLY) ===")
    print(f"{'Price Bucket':14s} | {'Tr N':>5s} {'TrWin%':>7s} {'Tr NO-EV':>9s} | {'OOS N':>5s} {'OOSWin%':>8s} {'OOS YES-EV':>10s} {'OOS NO-EV':>10s}")
    print("-" * 86)
    tr_yn = [m for m in tr_m if m["is_yes_no"]]
    oos_yn = [m for m in oos_m if m["is_yes_no"]]
    calib_rows = []
    for lo, hi in [(0.01, 0.10), (0.10, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 0.90), (0.90, 0.985)]:
        def bstat(mlist):
            sub = [m for m in mlist if lo <= m["p_pre24"] < hi]
            if not sub: return 0, 0.0, 0.0, 0.0
            wy = np.array([1.0 if m["result_yes"] else 0.0 for m in sub])
            py = np.array([m["p_pre24"] for m in sub])
            return len(sub), 100.0 * wy.mean(), 100.0 * (wy - py).mean(), 100.0 * ((1.0 - wy) - (1.0 - py)).mean()
        tn, tw, _, tnev = bstat(tr_yn)
        on, ow, oyev, onev = bstat(oos_yn)
        calib_rows.append({"bucket": f"[{lo:.2f},{hi:.2f})", "tr_n": tn, "tr_win": round(tw, 2), "tr_no_ev_c": round(tnev, 2),
                           "oos_n": on, "oos_win": round(ow, 2), "oos_yes_ev_c": round(oyev, 2), "oos_no_ev_c": round(onev, 2)})
        print(f"[{lo:4.2f}, {hi:4.2f})   | {tn:5d} {tw:6.2f}% {tnev:+8.2f}c | {on:5d} {ow:7.2f}% {oyev:+9.2f}c {onev:+9.2f}c")

    # 1B. Symmetric Favorite-Longshot Calibration across ALL binary markets (both Yes/No AND sports: min(p, 1-p)!)
    print("\n=== POLYMARKET SYMMETRIC FAVORITE vs LONGSHOT (ALL MARKETS, T-24h BEFORE LOCK) ===")
    print(f"{'Side Price':14s} | {'Tr N':>5s} {'TrWin%':>7s} {'Tr EV':>9s} | {'OOS N':>5s} {'OOSWin%':>8s} {'OOS EV':>10s}")
    print("-" * 74)
    for lo, hi in [(0.01, 0.10), (0.10, 0.20), (0.20, 0.35), (0.65, 0.80), (0.80, 0.90), (0.90, 0.985)]:
        def sym_stat(mlist):
            ps, ws = [], []
            for m in mlist:
                p = m["p_pre24"]
                w = 1.0 if m["result_yes"] else 0.0
                if lo <= p < hi:
                    ps.append(p); ws.append(w)
                if lo <= (1.0 - p) < hi:
                    ps.append(1.0 - p); ws.append(1.0 - w)
            if not ps: return 0, 0.0, 0.0
            pa, wa = np.array(ps), np.array(ws)
            return len(ps), 100.0 * wa.mean(), 100.0 * (wa - pa).mean()
        tn, tw, tev = sym_stat(tr_m)
        on, ow, oev = sym_stat(oos_m)
        print(f"[{lo:4.2f}, {hi:4.2f})   | {tn:5d} {tw:6.2f}% {tev:+8.2f}c | {on:5d} {ow:7.2f}% {oev:+9.2f}c")

    # Backtest Polymarket Strategies (Train & OOS, 0.5c and 1.0c conservative spread/slippage!)
    def run_pm(mlist, key_p, mode, lo, hi, slip=0.005, stake=100.0, yes_no_only=True):
        trades = []
        for m in mlist:
            if yes_no_only and not m["is_yes_no"]:
                continue
            p = m.get(key_p)
            if p is None:
                continue
            if mode == "fade_yes":
                if not (lo <= p < hi): continue
                entry = min(0.995, (1.0 - p) + slip)
                won = not m["result_yes"]
            elif mode == "buy_fav":
                # Buy whichever side (YES or NO) is priced in [lo, hi)
                if lo <= p < hi:
                    entry = min(0.995, p + slip)
                    won = m["result_yes"]
                elif lo <= (1.0 - p) < hi:
                    entry = min(0.995, (1.0 - p) + slip)
                    won = not m["result_yes"]
                else:
                    continue
            else:
                if not (lo <= p < hi): continue
                entry = min(0.995, p + slip)
                won = m["result_yes"]
            n_c = stake / entry
            trades.append({"day": m["closed_day"], "cost": stake, "pnl": n_c * ((1.0 if won else 0.0) - entry)})
        return trades

    results = [
        evaluate_trades(run_pm(oos_m, "p_pre24", "fade_yes", 0.01, 0.15, slip=0.005, yes_no_only=True), "PM1a: Pre-Lock T-24h Fade YES <15c (0.5c slip)"),
        evaluate_trades(run_pm(oos_m, "p_pre24", "fade_yes", 0.01, 0.25, slip=0.005, yes_no_only=True), "PM1b: Pre-Lock T-24h Fade YES <25c (0.5c slip)"),
        evaluate_trades(run_pm(oos_m, "p_pre72", "fade_yes", 0.01, 0.20, slip=0.005, yes_no_only=True), "PM1c: Pre-Lock T-72h Fade YES <20c (0.5c slip)"),
        evaluate_trades(run_pm(oos_m, "p_pre24", "buy_fav", 0.85, 0.985, slip=0.005, yes_no_only=False), "PM2a: Pre-Lock T-24h Buy Favorite [85-98.5c]"),
        evaluate_trades(run_pm(oos_m, "p_pre12", "buy_fav", 0.90, 0.985, slip=0.005, yes_no_only=False), "PM2b: Pre-Lock T-12h Buy Favorite [90-98.5c]"),
        evaluate_trades(run_pm(oos_m, "p_pre24", "buy_fav", 0.85, 0.985, slip=0.010, yes_no_only=False), "PM2c: Pre-Lock T-24h Buy Fav [85-98.5c] (1c slip)"),
        evaluate_trades(run_pm(oos_m, "p_raw12", "buy_fav", 0.94, 0.992, slip=0.002, yes_no_only=False), "PM3: Late-Stage Bonding T-12h [94-99.2c]"),
    ]
    print_table(results, "ITERATION 2B: POLYMARKET RESOLVED MARKETS (ZERO-UMA-LOOKAHEAD CLOB) — STRICT OOS")

    # 2. LIVE NEGRISK MULTI-OUTCOME ARBITRAGE SCANNER (Top 150 active events in batches of 50)
    print("\n=== 2. LIVE POLYMARKET MULTI-OUTCOME NEGRISK SUM-TO-1 SCANNER (REAL-TIME CLOB) ===", flush=True)
    evs = []
    for off in (0, 50, 100):
        evs += get_json(
            f"https://gamma-api.polymarket.com/events?active=true&closed=false&limit=50&offset={off}&order=volume&ascending=false",
            pause=0.15,
        )
    negrisk_report = []
    for ev in evs:
        mkts = [m for m in ev.get("markets", []) if m.get("active") and not m.get("closed")]
        if len(mkts) < 3 or not ev.get("enableNegRisk"):
            continue
        asks = [float(m["bestAsk"]) for m in mkts if m.get("bestAsk") is not None]
        bids = [float(m.get("bestBid") or 0.0) for m in mkts if m.get("bestAsk") is not None]
        if len(asks) != len(mkts):
            continue
        sum_ask = sum(asks)
        sum_bid = sum(bids)
        negrisk_report.append({
            "title": ev.get("title", "")[:55], "n_outcomes": len(mkts),
            "vol": round(float(ev.get("volume") or 0), 0),
            "sum_yes_ask": round(sum_ask, 4), "sum_yes_bid": round(sum_bid, 4),
            "underround_edge_c": round((1.0 - sum_ask) * 100.0, 2),
            "overround_edge_c": round((sum_bid - 1.0) * 100.0, 2),
        })
    negrisk_report.sort(key=lambda x: -max(x["underround_edge_c"], x["overround_edge_c"]))
    print(f"Scanned {len(negrisk_report)} live active multi-outcome NegRisk events (Top 100 by volume):")
    print(f"{'Event Title':56s} {'K':>3s} {'SumAsk':>7s} {'SumBid':>7s} {'LongArb':>8s} {'ShortArb':>9s}")
    for r in negrisk_report[:15]:
        print(f"{r['title']:56s} {r['n_outcomes']:3d} {r['sum_yes_ask']:7.4f} {r['sum_yes_bid']:7.4f} {r['underround_edge_c']:+7.2f}c {r['overround_edge_c']:+8.2f}c")

    with open(os.path.join(DATA_DIR, "results_polymarket.json"), "w") as f:
        json.dump({
            "n_enriched": len(enriched), "n_train": len(tr_m), "n_oos": len(oos_m),
            "calibration_yes_no": calib_rows,
            "oos_strategies": results,
            "live_negrisk_scan": negrisk_report[:20],
        }, f, indent=2)


if __name__ == "__main__":
    main()
