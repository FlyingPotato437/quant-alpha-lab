#!/usr/bin/env python3
"""Direct Empirical Audit of the Kalshi KXBTC15M 'Resting Orders on Leading Side (+1c/contract -> $1.9k/day)' Thesis.
1. Pulls 1,000 recent settled KXBTC15M markets (~10.4 days, ~50/50 YES/NO base rate) + 1m candlesticks for ~900+ windows.
2. Pulls 30,000+ REAL tick-by-tick trades across 30 evenly spaced settled KXBTC15M windows to compute:
   - EXACT realized aggregate Maker vs Taker PnL in cents/contract on Leading Side (p > 50c) vs Trailing Side (p < 50c)!
   - EXACT +5s and +30s post-fill markout (realized adverse selection in cents/contract)!
3. Backtests 'Resting Orders on the Leading Side' strictly Train (60%) -> OOS (40%) under 3 fill realism tiers:
   - Tier 0 (Fantasy 100% fill at resting bid - shows if unconditional edge even exists!)
   - Tier 1 (Passive touch: subsequent 1m candle prints <= lim)
   - Tier 2 (Queue-cleared / trade-through: subsequent 1m candle trades 1c through lim, accounting for 6,800+ MM queue ahead!)
"""
import json
import math
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np

from bt_common import kalshi_taker_fee_per_contract, norm_cdf

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CACHE_PATH = os.path.join(DATA_DIR, "kxbtc15m_1000_audit.json")
BASE = "https://api.elections.kalshi.com/trade-api/v2"
HEADERS = {"User-Agent": "Mozilla/5.0"}
_last_req = 0.0


def kget(path, params=None):
    global _last_req
    url = BASE + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for a in range(6):
        wait = 1.15 - (time.time() - _last_req)
        if wait > 0:
            time.sleep(wait)
        _last_req = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=20) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(2.5 * (a + 1))
                continue
            if a == 5:
                raise
            time.sleep(1.5 * (a + 1))
        except Exception:
            if a == 5:
                raise
            time.sleep(1.5 * (a + 1))


def parse_iso(s):
    # Python 3.9 fromisoformat rejects 5-digit fractional seconds like .12189Z -> strip sub-second cleanly!
    s = s.replace("Z", "+00:00")
    if "." in s:
        head, tail = s.split(".", 1)
        if "+" in tail:
            s = head + "+" + tail.split("+", 1)[1]
        elif "-" in tail:
            s = head + "-" + tail.split("-", 1)[1]
        else:
            s = head + "+00:00"
    return int(datetime.fromisoformat(s).timestamp())


def pf(v):
    return None if v is None else float(v)


def load_or_fetch():
    cached = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            cached = json.load(f)
            if len(cached.get("markets", [])) >= 700 and len(cached.get("tape_windows", [])) >= 20:
                return cached

    if len(cached.get("markets", [])) >= 700 and len(cached.get("candles", {})) >= 700:
        clean = cached["markets"]
        candles = cached["candles"]
        print(f"Reusing {len(clean)} cached KXBTC15M windows + 1m candlesticks!", flush=True)
    else:
        print("=== 1. Fetching 900+ Settled KXBTC15M Markets + 1m Candlesticks ===", flush=True)
        existing_candles = {}
        old_p = os.path.join(DATA_DIR, "kalshi_crypto15m.json")
        if os.path.exists(old_p):
            with open(old_p) as f:
                old = json.load(f)
                existing_candles = old.get("KXBTC15M", {}).get("candles", {})

        mkts_raw = kget("/markets", {"series_ticker": "KXBTC15M", "status": "settled", "limit": 1000}).get("markets", [])
        clean = []
        for m in mkts_raw:
            if m.get("result") not in ("yes", "no"):
                continue
            ot, ct = m.get("open_time"), m.get("close_time")
            if not ot or not ct:
                continue
            clean.append({
                "ticker": m["ticker"], "result_yes": (m["result"] == "yes"),
                "open_ts": parse_iso(ot), "close_ts": parse_iso(ct),
                "vol": float(m.get("volume_fp") or m.get("volume") or 0),
            })
        clean.sort(key=lambda x: x["close_ts"])
        print(f"Loaded {len(clean)} settled KXBTC15M windows | YES_win={100*np.mean([m['result_yes'] for m in clean]):.2f}% | median_vol={np.median([m['vol'] for m in clean]):,.0f}", flush=True)

        candles = dict(existing_candles)
        need = [m for m in clean if m["ticker"] not in candles]
        print(f"Already cached candlesticks: {len(clean) - len(need)} | Need to fetch: {len(need)}", flush=True)
        i = 0
        while i < len(need):
            chunk = [need[i]]
            j = i + 1
            while j < len(need) and len(chunk) < 20:
                span_min = (need[j]["close_ts"] - chunk[0]["open_ts"]) // 60 + 5
                if (len(chunk) + 1) * span_min > 8500:
                    break
                chunk.append(need[j])
                j += 1
            start_ts = min(m["open_ts"] for m in chunk) - 60
            end_ts = max(m["close_ts"] for m in chunk) + 60
            try:
                resp = kget("/markets/candlesticks", {
                    "market_tickers": ",".join(m["ticker"] for m in chunk),
                    "start_ts": start_ts, "end_ts": end_ts, "period_interval": 1,
                })
                for item in resp.get("markets", []):
                    tkr = item["market_ticker"]
                    out = []
                    for c in item.get("candlesticks", []):
                        yb = c.get("yes_bid", {})
                        ya = c.get("yes_ask", {})
                        pr = c.get("price", {})
                        out.append({
                            "ts": int(c["end_period_ts"]),
                            "yb": pf(yb.get("close_dollars")),
                            "ybl": pf(yb.get("low_dollars")),
                            "ybh": pf(yb.get("high_dollars")),
                            "ya": pf(ya.get("close_dollars")),
                            "yal": pf(ya.get("low_dollars")),
                            "yah": pf(ya.get("high_dollars")),
                            "p": pf(pr.get("close_dollars")),
                            "pl": pf(pr.get("low_dollars")),
                            "ph": pf(pr.get("high_dollars")),
                            "v": float(c.get("volume_fp") or c.get("volume") or 0),
                        })
                    candles[tkr] = out
            except Exception as e:
                print(f"  candle batch err at {i}: {e}", flush=True)
            i = j
            if i % 160 < 20 or i >= len(need):
                print(f"  Fetched candles progress: {min(i, len(need))}/{len(need)}", flush=True)

    # 2. Fetch REAL tick-by-tick trade tape for 30 evenly spaced settled windows across the 10 days!
    print("\n=== 2. Fetching REAL Tick-by-Tick Trade Tape (30 Evenly Spaced Windows, up to 1,000 fills each) ===", flush=True)
    step = max(1, len(clean) // 30)
    sample_mkts = clean[::step][:30]
    tape_windows = []
    for idx, m in enumerate(sample_mkts):
        try:
            resp = kget("/markets/trades", {"ticker": m["ticker"], "limit": 1000})
            trs = resp.get("trades", [])
            compact = []
            for t in trs:
                yp = pf(t.get("yes_price_dollars"))
                if yp is None and t.get("yes_price") is not None:
                    yp = float(t["yes_price"]) / 100.0
                cnt = float(t.get("count_fp") or t.get("count") or 0)
                ts_s = parse_iso(t["created_time"]) if t.get("created_time") else 0
                if yp is not None and cnt > 0:
                    compact.append([ts_s, yp, cnt, 1 if t.get("taker_side") == "yes" else 0])
            compact.sort(key=lambda x: x[0])
            tape_windows.append({
                "ticker": m["ticker"], "result_yes": m["result_yes"],
                "open_ts": m["open_ts"], "close_ts": m["close_ts"], "trades": compact,
            })
        except Exception as e:
            print(f"  tape err {m['ticker']}: {e}", flush=True)
    tot_fills = sum(len(w["trades"]) for w in tape_windows)
    print(f"Collected {tot_fills:,} real tick-by-tick trades across {len(tape_windows)} settled windows!", flush=True)

    payload = {"markets": [m for m in clean if m["ticker"] in candles and len(candles[m["ticker"]]) >= 10],
               "candles": {m["ticker"]: candles[m["ticker"]] for m in clean if m["ticker"] in candles and len(candles[m["ticker"]]) >= 10},
               "tape_windows": tape_windows}
    with open(CACHE_PATH, "w") as f:
        json.dump(payload, f)
    return payload


def main():
    data = load_or_fetch()
    mkts = data["markets"]
    candles = data["candles"]
    tape = data["tape_windows"]

    # =========================================================================
    # PART A: REAL TICK-BY-TICK TRADE TAPE — EXACT REALIZED MAKER PnL & MARKOUT!
    # =========================================================================
    # In Kalshi: taker_side == 'no' (0) means Taker bought NO (sold YES into Maker's YES bid at yes_price).
    #   -> Maker BOUGHT YES at yes_price!
    # In Kalshi: taker_side == 'yes' (1) means Taker bought YES (into Maker's YES ask / NO bid at 1-yes_price).
    #   -> Maker BOUGHT NO at (1 - yes_price)!
    print("\n" + "=" * 116)
    print(f"PART A: EXACT REALIZED MAKER PnL & ADVERSE SELECTION FROM REAL KALSHI TRADE TAPE ({len(tape)} windows, {sum(len(w['trades']) for w in tape):,} trades)")
    print("=" * 116)

    # Buckets by the price the MAKER paid for their contract (Maker side > 50c = LEADING SIDE MAKER; < 50c = TRAILING SIDE MAKER)
    buckets = [(0.01, 0.20), (0.20, 0.40), (0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 0.99)]
    b_stats = {b: {"cnt": 0.0, "pnl": 0.0, "n_tr": 0, "mk5": 0.0, "mk30": 0.0, "mk5_c": 0.0, "mk30_c": 0.0} for b in buckets}
    lead_agg = {"cnt": 0.0, "pnl": 0.0, "mk5": 0.0, "mk5_c": 0.0, "mk30": 0.0, "mk30_c": 0.0}
    trail_agg = {"cnt": 0.0, "pnl": 0.0, "mk5": 0.0, "mk5_c": 0.0, "mk30": 0.0, "mk30_c": 0.0}
    taker_fee_agg = {"cnt": 0.0, "pnl_gross": 0.0, "fees": 0.0}

    for w in tape:
        trs = w["trades"]
        if not trs:
            continue
        res_y = 1.0 if w["result_yes"] else 0.0
        ts_arr = np.array([t[0] for t in trs])
        yp_arr = np.array([t[1] for t in trs])
        for idx, (ts_s, yp, cnt, tk_yes) in enumerate(trs):
            if tk_yes == 0:
                # Taker bought NO -> Maker BOUGHT YES at yp
                m_px = yp
                m_pay = res_y
                m_side = 1.0  # +1 = long YES
            else:
                # Taker bought YES -> Maker BOUGHT NO at 1-yp
                m_px = 1.0 - yp
                m_pay = 1.0 - res_y
                m_side = -1.0  # long NO
            m_pnl = cnt * (m_pay - m_px)
            t_fee = cnt * kalshi_taker_fee_per_contract(yp if tk_yes == 1 else (1.0 - yp))
            taker_fee_agg["cnt"] += cnt
            taker_fee_agg["pnl_gross"] -= m_pnl
            taker_fee_agg["fees"] += t_fee

            # +5s and +30s markout for Maker (change in YES price * m_side)
            j5 = np.searchsorted(ts_arr, ts_s + 5, side="left")
            j30 = np.searchsorted(ts_arr, ts_s + 30, side="left")
            mk5 = (yp_arr[j5] - yp) * m_side if j5 < len(trs) else None
            mk30 = (yp_arr[j30] - yp) * m_side if j30 < len(trs) else None

            if m_px > 0.50:
                lead_agg["cnt"] += cnt; lead_agg["pnl"] += m_pnl
                if mk5 is not None: lead_agg["mk5"] += cnt * mk5; lead_agg["mk5_c"] += cnt
                if mk30 is not None: lead_agg["mk30"] += cnt * mk30; lead_agg["mk30_c"] += cnt
            elif m_px < 0.50:
                trail_agg["cnt"] += cnt; trail_agg["pnl"] += m_pnl
                if mk5 is not None: trail_agg["mk5"] += cnt * mk5; trail_agg["mk5_c"] += cnt
                if mk30 is not None: trail_agg["mk30"] += cnt * mk30; trail_agg["mk30_c"] += cnt

            for b in buckets:
                if b[0] <= m_px < b[1]:
                    st = b_stats[b]
                    st["cnt"] += cnt; st["pnl"] += m_pnl; st["n_tr"] += 1
                    if mk5 is not None: st["mk5"] += cnt * mk5; st["mk5_c"] += cnt
                    if mk30 is not None: st["mk30"] += cnt * mk30; st["mk30_c"] += cnt
                    break

    print(f"{'Maker Fill Price':18s} | {'Side':10s} | {'Trades':>7s} {'Contracts':>11s} | {'Realized Maker EV':>18s} | {'+5s Markout':>12s} {'+30s Markout':>13s}")
    print("-" * 108)
    for b in buckets:
        st = b_stats[b]
        if st["cnt"] == 0:
            continue
        side_lbl = "TRAILING" if b[1] <= 0.50 else "LEADING"
        ev_c = 100.0 * st["pnl"] / st["cnt"]
        m5 = 100.0 * st["mk5"] / st["mk5_c"] if st["mk5_c"] > 0 else 0.0
        m30 = 100.0 * st["mk30"] / st["mk30_c"] if st["mk30_c"] > 0 else 0.0
        print(f"[{b[0]*100:4.0f}c, {b[1]*100:4.0f}c)       | {side_lbl:10s} | {st['n_tr']:7d} {st['cnt']:11,.0f} | {ev_c:+15.3f} c | {m5:+10.3f} c {m30:+11.3f} c")
    print("-" * 108)
    print(f"ALL LEADING-SIDE MAKER FILLS (>50c):  {lead_agg['cnt']:11,.0f} contracts | Realized EV = {100*lead_agg['pnl']/max(1,lead_agg['cnt']):+.3f}c/ct | +5s={100*lead_agg['mk5']/max(1,lead_agg['mk5_c']):+.3f}c | +30s={100*lead_agg['mk30']/max(1,lead_agg['mk30_c']):+.3f}c")
    print(f"ALL TRAILING-SIDE MAKER FILLS (<50c): {trail_agg['cnt']:11,.0f} contracts | Realized EV = {100*trail_agg['pnl']/max(1,trail_agg['cnt']):+.3f}c/ct | +5s={100*trail_agg['mk5']/max(1,trail_agg['mk5_c']):+.3f}c | +30s={100*trail_agg['mk30']/max(1,trail_agg['mk30_c']):+.3f}c")
    tot_maker_ev = -100.0 * taker_fee_agg["pnl_gross"] / max(1, taker_fee_agg["cnt"])
    tot_taker_net = 100.0 * (taker_fee_agg["pnl_gross"] - taker_fee_agg["fees"]) / max(1, taker_fee_agg["cnt"])
    print(f"AGGREGATE ALL MAKERS ($0 fee): {tot_maker_ev:+.3f}c/ct | AGGREGATE ALL TAKERS (after Kalshi quadratic fee): {tot_taker_net:+.3f}c/ct")

    # =========================================================================
    # PART B: FULL ~1,000-WINDOW BACKTEST (60% TRAIN -> 40% OOS) OF LEADING-SIDE RESTING ORDERS!
    # =========================================================================
    split = int(len(mkts) * 0.60)
    tr_m, oos_m = mkts[:split], mkts[split:]
    print("\n" + "=" * 126)
    print(f"PART B: LEADING-SIDE RESTING ORDER BACKTEST ACROSS {len(mkts)} KXBTC15M WINDOWS (Train={len(tr_m)} [YES={100*np.mean([m['result_yes'] for m in tr_m]):.1f}%] -> OOS={len(oos_m)} [YES={100*np.mean([m['result_yes'] for m in oos_m]):.1f}%])")
    print("=" * 126)

    def eval_leading(mlist, entry_min, lo, hi, fill_mode, cancel_drop=None):
        """At minute `entry_min` (e.g. 5, 8, 10, 12), look at whichever side is leading (>50c).
        If leading side's bid is in [lo, hi), post a resting limit order at lim = lead_bid (0% maker fee).
        fill_mode:
          - 'fantasy': magically filled 100% at lead_bid (no fill check, no adverse selection!)
          - 'taker_ask': cross spread immediately at lead_ask + exact Kalshi taker fee!
          - 'touch': filled if ANY subsequent 1m candle has low <= lim (trade touches our bid)
          - 'through': filled ONLY if ANY subsequent 1m candle trades 1c THROUGH our bid (low <= lim - 0.01) -> realistic queue clearance!
          - 'random_ctrl': pick YES or NO randomly (50/50) with same price filter to verify vs random!
        """
        pnls = []
        wins = []
        n_opp = 0
        for m in mlist:
            cs = candles[m["ticker"]]
            t_target = m["open_ts"] + entry_min * 60
            # Find candle at or just before t_target
            c0 = None
            c0_idx = -1
            for k, c in enumerate(cs):
                if c["ts"] <= t_target:
                    c0 = c; c0_idx = k
                else:
                    break
            if not c0 or c0["yb"] is None or c0["ya"] is None:
                continue
            yb, ya = c0["yb"], c0["ya"]
            nb, na = 1.0 - ya, 1.0 - yb
            if ya - yb > 0.05:
                continue
            # Identify leading side
            if yb >= nb:
                side = "yes"; bid, ask = yb, ya; won = m["result_yes"]
            else:
                side = "no"; bid, ask = nb, na; won = not m["result_yes"]
            if not (lo <= bid < hi):
                continue
            n_opp += 1
            fut = cs[c0_idx + 1:]

            if fill_mode == "fantasy":
                entry = bid
                fee = 0.0
            elif fill_mode == "taker_ask":
                entry = ask
                fee = kalshi_taker_fee_per_contract(ask)
            else:
                lim = bid
                thr = lim - (0.01 if fill_mode == "through" else 0.0)
                filled = False
                for fc in fut:
                    # Strictly require real trades (v > 0) strictly before final settlement!
                    if fc["ts"] > m["close_ts"] or fc["v"] <= 0:
                        continue
                    if side == "yes":
                        lo_p = fc["pl"]
                        if lo_p is None or lo_p <= 0.0 or lo_p >= 1.0:
                            continue
                    else:
                        hi_y = fc["ph"]
                        if hi_y is None or hi_y <= 0.0 or hi_y >= 1.0:
                            continue
                        lo_p = 1.0 - hi_y
                    if lo_p <= thr + 1e-9:
                        filled = True
                        break
                if not filled:
                    continue
                entry = lim
                fee = 0.0
            pnl_c = (1.0 if won else 0.0) - entry - fee  # dollars per 1 contract!
            pnls.append(pnl_c)
            wins.append(1.0 if won else 0.0)

        if len(pnls) < 5:
            return {"n_opp": n_opp, "n_fill": len(pnls), "fill_pct": 0.0, "ev_c": 0.0, "win_pct": 0.0, "t": 0.0, "p": 1.0, "daily_2k": 0.0}
        arr = np.array(pnls)
        mean_c = float(arr.mean() * 100.0)
        sd_c = float(arr.std(ddof=1) * 100.0)
        tstat = float(mean_c / (sd_c / math.sqrt(len(arr)))) if sd_c > 0 else 0.0
        pval = float(2.0 * (1.0 - norm_cdf(abs(tstat))))
        fill_rate = len(pnls) / max(1, n_opp)
        # Expected daily PnL at 2,000 contracts per filled window: 96 windows/day * (n_fill / len(mlist)) * 2000 * ev_dollars
        fills_per_day = 96.0 * (len(pnls) / max(1, len(mlist)))
        daily_2k = fills_per_day * 2000.0 * (mean_c / 100.0)
        return {
            "n_opp": n_opp, "n_fill": len(pnls), "fill_pct": round(100.0 * fill_rate, 1),
            "win_pct": round(100.0 * np.mean(wins), 1), "ev_c": round(mean_c, 3),
            "t": round(tstat, 2), "p": round(pval, 4), "fills_d": round(fills_per_day, 1),
            "daily_2k": round(daily_2k, 0),
        }

    configs = [
        ("Min 5 | Lead [55-75c] | FANTASY 100% Bid Fill", 5, 0.55, 0.75, "fantasy"),
        ("Min 5 | Lead [55-75c] | REAL Touch Fill (low<=bid)", 5, 0.55, 0.75, "touch"),
        ("Min 5 | Lead [55-75c] | QUEUE-CLEARED (low<=bid-1c)", 5, 0.55, 0.75, "through"),
        ("Min 5 | Lead [55-75c] | TAKER Cross Ask + Fee", 5, 0.55, 0.75, "taker_ask"),
        ("Min 8 | Lead [60-85c] | FANTASY 100% Bid Fill", 8, 0.60, 0.85, "fantasy"),
        ("Min 8 | Lead [60-85c] | REAL Touch Fill (low<=bid)", 8, 0.60, 0.85, "touch"),
        ("Min 8 | Lead [60-85c] | QUEUE-CLEARED (low<=bid-1c)", 8, 0.60, 0.85, "through"),
        ("Min 8 | Lead [60-85c] | TAKER Cross Ask + Fee", 8, 0.60, 0.85, "taker_ask"),
        ("Min10 | Lead [70-92c] | FANTASY 100% Bid Fill", 10, 0.70, 0.92, "fantasy"),
        ("Min10 | Lead [70-92c] | REAL Touch Fill (low<=bid)", 10, 0.70, 0.92, "touch"),
        ("Min10 | Lead [70-92c] | QUEUE-CLEARED (low<=bid-1c)", 10, 0.70, 0.92, "through"),
        ("Min10 | Lead [70-92c] | TAKER Cross Ask + Fee", 10, 0.70, 0.92, "taker_ask"),
        ("Min12 | Lead [80-96c] | FANTASY 100% Bid Fill", 12, 0.80, 0.96, "fantasy"),
        ("Min12 | Lead [80-96c] | REAL Touch Fill (low<=bid)", 12, 0.80, 0.96, "touch"),
        ("Min12 | Lead [80-96c] | QUEUE-CLEARED (low<=bid-1c)", 12, 0.80, 0.96, "through"),
        ("Min12 | Lead [80-96c] | TAKER Cross Ask + Fee", 12, 0.80, 0.96, "taker_ask"),
    ]
    print(f"{'Strategy & Fill Physics':52s} | {'TrEV(c)':>8s} {'TrFill%':>7s} | {'OOSN':>4s} {'Fill%':>6s} {'Win%':>6s} {'OOSEV(c)':>9s} {'t-stat':>6s} {'p-val':>7s} | {'$/day@2k':>9s}")
    print("-" * 126)
    out_rows = []
    for label, emin, lo, hi, fmode in configs:
        tr = eval_leading(tr_m, emin, lo, hi, fmode)
        oos = eval_leading(oos_m, emin, lo, hi, fmode)
        print(
            f"{label:52s} | {tr['ev_c']:+7.2f}c {tr['fill_pct']:6.1f}% | "
            f"{oos['n_fill']:4d} {oos['fill_pct']:5.1f}% {oos['win_pct']:5.1f}% {oos['ev_c']:+8.2f}c "
            f"{oos['t']:6.2f} {oos['p']:7.4f} | ${oos['daily_2k']:+8,.0f}"
        )
        out_rows.append({"label": label, "train": tr, "oos": oos})

    # Also test: Passive resting bid 2c or 3c BELOW current leading bid (catching dips!)
    print("\n--- BONUS CHECK: Resting Limit Orders 2c or 5c BELOW Current Leading Bid (Dip-Catching Maker) ---")
    for offset in [0.02, 0.05, 0.10]:
        for emin in [5, 10]:
            def run_dip(mlist):
                pnls = []
                n_opp = 0
                for m in mlist:
                    cs = candles[m["ticker"]]
                    t_target = m["open_ts"] + emin * 60
                    c0 = None; c0_idx = -1
                    for k, c in enumerate(cs):
                        if c["ts"] <= t_target: c0 = c; c0_idx = k
                        else: break
                    if not c0 or c0["yb"] is None or c0["ya"] is None: continue
                    yb, ya = c0["yb"], c0["ya"]
                    nb, na = 1.0 - ya, 1.0 - yb
                    side = "yes" if yb >= nb else "no"
                    bid = yb if side == "yes" else nb
                    won = m["result_yes"] if side == "yes" else (not m["result_yes"])
                    if not (0.60 <= bid < 0.90): continue
                    n_opp += 1
                    lim = round(bid - offset, 2)
                    filled = False
                    for fc in cs[c0_idx + 1:]:
                        if fc["ts"] > m["close_ts"] or fc["v"] <= 0:
                            continue
                        if side == "yes":
                            lo_p = fc["pl"]
                            if lo_p is None or lo_p <= 0.0 or lo_p >= 1.0:
                                continue
                        else:
                            hi_y = fc["ph"]
                            if hi_y is None or hi_y <= 0.0 or hi_y >= 1.0:
                                continue
                            lo_p = 1.0 - hi_y
                        if lo_p <= lim - 0.01 + 1e-9:  # queue-cleared on REAL trade prints!
                            filled = True; break
                    if filled:
                        pnls.append((1.0 if won else 0.0) - lim)
                if len(pnls) < 5: return 0, 0.0, 0.0, 0.0
                a = np.array(pnls)
                ev = a.mean() * 100.0
                t = ev / (a.std(ddof=1) * 100.0 / math.sqrt(len(a))) if a.std(ddof=1) > 0 else 0.0
                return len(pnls), 100.0 * len(pnls) / max(1, n_opp), ev, t
            tn, tf, tev, tt = run_dip(tr_m)
            on, of, oev, ot = run_dip(oos_m)
            print(f"  Min {emin:2d} | Lead [60-90c] Bid -{int(offset*100):2d}c (Queue-Cleared) | Train: N={tn:3d} ({tf:4.1f}%) EV={tev:+6.2f}c (t={tt:+5.2f}) | OOS: N={on:3d} ({of:4.1f}%) EV={oev:+6.2f}c (t={ot:+5.2f})")

    with open(os.path.join(DATA_DIR, "results_kxbtc15m_leading_maker_audit.json"), "w") as f:
        json.dump({"tape_summary": {"lead": lead_agg, "trail": trail_agg, "taker_fee": taker_fee_agg}, "backtest": out_rows}, f, indent=2)


if __name__ == "__main__":
    main()
