#!/usr/bin/env python3
"""100% STRICT ZERO-LOOKAHEAD Audit of Kalshi KXBTC15M & KXETH15M (444 real 15m markets).
Fixes the 1-minute bar close alignment (Hyperliquid candle open=t has close at t+60 -> query at c['ts'] - 60!)
AND tests both same-bar ask (0s lag after candle close), 1-bar delayed ask (+60s lag), and pure Kalshi-only signals.
"""
import calendar
import json
import math
import os
import time
from datetime import datetime, timezone

import numpy as np

from bt_common import kalshi_taker_fee_per_contract, norm_cdf

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def parse_ts(s):
    return calendar.timegm(time.strptime(s[:19], "%Y-%m-%dT%H:%M:%S"))


def build_spot_close_lookup(candles_1m):
    # Hyperliquid bar [t_open_ms, o, h, l, c, v]: CLOSE occurs at t_open_s + 60!
    close_ts = np.array([int(r[0] // 1000) + 60 for r in candles_1m], dtype=np.int64)
    closes = np.array([r[4] for r in candles_1m], dtype=float)
    rets = np.zeros_like(closes)
    rets[1:] = np.log(closes[1:] / np.maximum(closes[:-1], 1e-9))
    rv30 = np.full_like(closes, 0.50)
    ann = math.sqrt(365.0 * 24.0 * 60.0)
    for i in range(30, len(closes)):
        rv30[i] = max(0.08, float(rets[i - 30:i].std(ddof=1)) * ann)
    return close_ts, closes, rv30


def lookup_causal(ts_arr, vals, query_ts):
    # Strictly requires bar CLOSE timestamp <= query_ts!
    idx = int(np.searchsorted(ts_arr, query_ts, side="right")) - 1
    if idx < 0 or (query_ts - ts_arr[idx]) > 3600:
        return None
    return float(vals[idx]), idx


def digital_prob(spot, strike, tau_sec, sigma_ann):
    if tau_sec <= 0:
        return 1.0 if spot >= strike else 0.0
    sec_yr = 365.0 * 24.0 * 3600.0
    eff_tau = (tau_sec - 40.0) / sec_yr if tau_sec > 60.0 else max(1.0, tau_sec / 3.0) / sec_yr
    vs = max(1e-6, sigma_ann * math.sqrt(eff_tau))
    d2 = (math.log(spot / strike) - 0.5 * (sigma_ann ** 2) * eff_tau) / vs
    return norm_cdf(d2)


def eval_per_trade(trades, name):
    if not trades:
        return {"name": name, "n": 0}
    pnls = np.array([t["pnl"] for t in trades], dtype=float)
    costs = np.array([t["cost"] for t in trades], dtype=float)
    n = len(pnls)
    tot = float(pnls.sum())
    roi = 100.0 * tot / float(costs.sum())
    wr = 100.0 * float((pnls > 0).mean())
    gw = float(pnls[pnls > 0].sum())
    gl = float(-pnls[pnls < 0].sum())
    pf = gw / gl if gl > 0 else 99.0
    sd = float(pnls.std(ddof=1)) if n > 1 else 0.0
    t_stat = float(pnls.mean() / (sd / math.sqrt(n))) if sd > 0 else 0.0
    p_val = float(2.0 * (1.0 - norm_cdf(abs(t_stat))))
    cum = np.cumsum(pnls)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    dd = float(np.max(peak - cum))
    return {"name": name, "n": n, "wr": wr, "tot": tot, "roi": roi, "pf": pf, "dd": dd, "t": t_stat, "p": p_val}


def main():
    with open(os.path.join(DATA_DIR, "kalshi_crypto15m.json")) as f:
        k15 = json.load(f)
    with open(os.path.join(DATA_DIR, "hyperliquid_1m_7d.json")) as f:
        hl1m = json.load(f)
    with open(os.path.join(DATA_DIR, "deribit_dvol.json")) as f:
        dvol_raw = json.load(f)

    spot_map = {c: build_spot_close_lookup(hl1m[c]) for c in ["BTC", "ETH"]}
    dvol_map = {c: (np.array([int(r[0] // 1000) + 3600 for r in dvol_raw[c]], dtype=np.int64),
                    np.array([r[4] / 100.0 for r in dvol_raw[c]], dtype=float)) for c in ["BTC", "ETH"]}

    events = []
    for series, coin in [("KXBTC15M", "BTC"), ("KXETH15M", "ETH")]:
        s_ts, s_px, _ = spot_map[coin]
        for m in k15[series]["markets"]:
            strike = m.get("floor_strike")
            cs = k15[series]["candles"].get(m["ticker"], [])
            if not strike or len(cs) < 5:
                continue
            t_open, t_close = parse_ts(m["open_time"]), parse_ts(m["close_time"])
            if lookup_causal(s_ts, s_px, t_open + 120) is None:
                continue
            events.append({
                "series": series, "coin": coin, "ticker": m["ticker"],
                "t_open": t_open, "t_close": t_close, "strike": float(strike),
                "result_yes": (m["result"] == "yes"), "candles": cs,
            })
    events.sort(key=lambda x: x["t_open"])
    split = int(len(events) * 0.60)
    tr_ev, oos_ev = events[:split], events[split:]

    # 1. STRICT CAUSAL Brier check (bar CLOSE <= c["ts"]!)
    bm, bk = [], []
    for ev in oos_ev:
        s_ts, s_px, s_rv = spot_map[ev["coin"]]
        d_ts, d_val = dvol_map[ev["coin"]]
        for c in ev["candles"]:
            tau = ev["t_close"] - c["ts"]
            if tau < 60 or tau > 840 or c["yb"] is None or c["ya"] is None:
                continue
            sp = lookup_causal(s_ts, s_px, c["ts"])  # strictly close_ts <= c["ts"]!
            dv = lookup_causal(d_ts, d_val, c["ts"])
            if not sp or not dv:
                continue
            spot, idx = sp
            sig = 0.5 * dv[0] + 0.5 * s_rv[idx]
            p = digital_prob(spot, ev["strike"], tau, sig)
            y = 1.0 if ev["result_yes"] else 0.0
            bm.append((p - y) ** 2)
            bk.append((0.5 * (c["yb"] + c["ya"]) - y) ** 2)
    print(f"STRICT ZERO-LOOKAHEAD OOS Brier (N={len(bm)} bars across {len(oos_ev)} markets): Model={np.mean(bm):.5f} vs Kalshi={np.mean(bk):.5f}")

    # 2. Check Kalshi-Only Calibration inside 15m markets (at minute 10..13, 2-5 min left)
    print("\n=== KALSHI 15m CRYPTO CALIBRATION (ALL 444 MARKETS, MINUTES 8..13) ===")
    print(f"{'YES Ask Bucket':14s} | {'Train N':>7s} {'TrWin%':>7s} {'TrTakEV':>8s} | {'OOS N':>6s} {'OOSWin%':>8s} {'OOSTakEV':>9s} {'OOSMakEV':>9s}")
    for lo, hi in [(0.02, 0.15), (0.15, 0.30), (0.30, 0.50), (0.50, 0.70), (0.70, 0.85), (0.85, 0.98)]:
        def calc_b(evs):
            ws, te, me = [], [], []
            for ev in evs:
                for c in ev["candles"]:
                    tau = ev["t_close"] - c["ts"]
                    if not (120 <= tau <= 420) or c["yb"] is None or c["ya"] is None or (c["ya"] - c["yb"]) > 0.06:
                        continue
                    if lo <= c["ya"] < hi:
                        wy = 1.0 if ev["result_yes"] else 0.0
                        ws.append(wy)
                        te.append(wy - c["ya"] - kalshi_taker_fee_per_contract(c["ya"]))
                        me.append((1.0 - wy) - (1.0 - c["ya"]))  # maker selling YES (= buying NO at 1-ya)
            return len(ws), (100.0 * np.mean(ws) if ws else 0), (100.0 * np.mean(te) if te else 0), (100.0 * np.mean(me) if me else 0)
        tn, tw, tte, _ = calc_b(tr_ev)
        on, ow, ote, ome = calc_b(oos_ev)
        print(f"[{lo:4.2f}, {hi:4.2f})   | {tn:7d} {tw:6.2f}% {tte:+7.2f}c | {on:6d} {ow:7.2f}% {ote:+8.2f}c {ome:+8.2f}c")

    # 3. Strict OOS strategy tests (0-lag causal close, +1-bar delayed ask, maker verified, and pure Kalshi-only)
    def run_digital(exec_mode, min_edge, tau_lo, tau_hi, p_lo=0.04, p_hi=0.96):
        trades = []
        for ev in oos_ev:
            s_ts, s_px, s_rv = spot_map[ev["coin"]]
            d_ts, d_val = dvol_map[ev["coin"]]
            cs = ev["candles"]
            for ci, c in enumerate(cs):
                tau = ev["t_close"] - c["ts"]
                if not (tau_lo <= tau <= tau_hi) or c["yb"] is None or c["ya"] is None or (c["ya"] - c["yb"]) > 0.06:
                    continue
                sp = lookup_causal(s_ts, s_px, c["ts"])
                dv = lookup_causal(d_ts, d_val, c["ts"])
                if not sp or not dv:
                    continue
                spot, idx = sp
                sig = 0.5 * dv[0] + 0.5 * s_rv[idx]
                py = digital_prob(spot, ev["strike"], tau, sig)
                pn = 1.0 - py
                ya, yb = c["ya"], c["yb"]
                na, nb = 1.0 - yb, 1.0 - ya

                if exec_mode == "taker_same_bar":
                    cands = [(py, ya, kalshi_taker_fee_per_contract(ya), ev["result_yes"]),
                             (pn, na, kalshi_taker_fee_per_contract(na), not ev["result_yes"])]
                elif exec_mode == "taker_next_bar":
                    # Ultra-strict: compute signal at bar ci, execute at bar ci+1's ask!
                    if ci + 1 >= len(cs) or cs[ci + 1]["ya"] is None or cs[ci + 1]["yb"] is None:
                        continue
                    ya2, na2 = cs[ci + 1]["ya"], 1.0 - cs[ci + 1]["yb"]
                    cands = [(py, ya2, kalshi_taker_fee_per_contract(ya2), ev["result_yes"]),
                             (pn, na2, kalshi_taker_fee_per_contract(na2), not ev["result_yes"])]
                elif exec_mode == "maker_verified":
                    fut = cs[ci + 1:]
                    if not fut:
                        continue
                    fy = any((fc["ya"] is not None and fc["ya"] <= yb + 1e-9) or (fc["p"] is not None and fc["p"] <= yb + 1e-9) for fc in fut)
                    fn = any((fc["yb"] is not None and (1.0 - fc["yb"]) <= nb + 1e-9) or (fc["p"] is not None and (1.0 - fc["p"]) <= nb + 1e-9) for fc in fut)
                    cands = []
                    if fy: cands.append((py, yb, 0.0, ev["result_yes"]))
                    if fn: cands.append((pn, nb, 0.0, not ev["result_yes"]))

                best = None
                for pt, px, fee, won in cands:
                    if not (p_lo <= px <= p_hi): continue
                    # Note: for taker_next_bar, filter on CURRENT bar signal edge, fill at next bar price!
                    ev_edge = pt - (ya if won == ev["result_yes"] else na) - kalshi_taker_fee_per_contract(ya if won == ev["result_yes"] else na) if exec_mode == "taker_next_bar" else (pt - px - fee)
                    if ev_edge > min_edge and (best is None or ev_edge > best[0]):
                        best = (ev_edge, px, fee, won)
                if best:
                    _, px, fee, won = best
                    n_c = 100.0 / (px + fee)
                    trades.append({"cost": 100.0, "pnl": n_c * ((1.0 if won else 0.0) - px - fee)})
                    break
        return trades

    # Pure Kalshi-Only strategies: Favorite buying (>82c) vs Early Overreaction Reversion vs Continuation
    def run_kalshi_only(mode):
        trades = []
        for ev in oos_ev:
            cs = ev["candles"]
            for ci, c in enumerate(cs):
                tau = ev["t_close"] - c["ts"]
                if c["yb"] is None or c["ya"] is None or (c["ya"] - c["yb"]) > 0.05:
                    continue
                ya, yb = c["ya"], c["yb"]
                na, nb = 1.0 - yb, 1.0 - ya
                if mode == "fav_taker_82" and 120 <= tau <= 300:
                    if 0.82 <= ya <= 0.96:
                        fee = kalshi_taker_fee_per_contract(ya)
                        trades.append({"cost": 100.0, "pnl": (100.0 / (ya + fee)) * ((1.0 if ev["result_yes"] else 0.0) - ya - fee)})
                        break
                    if 0.82 <= na <= 0.96:
                        fee = kalshi_taker_fee_per_contract(na)
                        trades.append({"cost": 100.0, "pnl": (100.0 / (na + fee)) * ((1.0 if not ev["result_yes"] else 0.0) - na - fee)})
                        break
                elif mode == "fav_maker_82" and 120 <= tau <= 360:
                    fut = cs[ci + 1:]
                    if 0.82 <= yb <= 0.96 and any(fc["ya"] is not None and fc["ya"] <= yb for fc in fut):
                        trades.append({"cost": 100.0, "pnl": (100.0 / yb) * ((1.0 if ev["result_yes"] else 0.0) - yb)})
                        break
                    if 0.82 <= nb <= 0.96 and any(fc["yb"] is not None and (1.0 - fc["yb"]) <= nb for fc in fut):
                        trades.append({"cost": 100.0, "pnl": (100.0 / nb) * ((1.0 if not ev["result_yes"] else 0.0) - nb)})
                        break
                elif mode == "fade_early_move" and 600 <= tau <= 720:
                    # If mid jumped > 0.68 in first 3-5 mins, fade as maker; if < 0.32, buy YES as maker
                    mid = 0.5 * (yb + ya)
                    fut = cs[ci + 1:]
                    if mid >= 0.70 and any(fc["yb"] is not None and (1.0 - fc["yb"]) <= nb for fc in fut):
                        trades.append({"cost": 100.0, "pnl": (100.0 / nb) * ((1.0 if not ev["result_yes"] else 0.0) - nb)})
                        break
                    if mid <= 0.30 and any(fc["ya"] is not None and fc["ya"] <= yb for fc in fut):
                        trades.append({"cost": 100.0, "pnl": (100.0 / yb) * ((1.0 if ev["result_yes"] else 0.0) - yb)})
                        break
        return trades

    res = [
        eval_per_trade(run_digital("taker_same_bar", 0.04, 180, 780), "15M-1a: Causal N(d2) | Taker Same-Bar (e>4c)"),
        eval_per_trade(run_digital("taker_same_bar", 0.08, 180, 780), "15M-1b: Causal N(d2) | Taker Same-Bar (e>8c)"),
        eval_per_trade(run_digital("taker_next_bar", 0.04, 180, 780), "15M-1c: Causal N(d2) | Taker +60s Lag (e>4c)"),
        eval_per_trade(run_digital("taker_next_bar", 0.08, 180, 780), "15M-1d: Causal N(d2) | Taker +60s Lag (e>8c)"),
        eval_per_trade(run_digital("maker_verified", 0.04, 180, 780), "15M-1e: Causal N(d2) | Maker-Verif (e>4c)"),
        eval_per_trade(run_digital("taker_same_bar", 0.03, 60, 180),  "15M-2a: Causal Final-3m | Taker Same-Bar"),
        eval_per_trade(run_digital("taker_next_bar", 0.03, 60, 180),  "15M-2b: Causal Final-3m | Taker +60s Lag"),
        eval_per_trade(run_kalshi_only("fav_taker_82"),               "15M-3a: Pure Kalshi >82c Favorite | Taker"),
        eval_per_trade(run_kalshi_only("fav_maker_82"),               "15M-3b: Pure Kalshi >82c Favorite | Maker"),
        eval_per_trade(run_kalshi_only("fade_early_move"),            "15M-4: Fade Early 3-5m >70c Move | Maker"),
    ]
    print(f"\n{'=' * 108}\nSTRICT ZERO-LOOKAHEAD 15-MINUTE CRYPTO BACKTEST (OOS N={len(oos_ev)} MARKETS)\n{'=' * 108}")
    print(f"{'Strategy':46s} {'N':>5s} {'Win%':>6s} {'PnL($)':>9s} {'ROI%':>7s} {'PF':>5s} {'MaxDD':>8s} {'t-stat':>7s} {'p-val':>7s}")
    print("-" * 108)
    for r in res:
        if r["n"] == 0:
            print(f"{r['name'][:46]:46s}     0")
        else:
            print(f"{r['name'][:46]:46s} {r['n']:5d} {r['wr']:6.1f} {r['tot']:9.2f} {r['roi']:7.2f} {r['pf']:5.2f} {r['dd']:8.2f} {r['t']:7.2f} {r['p']:7.4f}")
    with open(os.path.join(DATA_DIR, "results_btc15m_strict.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
