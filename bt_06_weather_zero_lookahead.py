#!/usr/bin/env python3
"""100% ZERO-LOOKAHEAD Kalshi 7-City Weather Backtest:
Uses ONLY timestamp-verified NWS NBS/GFS MOS runs strictly BEFORE trade execution,
5-model Open-Meteo previous_day1 runs, live ASOS station obs strictly before trade hour,
and FULL 2,898-contract Favorite-Longshot Calibration over 69 independent days (41d Train -> 28d OOS).
"""
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import t as student_t

from bt_common import (
    evaluate_trades,
    kalshi_maker_fee_per_contract,
    kalshi_taker_fee_per_contract,
    print_table,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def parse_event_date(event_ticker: str) -> str:
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})$", event_ticker)
    if not m:
        return ""
    yy, mon, dd = m.groups()
    months = {"JAN": "01", "FEB": "02", "MAR": "03", "APR": "04", "MAY": "05", "JUN": "06",
              "JUL": "07", "AUG": "08", "SEP": "09", "OCT": "10", "NOV": "11", "DEC": "12"}
    return f"20{yy}-{months[mon]}-{dd}"


def bracket_bounds(m: dict):
    st, fl, cp = m.get("strike_type"), m.get("floor_strike"), m.get("cap_strike")
    if st == "greater":
        return (int(fl) + 1, 999)
    if st == "greater_or_equal":
        return (int(fl), 999)
    if st == "less":
        return (-999, int(cp) - 1)
    if st == "less_or_equal":
        return (-999, int(cp))
    if st == "between":
        return (int(fl), int(cp))
    return None


def prob_in_bracket(mu: float, sigma: float, lo: int, hi: int, df: float = 8.0) -> float:
    sigma = max(sigma, 0.5)
    p_hi = 1.0 if hi >= 900 else float(student_t.cdf((hi + 0.5 - mu) / sigma, df=df))
    p_lo = 0.0 if lo <= -900 else float(student_t.cdf((lo - 0.5 - mu) / sigma, df=df))
    return max(0.0, min(1.0, p_hi - p_lo))


def extract_mos_day_high(mos_runs: dict, run_key: str, target_day: str, tz_name: str):
    """From a strictly timestamped MOS run (e.g., '2026-11-01 06:00' UTC), extract predicted local-day high & tsd."""
    rows = mos_runs.get(run_key)
    if not rows:
        return None, None
    tz = ZoneInfo(tz_name)
    tmps = []
    tsds = []
    daytime_nx = []
    for r in rows:
        ft_utc = datetime.strptime(r["ft"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        ft_loc = ft_utc.astimezone(tz)
        if ft_loc.strftime("%Y-%m-%d") == target_day:
            if r["tmp"] is not None:
                tmps.append(r["tmp"])
            if r["tsd"] is not None and 11 <= ft_loc.hour <= 18:
                tsds.append(r["tsd"])
        # NWS MOS n_x valid at 00Z of next day (7-8 PM ET / 4-5 PM PT) is the daytime MAXIMUM forecast!
        ft_prev_day = (ft_utc - timedelta(hours=6)).astimezone(tz).strftime("%Y-%m-%d")
        if ft_utc.hour == 0 and ft_prev_day == target_day and r["nx"] is not None:
            daytime_nx.append(r["nx"])
    pred = None
    if daytime_nx:
        pred = float(daytime_nx[0])
    elif tmps:
        pred = float(max(tmps))
    # Also take max(tmps) if slightly higher than n_x? Usually n_x is calibrated daily max; keep both!
    tsd = float(np.mean(tsds)) if tsds else None
    return pred, tsd


def candle_at_utc(candles: list, target_ts: int):
    best = None
    for c in candles:
        if c["ts"] <= target_ts:
            best = c
        else:
            break
    return best


def exec_px(c):
    if not c or c["yb"] is None or c["ya"] is None:
        return None
    yb, ya = c["yb"], c["ya"]
    return {
        "ya": ya if 0.0 < ya < 1.0 else None,
        "na": (1.0 - yb) if 0.0 < yb < 1.0 else None,
        "yb": yb,
        "nb": 1.0 - ya,
        "mid": 0.5 * (yb + ya),
        "spread": ya - yb,
        "ts": c["ts"],
    }


def main():
    with open(os.path.join(DATA_DIR, "kalshi_weather.json")) as f:
        k_weather = json.load(f)
    with open(os.path.join(DATA_DIR, "weather_external.json")) as f:
        ext = json.load(f)
    with open(os.path.join(DATA_DIR, "weather_zero_lookahead.json")) as f:
        zl = json.load(f)

    # Build strict timestamp-verified dataset for every (series, day)
    records = []
    for series, sdata in k_weather.items():
        ed = ext[series]
        zd = zl[series]
        tz = ed["meta"]["tz"]
        cli = ed["cli"]
        asos = ed["asos_hourly"]
        nbs_runs = zd["mos"].get("NBS", {})
        gfs_runs = zd["mos"].get("GFS", {})
        pr5 = zd["prev_day1_models"]

        for ev, mkts in sdata["events"].items():
            day = parse_event_date(ev)
            if day not in cli:
                continue
            prev_day = (datetime.strptime(day, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")

            # Strictly timestamped runs:
            # 1) Evening before: previous day 18:00 UTC NBS/GFS (available ~19:30 UTC -> trade at 22:00 UTC prev day!)
            nbs_prev18, tsd_prev18 = extract_mos_day_high(nbs_runs, f"{prev_day} 18:00", day, tz)
            gfs_prev18, _ = extract_mos_day_high(gfs_runs, f"{prev_day} 18:00", day, tz)
            # 2) Overnight: target day 06:00 UTC NBS/GFS (available ~07:30 UTC -> trade at 13:00 UTC = 8-9am ET!)
            nbs_06z, tsd_06z = extract_mos_day_high(nbs_runs, f"{day} 06:00", day, tz)
            gfs_06z, _ = extract_mos_day_high(gfs_runs, f"{day} 06:00", day, tz)
            # 3) Morning: target day 12:00 UTC NBS/GFS (available ~13:30 UTC -> trade at 15:00 UTC = 10-11am ET!)
            nbs_12z, tsd_12z = extract_mos_day_high(nbs_runs, f"{day} 12:00", day, tz)
            gfs_12z, _ = extract_mos_day_high(gfs_runs, f"{day} 12:00", day, tz)
            # 4) 5-model Open-Meteo previous_day1 (strictly 24h prior!)
            pr_vals = [pr5[k][day] for k in pr5 if day in pr5[k]]

            contracts = []
            for m in mkts:
                b = bracket_bounds(m)
                if b:
                    contracts.append({
                        "ticker": m["ticker"], "bounds": b, "result_yes": (m["result"] == "yes"),
                        "candles": sdata["candles"].get(m["ticker"], []),
                    })
            if len(contracts) < 4:
                continue
            records.append({
                "series": series, "tz": tz, "day": day, "prev_day": prev_day,
                "actual_cli": float(cli[day]),
                "nbs_prev18": nbs_prev18, "gfs_prev18": gfs_prev18, "tsd_prev18": tsd_prev18,
                "nbs_06z": nbs_06z, "gfs_06z": gfs_06z, "tsd_06z": tsd_06z,
                "nbs_12z": nbs_12z, "gfs_12z": gfs_12z, "tsd_12z": tsd_12z,
                "pr5": pr_vals,
                "asos": asos.get(day, []),
                "contracts": contracts,
            })

    all_days = sorted({r["day"] for r in records})
    split = int(len(all_days) * 0.60)
    train_days = set(all_days[:split])
    oos_days = set(all_days[split:])
    print(f"ZERO-LOOKAHEAD Weather Dataset: {len(records)} city-days across {len(all_days)} days "
          f"(Train: {len(train_days)}d, OOS: {len(oos_days)}d [{min(oos_days)}..{max(oos_days)}])")

    # Fit per-city bias & error std strictly on TRAIN for each zero-lookahead horizon
    city_fits = {}
    for series in k_weather.keys():
        tr = [r for r in records if r["series"] == series and r["day"] in train_days]
        fits = {}
        for key in ["nbs_prev18", "nbs_06z", "nbs_12z"]:
            errs = []
            for r in tr:
                vals = []
                if r[key] is not None:
                    vals.append(r[key])
                gkey = key.replace("nbs_", "gfs_")
                if r[gkey] is not None:
                    vals.append(r[gkey])
                if key == "nbs_prev18" and r["pr5"]:
                    vals.append(float(np.mean(r["pr5"])))
                if vals:
                    # Weight NBS 70%, others 30%
                    pred = 0.7 * vals[0] + 0.3 * float(np.mean(vals[1:])) if len(vals) > 1 else vals[0]
                    errs.append(r["actual_cli"] - pred)
            fits[key] = (float(np.mean(errs)) if errs else 0.0, float(np.std(errs, ddof=1)) if len(errs) > 3 else 2.2)
        city_fits[series] = fits
        print(f"  {series} Train RMSE (ZERO lookahead): prev18Z={fits['nbs_prev18'][1]:.2f}F, "
              f"06Z={fits['nbs_06z'][1]:.2f}F (bias={fits['nbs_06z'][0]:+.2f}), "
              f"12Z={fits['nbs_12z'][1]:.2f}F (bias={fits['nbs_12z'][0]:+.2f})")

    oos_recs = [r for r in records if r["day"] in oos_days]

    # Compare ZERO-LOOKAHEAD Model Brier vs Kalshi Market Brier on OOS!
    for key, trade_utc_hr, use_prev_day in [("nbs_prev18", 22, True), ("nbs_06z", 13, False), ("nbs_12z", 15, False)]:
        bm, bk = [], []
        for r in oos_recs:
            bias, sig = city_fits[r["series"]][key]
            vals = []
            if r[key] is not None: vals.append(r[key])
            gkey = key.replace("nbs_", "gfs_")
            if r[gkey] is not None: vals.append(r[gkey])
            if key == "nbs_prev18" and r["pr5"]: vals.append(float(np.mean(r["pr5"])))
            if not vals: continue
            mu = (0.7 * vals[0] + 0.3 * float(np.mean(vals[1:])) if len(vals) > 1 else vals[0]) + bias
            tday = r["prev_day"] if use_prev_day else r["day"]
            y, mo, d = map(int, tday.split("-"))
            ts_trade = int(datetime(y, mo, d, trade_utc_hr, 0, 0, tzinfo=timezone.utc).timestamp())
            for c in r["contracts"]:
                px = exec_px(candle_at_utc(c["candles"], ts_trade))
                if not px or px["spread"] > 0.12: continue
                p = prob_in_bracket(mu, sig, c["bounds"][0], c["bounds"][1], df=8.0)
                act = 1.0 if c["result_yes"] else 0.0
                bm.append((p - act) ** 2)
                bk.append((px["mid"] - act) ** 2)
        print(f"  OOS Brier [{key} -> trade {trade_utc_hr:02d}Z]: Model={np.mean(bm):.5f} vs Kalshi={np.mean(bk):.5f} (N={len(bm)})")

    def run_zl_forecast(key: str, trade_utc_hr: int, use_prev_day: bool, exec_mode: str,
                        edge_thr: float, max_spread: float = 0.12, only_no: bool = False,
                        p_range=(0.03, 0.97), stake: float = 100.0):
        trades = []
        for r in oos_recs:
            bias, sig = city_fits[r["series"]][key]
            vals = []
            if r[key] is not None: vals.append(r[key])
            gkey = key.replace("nbs_", "gfs_")
            if r[gkey] is not None: vals.append(r[gkey])
            if key == "nbs_prev18" and r["pr5"]: vals.append(float(np.mean(r["pr5"])))
            if not vals: continue
            mu = (0.7 * vals[0] + 0.3 * float(np.mean(vals[1:])) if len(vals) > 1 else vals[0]) + bias
            # Incorporate NBS's own forecast uncertainty `tsd` if present!
            tsd = r.get(key.replace("nbs_", "tsd_"))
            eff_sig = math.sqrt(0.7 * sig ** 2 + 0.3 * max(1.0, tsd) ** 2) if tsd else sig

            tday = r["prev_day"] if use_prev_day else r["day"]
            y, mo, d = map(int, tday.split("-"))
            ts_trade = int(datetime(y, mo, d, trade_utc_hr, 0, 0, tzinfo=timezone.utc).timestamp())

            for c in r["contracts"]:
                candle = candle_at_utc(c["candles"], ts_trade)
                px = exec_px(candle)
                if not px or px["spread"] > max_spread:
                    continue
                p_yes = prob_in_bracket(mu, eff_sig, c["bounds"][0], c["bounds"][1], df=8.0)
                p_no = 1.0 - p_yes
                cands = []
                if exec_mode == "taker":
                    if not only_no and px["ya"]:
                        cands.append((p_yes, px["ya"], kalshi_taker_fee_per_contract(px["ya"]), c["result_yes"]))
                    if px["na"]:
                        cands.append((p_no, px["na"], kalshi_taker_fee_per_contract(px["na"]), not c["result_yes"]))
                elif exec_mode == "maker_verified":
                    fut = [fc for fc in c["candles"] if fc["ts"] > px["ts"]]
                    lim_y = min(px["yb"] + 0.01, px["ya"] - 0.01) if (px["ya"] and px["spread"] >= 0.02) else px["yb"]
                    lim_n = min(px["nb"] + 0.01, px["na"] - 0.01) if (px["na"] and px["spread"] >= 0.02) else px["nb"]
                    if not only_no and 0.02 <= lim_y <= 0.98:
                        fy = any((fc["ya"] is not None and fc["ya"] <= lim_y + 1e-9) or (fc["p"] is not None and fc["p"] <= lim_y + 1e-9 and fc["v"] > 0) for fc in fut)
                        if fy:
                            cands.append((p_yes, lim_y, 0.0, c["result_yes"]))
                    if 0.02 <= lim_n <= 0.98:
                        fn = any((fc["yb"] is not None and (1.0 - fc["yb"]) <= lim_n + 1e-9) or (fc["p"] is not None and (1.0 - fc["p"]) <= lim_n + 1e-9 and fc["v"] > 0) for fc in fut)
                        if fn:
                            cands.append((p_no, lim_n, 0.0, not c["result_yes"]))

                best = None
                for pt, price, fee, won in cands:
                    if not (p_range[0] <= price <= p_range[1]):
                        continue
                    ev = pt - price - fee
                    if ev > edge_thr and (best is None or ev > best[0]):
                        best = (ev, price, fee, won)
                if best:
                    _, price, fee, won = best
                    n_c = stake / (price + fee)
                    trades.append({"day": r["day"], "cost": stake, "pnl": n_c * ((1.0 if won else 0.0) - price - fee)})
        return trades

    # FULL 2,898-CONTRACT FAVORITE-LONGSHOT CALIBRATION (41d Train vs 28d OOS = 1,176 OOS contracts!)
    print("\n=== FULL 69-DAY KALSHI WEATHER CALIBRATION (15:00 UTC MORNING BOOKS — 1,722 TRAIN vs 1,176 OOS CONTRACTS) ===")
    print(f"{'YES Ask Bucket':15s} | {'Tr N':>5s} {'TrWin%':>7s} {'Tr NO-MakEV':>11s} | {'OOS N':>5s} {'OOSWin%':>8s} {'OOS NO-Tak':>10s} {'OOS NO-Mak':>10s}")
    print("-" * 92)
    def cal_bucket(day_set, lo, hi):
        tr_y, tr_no_tak, tr_no_mak = [], [], []
        for r in records:
            if r["day"] not in day_set:
                continue
            y, mo, d = map(int, r["day"].split("-"))
            ts = int(datetime(y, mo, d, 15, 0, 0, tzinfo=timezone.utc).timestamp())
            for c in r["contracts"]:
                px = exec_px(candle_at_utc(c["candles"], ts))
                if not px or px["ya"] is None or px["na"] is None or px["spread"] > 0.15:
                    continue
                if lo <= px["ya"] < hi:
                    win_y = 1.0 if c["result_yes"] else 0.0
                    win_n = 1.0 - win_y
                    tr_y.append(win_y)
                    fee_n = kalshi_taker_fee_per_contract(px["na"])
                    tr_no_tak.append(win_n - px["na"] - fee_n)
                    tr_no_mak.append(win_n - px["nb"])  # passive maker buying NO at no_bid (= 1 - yes_ask)!
        if not tr_y:
            return 0, 0.0, 0.0, 0.0
        return len(tr_y), 100.0 * np.mean(tr_y), 100.0 * np.mean(tr_no_tak), 100.0 * np.mean(tr_no_mak)

    for lo, hi in [(0.01, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.35), (0.35, 0.55), (0.55, 0.80), (0.80, 0.99)]:
        tn, tw, _, tnm = cal_bucket(train_days, lo, hi)
        on, ow, ont, onm = cal_bucket(oos_days, lo, hi)
        print(f"[{lo:4.2f}, {hi:4.2f})    | {tn:5d} {tw:6.2f}% {tnm:+10.2f}c | {on:5d} {ow:7.2f}% {ont:+9.2f}c {onm:+9.2f}c")

    # Test pure OOS Favorite-Longshot Maker-Verified Fade on Weather (28 independent days!)
    def run_flb_weather(ya_lo: float, ya_hi: float, exec_mode: str = "maker_verified", stake: float = 100.0):
        trades = []
        for r in oos_recs:
            y, mo, d = map(int, r["day"].split("-"))
            ts = int(datetime(y, mo, d, 15, 0, 0, tzinfo=timezone.utc).timestamp())
            for c in r["contracts"]:
                px = exec_px(candle_at_utc(c["candles"], ts))
                if not px or px["ya"] is None or px["na"] is None or px["spread"] > 0.12:
                    continue
                if not (ya_lo <= px["ya"] < ya_hi):
                    continue
                won_no = not c["result_yes"]
                if exec_mode == "taker":
                    price = px["na"]
                    fee = kalshi_taker_fee_per_contract(price)
                else:
                    # Maker buys NO passively at no_bid (= 1 - yes_ask) -> filled ONLY if future candle crosses!
                    price = px["nb"]
                    fee = 0.0
                    fut = [fc for fc in c["candles"] if fc["ts"] > px["ts"]]
                    filled = any(
                        (fc["yb"] is not None and (1.0 - fc["yb"]) <= price + 1e-9) or
                        (fc["p"] is not None and (1.0 - fc["p"]) <= price + 1e-9 and fc["v"] > 0)
                        for fc in fut
                    )
                    if not filled:
                        continue
                if price <= 0.01 or price >= 0.99:
                    continue
                n_c = stake / (price + fee)
                trades.append({"day": r["day"], "cost": stake, "pnl": n_c * ((1.0 if won_no else 0.0) - price - fee)})
        return trades

    # Test STRICT ASOS Already-Exceeded Bracket Sweep across ALL daytime hours (11..18 local!)
    def run_asos_exceeded_sweep(margin_f: float = 2.0, exec_mode: str = "taker", stake: float = 100.0):
        trades = []
        for r in oos_recs:
            tz = ZoneInfo(r["tz"])
            y, mo, d = map(int, r["day"].split("-"))
            seen_tks = set()
            for lh in range(11, 19):
                pts = [(h, t) for h, t in r["asos"] if h <= lh - 0.17]
                if not pts:
                    continue
                obs_max = max(t for _, t in pts)
                ts = int(datetime(y, mo, d, lh, 0, 0, tzinfo=tz).astimezone(timezone.utc).timestamp())
                for c in r["contracts"]:
                    if c["ticker"] in seen_tks:
                        continue
                    lo, hi = c["bounds"]
                    # Bracket ceiling is STRICTLY below already-observed ASOS high by >= margin_f!
                    if hi <= obs_max - margin_f:
                        px = exec_px(candle_at_utc(c["candles"], ts))
                        if not px or px["na"] is None:
                            continue
                        price = px["na"] if exec_mode == "taker" else px["nb"]
                        fee = kalshi_taker_fee_per_contract(price) if exec_mode == "taker" else 0.0
                        # Only trade if market still leaves >= 2c profit on the table (no_ask <= 0.97)
                        if 0.05 <= price <= 0.97 and (1.0 - price - fee) >= 0.02:
                            seen_tks.add(c["ticker"])
                            n_c = stake / (price + fee)
                            won_no = not c["result_yes"]
                            trades.append({"day": r["day"], "cost": stake, "pnl": n_c * ((1.0 if won_no else 0.0) - price - fee)})
        return trades

    results = [
        evaluate_trades(run_zl_forecast("nbs_prev18", 22, True, "taker", 0.05), "ZL1a: Prev18Z NBS+GFS+5Mod | Taker (22Z, e>5c)"),
        evaluate_trades(run_zl_forecast("nbs_prev18", 22, True, "maker_verified", 0.05), "ZL1b: Prev18Z NBS+GFS+5Mod | Maker-Verif (22Z)"),
        evaluate_trades(run_zl_forecast("nbs_06z", 13, False, "taker", 0.05), "ZL2a: 06Z NBS+GFS MOS | Taker (13Z, e>5c)"),
        evaluate_trades(run_zl_forecast("nbs_06z", 13, False, "taker", 0.08), "ZL2b: 06Z NBS+GFS MOS | Taker (13Z, e>8c)"),
        evaluate_trades(run_zl_forecast("nbs_06z", 13, False, "maker_verified", 0.05), "ZL2c: 06Z NBS+GFS MOS | Maker-Verif (13Z)"),
        evaluate_trades(run_zl_forecast("nbs_12z", 15, False, "taker", 0.05), "ZL3a: 12Z NBS+GFS MOS | Taker (15Z, e>5c)"),
        evaluate_trades(run_zl_forecast("nbs_12z", 15, False, "taker", 0.08), "ZL3b: 12Z NBS+GFS MOS | Taker (15Z, e>8c)"),
        evaluate_trades(run_zl_forecast("nbs_12z", 15, False, "maker_verified", 0.05), "ZL3c: 12Z NBS+GFS MOS | Maker-Verif (15Z)"),
        evaluate_trades(run_zl_forecast("nbs_12z", 15, False, "maker_verified", 0.05, only_no=True), "ZL3d: 12Z NBS+GFS MOS | Maker NO-Only (15Z)"),
        evaluate_trades(run_flb_weather(0.01, 0.10, "maker_verified"), "FLB1: Weather Maker Fade YES [1-10c] (OOS)"),
        evaluate_trades(run_flb_weather(0.01, 0.20, "maker_verified"), "FLB2: Weather Maker Fade YES [1-20c] (OOS)"),
        evaluate_trades(run_flb_weather(0.01, 0.20, "taker"), "FLB3: Weather Taker Buy NO vs [1-20c] (OOS)"),
        evaluate_trades(run_asos_exceeded_sweep(2.0, "taker"), "ASOS1: Already-Exceeded Bracket Sweep (Taker)"),
        evaluate_trades(run_asos_exceeded_sweep(1.5, "taker"), "ASOS2: Already-Exceeded >1.5F Sweep (Taker)"),
    ]
    print_table(results, "ZERO-LOOKAHEAD KALSHI WEATHER (TIMESTAMPED NWS NBS/GFS + FLB + ASOS SWEEP) — STRICT OOS (28d)")
    with open(os.path.join(DATA_DIR, "results_weather_zero_lookahead.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
