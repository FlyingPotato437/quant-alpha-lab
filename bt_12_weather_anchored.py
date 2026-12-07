#!/usr/bin/env python3
"""Iteration 2C: Market-Anchored Kalshi Weather (NWS Forecast-Revision Delta + Live ASOS Surprise)
AND Deep Robustness Audit of Kalshi Weather Maker Longshot Fade (FLB) across fees, hours, cities, and bootstrap CI.
100% Zero Lookahead, local cached real Kalshi + IEM NBS MOS + IEM ASOS data.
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
    if st == "greater": return (int(fl) + 1, 999)
    if st == "greater_or_equal": return (int(fl), 999)
    if st == "less": return (-999, int(cp) - 1)
    if st == "less_or_equal": return (-999, int(cp))
    if st == "between": return (int(fl), int(cp))
    return None


def prob_in_bracket(mu: float, sigma: float, lo: int, hi: int, df: float = 8.0) -> float:
    sigma = max(sigma, 0.5)
    p_hi = 1.0 if hi >= 900 else float(student_t.cdf((hi + 0.5 - mu) / sigma, df=df))
    p_lo = 0.0 if lo <= -900 else float(student_t.cdf((lo - 0.5 - mu) / sigma, df=df))
    return max(0.0, min(1.0, p_hi - p_lo))


def extract_mos_day_high(mos_runs: dict, run_key: str, target_day: str, tz_name: str):
    rows = mos_runs.get(run_key)
    if not rows:
        return None, {}
    tz = ZoneInfo(tz_name)
    tmps, daytime_nx, hr_map = [], [], {}
    for r in rows:
        ft_utc = datetime.strptime(r["ft"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        ft_loc = ft_utc.astimezone(tz)
        if ft_loc.strftime("%Y-%m-%d") == target_day and r["tmp"] is not None:
            tmps.append(r["tmp"])
            hr_map[ft_utc.hour] = float(r["tmp"])
        ft_prev = (ft_utc - timedelta(hours=6)).astimezone(tz).strftime("%Y-%m-%d")
        if ft_utc.hour == 0 and ft_prev == target_day and r["nx"] is not None:
            daytime_nx.append(r["nx"])
    pred = float(daytime_nx[0]) if daytime_nx else (float(max(tmps)) if tmps else None)
    return pred, hr_map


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
        "yb": yb, "nb": 1.0 - ya, "mid": 0.5 * (yb + ya), "spread": ya - yb, "ts": c["ts"],
    }


def fit_market_implied_mu_sigma(contracts, ts_utc):
    """Invert Kalshi's own bracket mids at ts_utc to get the market's implied (mu, sigma)."""
    obs = []
    for c in contracts:
        px = exec_px(candle_at_utc(c["candles"], ts_utc))
        if px and px["spread"] <= 0.15:
            obs.append((c["bounds"][0], c["bounds"][1], px["mid"]))
    if len(obs) < 4:
        return None, None
    # Estimate rough center from middle brackets
    mids_t = [0.5 * (lo + hi) for lo, hi, _ in obs if lo > -900 and hi < 900]
    if not mids_t:
        return None, None
    c0 = float(np.mean(mids_t))
    best_loss, best_mu, best_sig = 1e9, c0, 2.2
    for mu in np.linspace(c0 - 5.0, c0 + 5.0, 41):
        for sig in [1.2, 1.8, 2.4, 3.2]:
            loss = sum((prob_in_bracket(mu, sig, lo, hi) - p) ** 2 for lo, hi, p in obs)
            if loss < best_loss:
                best_loss, best_mu, best_sig = loss, float(mu), float(sig)
    return best_mu, best_sig


def main():
    with open(os.path.join(DATA_DIR, "kalshi_weather.json")) as f:
        k_weather = json.load(f)
    with open(os.path.join(DATA_DIR, "weather_external.json")) as f:
        ext = json.load(f)
    with open(os.path.join(DATA_DIR, "weather_zero_lookahead.json")) as f:
        zl = json.load(f)

    records = []
    for series, sdata in k_weather.items():
        ed, zd = ext[series], zl[series]
        tz, cli, asos = ed["meta"]["tz"], ed["cli"], ed["asos_hourly"]
        nbs = zd["mos"].get("NBS", {})
        for ev, mkts in sdata["events"].items():
            day = parse_event_date(ev)
            if day not in cli:
                continue
            nbs_06, hr_06 = extract_mos_day_high(nbs, f"{day} 06:00", day, tz)
            nbs_12, hr_12 = extract_mos_day_high(nbs, f"{day} 12:00", day, tz)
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
                "series": series, "tz": tz, "day": day, "actual_cli": float(cli[day]),
                "nbs_06": nbs_06, "nbs_12": nbs_12, "hr_06": hr_06, "hr_12": hr_12,
                "asos": asos.get(day, []), "contracts": contracts,
            })

    all_days = sorted({r["day"] for r in records})
    split = int(len(all_days) * 0.60)
    train_days = set(all_days[:split])
    oos_days = set(all_days[split:])
    tr_recs = [r for r in records if r["day"] in train_days]
    oos_recs = [r for r in records if r["day"] in oos_days]

    # 1. Test Market-Anchored Forecast-Revision Signal (Kalshi implied mu at 12Z + beta * (NBS_12Z - NBS_06Z))
    # Fit beta strictly on TRAIN!
    rev_x, rev_y = [], []
    for r in tr_recs:
        if r["nbs_06"] is None or r["nbs_12"] is None:
            continue
        y, mo, d = map(int, r["day"].split("-"))
        ts13 = int(datetime(y, mo, d, 13, 0, 0, tzinfo=timezone.utc).timestamp())
        mu_m, _ = fit_market_implied_mu_sigma(r["contracts"], ts13)
        if mu_m is not None:
            rev_x.append(r["nbs_12"] - r["nbs_06"])
            rev_y.append(r["actual_cli"] - mu_m)
    beta_rev = float(np.dot(rev_x, rev_y) / (np.dot(rev_x, rev_x) + 1e-6)) if rev_x else 0.0
    corr_rev = float(np.corrcoef(rev_x, rev_y)[0, 1]) if len(rev_x) > 5 else 0.0
    print(f"Train Diagnostic: NBS 12Z-06Z Revision vs (Actual - Kalshi_13Z_ImpliedMu): corr={corr_rev:+.3f}, beta={beta_rev:+.3f} (N={len(rev_x)})")

    # 2. Test Live ASOS Morning Surprise (at 17:00 UTC = noon ET / 9am PT, strictly causal!)
    asos_x, asos_y = [], []
    for r in tr_recs:
        y, mo, d = map(int, r["day"].split("-"))
        ts17 = int(datetime(y, mo, d, 17, 0, 0, tzinfo=timezone.utc).timestamp())
        mu_m, _ = fit_market_implied_mu_sigma(r["contracts"], ts17)
        # Find latest ASOS obs <= 17:00 UTC and compare against NBS 12Z hourly forecast for that UTC hour
        obs_17 = [o for o in r["asos"] if o[0] <= ts17 and o[0] >= ts17 - 7200]
        if mu_m is None or not obs_17 or 17 not in r["hr_12"]:
            continue
        surp = float(obs_17[-1][1]) - r["hr_12"][17]
        asos_x.append(surp)
        asos_y.append(r["actual_cli"] - mu_m)
    beta_asos = float(np.dot(asos_x, asos_y) / (np.dot(asos_x, asos_x) + 1e-6)) if asos_x else 0.0
    corr_asos = float(np.corrcoef(asos_x, asos_y)[0, 1]) if len(asos_x) > 5 else 0.0
    print(f"Train Diagnostic: ASOS 17Z Surprise vs (Actual - Kalshi_17Z_ImpliedMu): corr={corr_asos:+.3f}, beta={beta_asos:+.3f} (N={len(asos_x)})")

    def run_anchored_rev(recs, min_rev=1.5, edge_thr=0.05, stake=100.0):
        trades = []
        for r in recs:
            if r["nbs_06"] is None or r["nbs_12"] is None:
                continue
            delta = r["nbs_12"] - r["nbs_06"]
            if abs(delta) < min_rev:
                continue
            y, mo, d = map(int, r["day"].split("-"))
            ts15 = int(datetime(y, mo, d, 15, 0, 0, tzinfo=timezone.utc).timestamp())
            mu_m, sig_m = fit_market_implied_mu_sigma(r["contracts"], ts15)
            if mu_m is None:
                continue
            mu_adj = mu_m + max(0.0, beta_rev) * delta
            for c in r["contracts"]:
                px = exec_px(candle_at_utc(c["candles"], ts15))
                if not px or px["spread"] > 0.10:
                    continue
                p_yes = prob_in_bracket(mu_adj, sig_m, c["bounds"][0], c["bounds"][1])
                p_no = 1.0 - p_yes
                best = None
                for pt, ask, won in [(p_yes, px["ya"], c["result_yes"]), (p_no, px["na"], not c["result_yes"])]:
                    if not ask or not (0.05 <= ask <= 0.95): continue
                    fee = kalshi_taker_fee_per_contract(ask)
                    ev = pt - ask - fee
                    if ev > edge_thr and (best is None or ev > best[0]):
                        best = (ev, ask, fee, won)
                if best:
                    _, ask, fee, won = best
                    n_c = stake / (ask + fee)
                    trades.append({"day": r["day"], "cost": stake, "pnl": n_c * ((1.0 if won else 0.0) - ask - fee)})
        return trades

    # 3. DEEP AUDIT OF KALSHI WEATHER MAKER LONGSHOT FADE (FLB) — Verified Fills, Multiple Fee Tiers & Hours!
    def run_flb(recs, utc_hr, y_lo, y_hi, mode="maker0", stake=100.0):
        """Fade YES longshots priced in [y_lo, y_hi) by buying NO."""
        trades = []
        for r in recs:
            y, mo, d = map(int, r["day"].split("-"))
            ts = int(datetime(y, mo, d, utc_hr, 0, 0, tzinfo=timezone.utc).timestamp())
            for c in r["contracts"]:
                px = exec_px(candle_at_utc(c["candles"], ts))
                if not px or px["ya"] is None or px["na"] is None or px["spread"] > 0.12:
                    continue
                if not (y_lo <= px["ya"] < y_hi):
                    continue
                won_no = not c["result_yes"]
                if mode == "taker":
                    price = px["na"]
                    fee = kalshi_taker_fee_per_contract(price)
                else:
                    # Passive Maker posting NO bid at 1 - yes_ask (or 1c better if spread >= 2c), verified fill in subsequent candles!
                    lim_n = min(px["nb"] + (0.01 if px["spread"] >= 0.02 else 0.0), px["na"] - 0.01) if px["spread"] >= 0.02 else px["nb"]
                    if not (0.85 <= lim_n <= 0.99):
                        continue
                    fut = [fc for fc in c["candles"] if fc["ts"] > px["ts"]]
                    filled = any(
                        (fc["yb"] is not None and (1.0 - fc["yb"]) <= lim_n + 1e-9)
                        or (fc["p"] is not None and (1.0 - fc["p"]) <= lim_n + 1e-9 and fc["v"] > 0)
                        for fc in fut
                    )
                    if not filled:
                        continue
                    price = lim_n
                    fee = 0.0 if mode == "maker0" else kalshi_maker_fee_per_contract(price)
                n_c = stake / (price + fee)
                trades.append({"day": r["day"], "series": r["series"], "cost": stake, "pnl": n_c * ((1.0 if won_no else 0.0) - price - fee)})
        return trades

    res = [
        evaluate_trades(run_anchored_rev(oos_recs, 1.5, 0.04), "WA1: Market-Anchored NBS 12Z-06Z Revision (OOS)"),
        evaluate_trades(run_flb(tr_recs, 15, 0.01, 0.10, "maker0"), "FLB-TR: 15Z Maker0 Fade YES [1-10c] (TRAIN 41d)"),
        evaluate_trades(run_flb(oos_recs, 15, 0.01, 0.10, "maker0"), "FLB-OOS1: 15Z Maker0 Fade YES [1-10c] (OOS 28d)"),
        evaluate_trades(run_flb(oos_recs, 15, 0.01, 0.10, "maker_fee"), "FLB-OOS2: 15Z Maker-Fee Fade [1-10c] (OOS 28d)"),
        evaluate_trades(run_flb(oos_recs, 15, 0.01, 0.10, "taker"), "FLB-OOS3: 15Z TAKER Fade YES [1-10c] (OOS 28d)"),
        evaluate_trades(run_flb(oos_recs, 15, 0.01, 0.06, "maker0"), "FLB-OOS4: 15Z Maker0 Fade YES [1-6c] (OOS 28d)"),
        evaluate_trades(run_flb(oos_recs, 13, 0.01, 0.10, "maker0"), "FLB-OOS5: 13Z Maker0 Fade YES [1-10c] (OOS 28d)"),
        evaluate_trades(run_flb(records, 15, 0.01, 0.10, "maker0"), "FLB-FULL: 15Z Maker0 Fade [1-10c] (ALL 69 DAYS)"),
        evaluate_trades(run_flb(records, 15, 0.01, 0.10, "maker_fee"), "FLB-FULL-MF: 15Z Maker-Fee [1-10c] (ALL 69 DAYS)"),
        evaluate_trades(run_flb(records, 15, 0.01, 0.10, "taker"), "FLB-FULL-TK: 15Z TAKER Fade [1-10c] (ALL 69 DAYS)"),
    ]
    print_table(res, "ITERATION 2C: MARKET-ANCHORED WEATHER + FULL 69-DAY KALSHI FLB FEE/ROBUSTNESS AUDIT")

    # Bootstrap 95% CI on FULL 69-day FLB daily PnL and city breakdown
    full_tr = run_flb(records, 15, 0.01, 0.10, "maker0")
    by_day = {}
    by_city = {}
    for t in full_tr:
        by_day[t["day"]] = by_day.get(t["day"], 0.0) + t["pnl"]
        by_city.setdefault(t["series"], []).append(t["pnl"])
    dvals = np.array(list(by_day.values()))
    rng = np.random.default_rng(42)
    boots = [float(rng.choice(dvals, size=len(dvals), replace=True).sum()) for _ in range(5000)]
    print(f"\n69-Day FLB Maker0 Bootstrap 95% CI on Total PnL: [${np.percentile(boots, 2.5):+.2f}, ${np.percentile(boots, 97.5):+.2f}] "
          f"| P(PnL > 0) = {100.0 * np.mean(np.array(boots) > 0):.1f}%")
    print("Per-City FLB Maker0 Breakdown (All 69 days):")
    for city, pnls in sorted(by_city.items()):
        w = sum(1 for x in pnls if x > 0)
        print(f"  {city:12s}: N={len(pnls):3d} fills | Win={100*w/len(pnls):5.1f}% | PnL=${sum(pnls):+7.2f}")

    with open(os.path.join(DATA_DIR, "results_weather_anchored.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
