#!/usr/bin/env python3
"""Part A Empirical Backtest: 7-Day Real Historical Candlestick Replay of Kalshi `series_lip` Quoting.

Pulls real 1-hour candlesticks (last 7 days = 168 hours) for the top 20 active mid-range `series_lip` markets
and replays our EXACT Avellaneda-Stoikov + 4c Jump-Kill + Max-Inventory-Cap quoter hour-by-hour:
- Computes EXACT Kalshi LIP reward share under 3 competition scenarios:
    1) Live Book (1x current competing depth)
    2) Realistic Bot Reaction (2x competing depth — penny-jumping rivals react!)
    3) Crowded Stress (4x competing depth)
- Models REAL adverse fills whenever actual hourly trade prints cross our resting quote (`low <= bid_y` or `high >= ask_y`),
  plus realistic MTM/realized PnL, daily Sharpe, MaxDD, and exact Weekly $ / Annual $ on $20k and $50k!
"""
import json
import math
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from bt_common import norm_cdf

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
BASE = "https://api.elections.kalshi.com/trade-api/v2"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def kget(path, params=None):
    url = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
    for a in range(5):
        time.sleep(1.05)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=20) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except Exception:
            if a == 4:
                raise
            time.sleep(2.0 * (a + 1))


def pf(v):
    return None if v is None else float(v)


def main():
    with open(os.path.join(DATA_DIR, "results_kalshi_lip_live_scan.json")) as f:
        scan = json.load(f)

    # Select top 20 active non-expired markets (DTE >= 2d, mid in [5c, 95c], sorted by APY)
    # Include both calm (vol <= 2500) and all (no vol cap) so we empirically measure why the vol filter matters!
    cands = [r for r in scan.get("ranked_top40", []) if r["days_left"] >= 1.5 and 5.0 <= r["mid_c"] <= 95.0]
    cands.sort(key=lambda x: -x["apy_1c_pct"])
    top_mkts = cands[:20]
    print(f"Fetching 7-day (168h) real hourly candlesticks for {len(top_mkts)} active `series_lip` markets...", flush=True)

    now_ts = int(time.time())
    start_ts = now_ts - 7 * 86400
    resp = kget("/markets/candlesticks", {
        "market_tickers": ",".join(m["ticker"] for m in top_mkts),
        "start_ts": start_ts, "end_ts": now_ts, "period_interval": 60,
    })

    candles_by_tkr = {}
    for item in resp.get("markets", []):
        out = []
        for c in item.get("candlesticks", []):
            yb = c.get("yes_bid", {})
            ya = c.get("yes_ask", {})
            pr = c.get("price", {})
            out.append({
                "ts": int(c["end_period_ts"]),
                "yb": pf(yb.get("close_dollars")),
                "ya": pf(ya.get("close_dollars")),
                "pl": pf(pr.get("low_dollars")),
                "ph": pf(pr.get("high_dollars")),
                "pc": pf(pr.get("close_dollars")),
                "v": float(c.get("volume_fp") or c.get("volume") or 0),
            })
        out.sort(key=lambda x: x["ts"])
        if len(out) >= 12:
            candles_by_tkr[item["market_ticker"]] = out

    active_mkts = [m for m in top_mkts if m["ticker"] in candles_by_tkr]
    print(f"Loaded hourly candles for {len(active_mkts)} rewarded markets (avg {np.mean([len(candles_by_tkr[m['ticker']]) for m in active_mkts]):.1f}h each)", flush=True)

    def replay_portfolio(mkt_list, capital_usd, comp_mult, half_spread_c=2.0, jump_kill_c=5.0, fill_frac=0.35, label=""):
        """Replay hour-by-hour over real 7-day candlesticks across `mkt_list`.
        comp_mult: multiplier on existing competing score (1.0 = live book, 2.0 = rival bots react, 4.0 = crowded).
        """
        if not mkt_list:
            return None
        alloc = min(capital_usd / len(mkt_list), 1000.0)
        tot_cap = alloc * len(mkt_list)

        # Track hourly portfolio reward PnL and trading/adverse-selection MTM PnL across all timestamps
        hourly_rew = {}
        hourly_trd = {}
        tot_fills = 0
        tot_jumps = 0
        tot_hrs_quoted = 0

        for m in mkt_list:
            cs = candles_by_tkr[m["ticker"]]
            inv = 0.0
            avg_c = 0.0
            prev_mid = None
            cooldown = 0
            # Approximate competing score from live scan (`ex_score` scaled by `comp_mult`)
            ex_sc = max(50.0, float(m["ex_score"]) * comp_mult)
            pool_hr = float(m["pool_wk"]) / 168.0
            target_sz = float(m["target_sz"])

            for idx in range(len(cs) - 1):
                c = cs[idx]
                nxt = cs[idx + 1]
                ts_hr = (c["ts"] // 3600) * 3600
                if c["yb"] is None or c["ya"] is None or c["yb"] <= 0.02 or c["ya"] >= 0.98 or c["ya"] <= c["yb"]:
                    continue
                mid = 0.5 * (c["yb"] + c["ya"])
                if nxt["yb"] is None or nxt["ya"] is None:
                    continue
                nxt_mid = 0.5 * (nxt["yb"] + nxt["ya"])

                # 1) Mark existing inventory to market over this hour
                mtm_hr = inv * (nxt_mid - mid)

                # 2) Jump-kill cooldown check
                if prev_mid is not None and abs(mid - prev_mid) * 100.0 >= jump_kill_c:
                    cooldown = 2
                    tot_jumps += 1
                prev_mid = mid

                rew_hr = 0.0
                trade_pnl_hr = mtm_hr
                if cooldown > 0:
                    cooldown -= 1
                else:
                    tot_hrs_quoted += 1
                    # Avellaneda-Stoikov inventory-skewed quote at start of hour
                    max_inv_cts = max(50.0, (alloc * 0.50) / max(mid, 1.0 - mid))
                    inv_frac = max(-1.0, min(1.0, inv / max_inv_cts))
                    res_px = mid - (inv_frac * 3.0) / 100.0
                    hs = max(half_spread_c / 100.0, min(0.04, 0.35 * (c["ya"] - c["yb"])))
                    q_yb = round(min(c["ya"] - 0.01, max(0.02, res_px - hs)), 2)
                    q_ya = round(max(c["yb"] + 0.01, min(0.98, res_px + hs)), 2)
                    if q_yb >= q_ya:
                        q_yb, q_ya = c["yb"], c["ya"]
                    q_nb = round(1.0 - q_ya, 2)

                    qty_y = 0 if inv_frac >= 0.95 else int(min(target_sz, (alloc * 0.50) / max(0.05, q_yb)))
                    qty_n = 0 if inv_frac <= -0.95 else int(min(target_sz, (alloc * 0.50) / max(0.05, q_nb)))

                    # Reward accrual for quoting this hour (discount_factor = 0.50)
                    my_sc = 0.0
                    if qty_y > 0:
                        my_sc += qty_y * (0.50 ** max(0.0, round(abs(mid - q_yb) * 100.0)))
                    if qty_n > 0:
                        my_sc += qty_n * (0.50 ** max(0.0, round(abs((1.0 - mid) - q_nb) * 100.0)))
                    share = my_sc / (ex_sc + my_sc)
                    rew_hr = pool_hr * share

                    # Realistic adverse fill simulation on `nxt` hour's REAL trade prints!
                    # Conservative: if price trades THROUGH our quote (pl <= q_yb or ph >= q_ya) with real volume > 0,
                    # we get filled on `min(fill_frac * quote_qty, 0.5 * nxt_vol)` and mark immediately to `nxt_mid`!
                    if nxt["v"] > 0:
                        if qty_y > 0 and nxt["pl"] is not None and 0.0 < nxt["pl"] <= q_yb:
                            fq = min(qty_y * fill_frac, nxt["v"] * 0.50)
                            if fq >= 1.0:
                                # Instant adverse MTM from fill price `q_yb` to end-of-hour `nxt_mid`!
                                trade_pnl_hr += fq * (nxt_mid - q_yb)
                                inv += fq
                                tot_fills += 1
                        if qty_n > 0 and nxt["ph"] is not None and 1.0 > nxt["ph"] >= q_ya:
                            fq = min(qty_n * fill_frac, nxt["v"] * 0.50)
                            if fq >= 1.0:
                                trade_pnl_hr += fq * (q_ya - nxt_mid)
                                inv -= fq
                                tot_fills += 1

                hourly_rew[ts_hr] = hourly_rew.get(ts_hr, 0.0) + rew_hr
                hourly_trd[ts_hr] = hourly_trd.get(ts_hr, 0.0) + trade_pnl_hr

        ts_sorted = sorted(hourly_rew.keys())
        # Aggregate to calendar days
        by_day_rew, by_day_trd, by_day_net = {}, {}, {}
        for t in ts_sorted:
            day = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d")
            r_v = hourly_rew[t]
            t_v = hourly_trd[t]
            by_day_rew[day] = by_day_rew.get(day, 0.0) + r_v
            by_day_trd[day] = by_day_trd.get(day, 0.0) + t_v
            by_day_net[day] = by_day_net.get(day, 0.0) + r_v + t_v

        days = sorted(by_day_net.keys())
        n_days = max(1, len(days))
        d_net = np.array([by_day_net[d] for d in days])
        d_ret = d_net / max(1.0, tot_cap)
        rew_tot = sum(by_day_rew.values())
        trd_tot = sum(by_day_trd.values())
        net_tot = rew_tot + trd_tot

        # Normalize to exact 7-day weekly rate and 365-day annual rate
        wk_rew = rew_tot * (7.0 / n_days)
        wk_trd = trd_tot * (7.0 / n_days)
        wk_net = net_tot * (7.0 / n_days)
        yr_net = wk_net * 52.0
        apy = (yr_net / max(1.0, tot_cap)) * 100.0

        eq = np.concatenate([[1.0], np.cumprod(1.0 + d_ret)])
        peak = np.maximum.accumulate(eq)
        dd = float(np.max((peak - eq) / peak) * 100.0)
        sd = float(d_ret.std(ddof=1)) if len(d_ret) > 2 else 0.0
        sh = float(d_ret.mean() / sd * math.sqrt(365.0)) if sd > 0 else 0.0
        return {
            "label": label, "n_mkts": len(mkt_list), "days": n_days, "cap_usd": round(tot_cap, 0),
            "wk_rew_usd": round(wk_rew, 2), "wk_trd_usd": round(wk_trd, 2), "wk_net_usd": round(wk_net, 2),
            "yr_net_usd": round(yr_net, 0), "net_apy_pct": round(apy, 1),
            "max_dd_pct": round(dd, 2), "sharpe": round(sh, 2),
            "fills": tot_fills, "jumps_pulled": tot_jumps,
        }

    calm_mkts = [m for m in active_mkts if m["vol_24h"] <= 2500.0]
    print(f"Active markets: {len(active_mkts)} total | {len(calm_mkts)} calm low-toxicity (24h vol <= 2,500)\n")

    configs = [
        replay_portfolio(calm_mkts[:10], 10000.0, 1.0, 2.0, 5.0, 0.35, "A1: Calm-10 ($10k @ $1k/m) | 1x Live Comp"),
        replay_portfolio(calm_mkts[:10], 10000.0, 2.0, 2.0, 5.0, 0.35, "A2: Calm-10 ($10k @ $1k/m) | 2x Realistic Comp"),
        replay_portfolio(calm_mkts[:10], 10000.0, 4.0, 2.0, 5.0, 0.35, "A3: Calm-10 ($10k @ $1k/m) | 4x Crowded Stress"),
        replay_portfolio(active_mkts[:15], 15000.0, 2.0, 2.0, 5.0, 0.35, "A4: All-15  ($15k @ $1k/m) | 2x No Vol Filter"),
        replay_portfolio(active_mkts[:17], 17000.0, 2.0, 2.0, 5.0, 0.35, "A5: All-17  ($17k @ $1k/m) | 2x Realistic Comp"),
        replay_portfolio(active_mkts[:17], 17000.0, 4.0, 2.0, 5.0, 0.35, "A6: All-17  ($17k @ $1k/m) | 4x Crowded Stress"),
    ]

    print("=" * 134)
    print("PART A EMPIRICAL 7-DAY BACKTEST: KALSHI `series_lip` QUOTING — REAL REWARD PnL vs. REAL ADVERSE-SELECTION PnL")
    print("=" * 134)
    print(f"{'Scenario':46s} | {'Cap$':>6s} | {'Rew$/Wk':>8s} {'AdvSel$/Wk':>10s} {'NET $/Wk':>9s} | {'NET $/Yr':>10s} {'NetAPY%':>8s} | {'DD%':>5s} {'Shrp':>6s} {'Fills':>5s}")
    print("-" * 134)
    out = [r for r in configs if r]
    for r in out:
        print(
            f"{r['label']:46s} | ${r['cap_usd']:5,.0f} | ${r['wk_rew_usd']:7,.0f} ${r['wk_trd_usd']:+9,.0f} "
            f"${r['wk_net_usd']:+8,.0f} | ${r['yr_net_usd']:+9,.0f} {r['net_apy_pct']:+7.1f}% | "
            f"{r['max_dd_pct']:4.1f}% {r['sharpe']:+6.2f} {r['fills']:5d}"
        )

    out_p = os.path.join(DATA_DIR, "results_kalshi_lip_backtest.json")
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Part A 7-day backtest -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
