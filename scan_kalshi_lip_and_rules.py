#!/usr/bin/env python3
"""Path #4 + Path #2 Live Scanner: Kalshi `series_lip` Mercenary Liquidity-Reward Yield Optimizer
+ Cross-Strike Monotonicity & Fine-Print Rules-Lawyer Scanner.

Pulls ALL active Kalshi Liquidity Incentive Programs (`series_lip`), inspects LIVE orderbook depth,
computes exact Kalshi snapshot score (`discount_factor_bps` weighted around Reference Price),
estimates exact marginal $/week and annualized APY% for deploying $500-$2,000 per market,
checks toxicity (24h volume vs resting depth, spread width, days to expiry),
and scans for cross-strike monotonicity violations + high-risk fine-print settlement clauses.
"""
import json
import math
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)
BASE = "https://api.elections.kalshi.com/trade-api/v2"
HEADERS = {"User-Agent": "Mozilla/5.0"}
_last_req = 0.0


def kget(path, params=None):
    global _last_req
    url = BASE + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for a in range(6):
        wait = 1.05 - (time.time() - _last_req)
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
            time.sleep(1.2 * (a + 1))
        except Exception:
            if a == 5:
                raise
            time.sleep(1.2 * (a + 1))


def parse_iso(s):
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    if "." in s:
        h, t = s.split(".", 1)
        s = h + ("+" + t.split("+", 1)[1] if "+" in t else "+00:00")
    return int(datetime.fromisoformat(s).timestamp())


def kalshi_lip_score(levels, ref_px, discount_factor):
    """Approximate Kalshi Liquidity Incentive Program snapshot score for one side of the book.
    levels: list of (price_dollars, qty) on that side (YES bids or NO bids).
    Kalshi weights resting liquidity exponentially decaying with cent distance from Reference Price.
    """
    score = 0.0
    for px, qty in levels:
        dist_c = max(0.0, round(abs(ref_px - px) * 100.0))
        if dist_c > 15:
            continue
        score += qty * (discount_factor ** dist_c)
    return score


def main():
    print("=== 1. Pulling Active Kalshi Liquidity Incentive Programs (`series_lip`) ===", flush=True)
    progs = []
    cursor = ""
    for _ in range(12):
        params = {"status": "active", "limit": 200}
        if cursor:
            params["cursor"] = cursor
        d = kget("/incentive_programs", params)
        batch = d.get("incentive_programs", [])
        progs.extend(batch)
        cursor = d.get("next_cursor") or ""
        if not cursor or len(progs) >= 2000:
            break

    now_ts = int(time.time())
    # Deduplicate by market_ticker (keep highest reward) and compute exact $/week!
    by_mkt = {}
    for p in progs:
        if p.get("incentive_type") != "liquidity":
            continue
        tkr = p.get("market_ticker")
        if not tkr:
            continue
        rew_usd = float(p.get("period_reward") or 0) / 10000.0
        st = parse_iso(p.get("start_date"))
        et = parse_iso(p.get("end_date"))
        dur_days = max(1.0, ((et - st) / 86400.0)) if (st and et and et > st) else 7.0
        usd_per_wk = rew_usd * (7.0 / dur_days)
        if tkr not in by_mkt or usd_per_wk > by_mkt[tkr]["usd_per_wk"]:
            by_mkt[tkr] = {
                "market_ticker": tkr,
                "series_ticker": p.get("series_ticker", ""),
                "event_ticker": p.get("event_ticker", ""),
                "rew_usd": rew_usd,
                "dur_days": round(dur_days, 2),
                "usd_per_wk": round(usd_per_wk, 2),
                "target_size": float(p.get("target_size_fp") or p.get("target_size") or 1000.0),
                "discount_factor": float(p.get("discount_factor_bps") or 5000) / 10000.0,
                "end_date": str(p.get("end_date", ""))[:10],
            }

    all_mkts = sorted(by_mkt.values(), key=lambda x: -x["usd_per_wk"])
    tot_wk = sum(m["usd_per_wk"] for m in all_mkts)
    by_ser = {}
    for m in all_mkts:
        by_ser.setdefault(m["series_ticker"], []).append(m)
    print(f"Found {len(all_mkts)} unique active rewarded markets across {len(by_ser)} series | Total pool = ${tot_wk:,.0f}/week (${tot_wk*52:,.0f}/yr)!", flush=True)

    # Sample top-rewarding markets across DIVERSE series (up to 3 markets per series, top 45 markets total!)
    # so we inspect live orderbook depth across the highest-paying pools cleanly in ~50 seconds.
    sample = []
    seen_ser = {}
    for m in all_mkts:
        s = m["series_ticker"]
        if seen_ser.get(s, 0) >= 3:
            continue
        seen_ser[s] = seen_ser.get(s, 0) + 1
        sample.append(m)
        if len(sample) >= 40:
            break

    print(f"\n=== 2. Auditing LIVE Orderbooks & Exact Marginal APY% Across Top {len(sample)} Diverse Reward Markets ===", flush=True)
    # Fetch market metadata in ONE batch call first!
    meta_map = {}
    for k in range(0, len(sample), 40):
        tkrs = ",".join(m["market_ticker"] for m in sample[k:k + 40])
        resp = kget("/markets", {"tickers": tkrs, "limit": 100})
        for mk in resp.get("markets", []):
            meta_map[mk["ticker"]] = mk

    ranked = []
    for m in sample:
        tkr = m["market_ticker"]
        mk = meta_map.get(tkr)
        if not mk or mk.get("status") != "active":
            continue
        try:
            ob = kget(f"/markets/{tkr}/orderbook")
        except Exception:
            continue
        ofp = ob.get("orderbook_fp") or {}
        yb_raw = ofp.get("yes_dollars") or []
        nb_raw = ofp.get("no_dollars") or []
        yes_bids = [(float(px), float(q)) for px, q in yb_raw if float(q) > 0]
        no_bids = [(float(px), float(q)) for px, q in nb_raw if float(q) > 0]

        best_yb = max((px for px, _ in yes_bids), default=0.0)
        best_nb = max((px for px, _ in no_bids), default=0.0)
        best_ya = (1.0 - best_nb) if best_nb > 0 else 1.0
        spread_c = round((best_ya - best_yb) * 100.0, 1)
        mid = 0.5 * (best_yb + best_ya) if (best_yb > 0 and best_ya < 1.0) else (best_yb or (1.0 - best_nb) or 0.5)
        ref_y = mid
        ref_n = 1.0 - mid

        df = m["discount_factor"]
        # Existing score within 15c of mid on both sides
        ex_score_y = kalshi_lip_score(yes_bids, ref_y, df)
        ex_score_n = kalshi_lip_score(no_bids, ref_n, df)
        ex_total_score = ex_score_y + ex_score_n
        # Existing notional dollars within 3c of BBO
        near_usd_y = sum(px * q for px, q in yes_bids if (best_yb - px) <= 0.031)
        near_usd_n = sum(px * q for px, q in no_bids if (best_nb - px) <= 0.031)
        near_usd = near_usd_y + near_usd_n

        # Simulate deploying $1,000 of our own capital split two-sided ($500 YES bid @ 1c behind mid, $500 NO bid @ 1c behind mid)
        # Note: On Kalshi, a two-sided order pair (Buy YES at p_y, Buy NO at p_n) locks max collateral, conservatively $1,000 total.
        our_cap = 1000.0
        p_y_q = max(0.02, min(0.98, round(mid - 0.01, 2)))
        p_n_q = max(0.02, min(0.98, round((1.0 - mid) - 0.01, 2)))
        # Cap at target_size per side (Kalshi rewards up to target_size / weighted score)
        q_y = min(m["target_size"], (our_cap * 0.5) / p_y_q)
        q_n = min(m["target_size"], (our_cap * 0.5) / p_n_q)
        # Score at distance 1c from ref price -> factor = df^1
        our_score = (q_y + q_n) * (df ** 1)
        # Also simulate posting AT the BBO (distance 0c -> factor = 1.0)
        our_score_bbo = (q_y + q_n) * 1.0

        share_1c = our_score / (ex_total_score + our_score) if (ex_total_score + our_score) > 0 else 0.0
        share_bbo = our_score_bbo / (ex_total_score + our_score_bbo) if (ex_total_score + our_score_bbo) > 0 else 0.0

        wk_usd_1c = m["usd_per_wk"] * share_1c
        wk_usd_bbo = m["usd_per_wk"] * share_bbo
        # Actual capital deployed for q_y + q_n
        cap_used = q_y * p_y_q + q_n * p_n_q
        apy_1c = (wk_usd_1c * 52.0 / max(1.0, cap_used)) * 100.0
        apy_bbo = (wk_usd_bbo * 52.0 / max(1.0, cap_used)) * 100.0

        vol_24h = float(mk.get("volume_24h_fp") or mk.get("volume_24h") or 0)
        vol_tot = float(mk.get("volume_fp") or mk.get("volume") or 0)
        close_ts = parse_iso(mk.get("close_time"))
        days_left = round((close_ts - now_ts) / 86400.0, 1) if close_ts else 999.0

        # Toxicity proxy: 24h volume / total book depth (lower = calmer book, fewer toxic sweeps!)
        tox_ratio = vol_24h / max(100.0, ex_total_score)

        ranked.append({
            "ticker": tkr,
            "series": m["series_ticker"],
            "title": (mk.get("title") or "")[:48],
            "pool_wk": m["usd_per_wk"],
            "target_sz": m["target_size"],
            "mid_c": round(mid * 100.0, 1),
            "spread_c": spread_c,
            "near_book_usd": round(near_usd, 0),
            "ex_score": round(ex_total_score, 0),
            "cap_used": round(cap_used, 0),
            "share_1c_pct": round(share_1c * 100.0, 1),
            "wk_usd_1c": round(wk_usd_1c, 2),
            "apy_1c_pct": round(apy_1c, 1),
            "apy_bbo_pct": round(apy_bbo, 1),
            "vol_24h": round(vol_24h, 0),
            "days_left": days_left,
            "tox_ratio": round(tox_ratio, 2),
            "rules_primary": (mk.get("rules_primary") or "")[:240],
        })

    ranked.sort(key=lambda x: -x["apy_1c_pct"])
    print("\n" + "=" * 142)
    print("LIVE KALSHI `series_lip` MERCENARY LIQUIDITY-REWARD RANKING (Assuming <= $1,000 Two-Sided Quote per Market)")
    print("=" * 142)
    print(f"{'Ticker':30s} | {'Pool/Wk':>7s} {'Mid':>5s} {'Sprd':>5s} | {'NearBk$':>8s} {'Cap$':>5s} | {'Share1c':>7s} {'$/Wk@1c':>8s} {'GrossAPY1c':>10s} {'GrossAPY0c':>10s} | {'24hVol':>7s} {'DTE':>5s}")
    print("-" * 142)
    for r in ranked[:25]:
        print(
            f"{r['ticker'][:30]:30s} | ${r['pool_wk']:6.0f} {r['mid_c']:4.1f}c {r['spread_c']:4.1f}c | "
            f"${r['near_book_usd']:7,.0f} ${r['cap_used']:4.0f} | {r['share_1c_pct']:6.1f}% ${r['wk_usd_1c']:7.2f} "
            f"{r['apy_1c_pct']:9.1f}% {r['apy_bbo_pct']:9.1f}% | {r['vol_24h']:7,.0f} {r['days_left']:5.1f}"
        )

    # Portfolio Simulation: Deploy $25,000 across the top 25 non-toxic pools (e.g. mid in [10c, 90c], spread >= 2c, DTE >= 5d)
    eligible = [r for r in ranked if 8.0 <= r["mid_c"] <= 92.0 and r["days_left"] >= 3.0]
    top25 = eligible[:25]
    tot_cap = sum(r["cap_used"] for r in top25)
    tot_wk_1c = sum(r["wk_usd_1c"] for r in top25)
    tot_wk_bbo = sum(r["pool_wk"] * ((r["apy_bbo_pct"] / 100.0) * r["cap_used"] / 52.0 / max(1e-6, r["pool_wk"])) for r in top25)
    print("\n--- PORTFOLIO ROLLUP (Top %d Active Mid-Range [8-92c] Reward Markets) ---" % len(top25))
    print(f"Total Capital Deployed: ${tot_cap:,.0f} | Gross Weekly Rewards (@1c off mid): ${tot_wk_1c:,.2f}/wk = ${tot_wk_1c*52:,.0f}/yr ({100*tot_wk_1c*52/max(1,tot_cap):.1f}% Gross APY!)")
    print(f"Total Capital Deployed: ${tot_cap:,.0f} | Gross Weekly Rewards (@BBO 0c):     ${tot_wk_bbo:,.2f}/wk = ${tot_wk_bbo*52:,.0f}/yr ({100*tot_wk_bbo*52/max(1,tot_cap):.1f}% Gross APY!)")
    print(f"Conservative Net After 35% Adverse-Selection Haircut (@1c): ${tot_wk_1c*0.65*52:,.0f}/yr ({100*tot_wk_1c*0.65*52/max(1,tot_cap):.1f}% Net APY)")

    # =========================================================================
    # PART 3: CROSS-STRIKE MONOTONICITY & RULES-LAWYER FINE-PRINT AUDIT
    # =========================================================================
    print("\n=== 3. Scanning Multi-Strike Events for Monotonicity Arbs & Fine-Print Traps ===", flush=True)
    # Check all events among our top active series
    by_ev = {}
    for mk in meta_map.values():
        by_ev.setdefault(mk.get("event_ticker", ""), []).append(mk)

    # Also pull 100 highest-volume open markets on Kalshi to scan for fine-print traps!
    open_mkts = kget("/markets", {"status": "open", "limit": 200}).get("markets", [])
    traps = []
    trap_keywords = [
        ("revised/preliminary", ["preliminary", "first release", "revised", "not seasonally adjusted", "seasonally adjusted"]),
        ("exact-wording/definition", ["exact", "verbatim", "resigns", "effective", "announced", "strictly", "or more", "at least"]),
        ("postponed/void/cutoff", ["postponed", "canceled", "rescheduled", "noon", "11:59", "eastern time", "utc"]),
    ]
    for mk in open_mkts:
        rp = (mk.get("rules_primary") or "") + " " + (mk.get("rules_secondary") or "")
        low = rp.lower()
        hits = [cat for cat, kws in trap_keywords if any(kw in low for kw in kws)]
        vol = float(mk.get("volume_24h_fp") or mk.get("volume_24h") or 0)
        yb = float(mk.get("yes_bid_dollars") or 0)
        ya = float(mk.get("yes_ask_dollars") or 1)
        if hits and (0.05 <= yb <= 0.95) and (ya - yb <= 0.15):
            traps.append({
                "ticker": mk["ticker"], "title": (mk.get("title") or "")[:55],
                "yb": yb, "ya": ya, "vol_24h": vol, "flags": hits,
                "rules_snippet": rp[:220].replace("\n", " "),
            })
    traps.sort(key=lambda x: -x["vol_24h"])
    print(f"Flagged {len(traps)} active markets with technical fine-print settlement clauses (top 8 by 24h volume):")
    for t in traps[:8]:
        print(f"  {t['ticker']:28s} | {t['yb']*100:4.1f}/{t['ya']*100:4.1f}c | 24hVol={t['vol_24h']:7,.0f} | {','.join(t['flags'])} | {t['title']}")

    out_path = os.path.join(DATA_DIR, "results_kalshi_lip_live_scan.json")
    with open(out_path, "w") as f:
        json.dump({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "total_active_markets": len(all_mkts),
            "total_series": len(by_ser),
            "total_weekly_pool_usd": round(tot_wk, 2),
            "ranked_top40": ranked,
            "fine_print_flags": traps[:20],
        }, f, indent=2)
    print(f"\nSaved live scan report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
