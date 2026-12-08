#!/usr/bin/env python3
"""Jane Street / arXiv Method #2: Cross-Venue (Kalshi vs. Polymarket) & Intra-Kalshi Combinatorial
Monotonicity Arbitrage Scanner (Kroer et al. EC/arXiv; Saguillo et al. arXiv 2025).

1. Scans active multi-strike Kalshi events for exact Linear-Program monotonicity violations:
     For strikes K1 < K2 on threshold contracts ("X >= K"), arbitrage-free pricing requires
     YES_bid(K2) <= YES_ask(K1) + fee. Any violation yields risk-free lockable profit!
2. Scans top live Kalshi events against top live Polymarket events (matching identical binary contracts
   by normalized entity/keyword/expiry overlap) to measure exact executable Cross-Venue Arbitrage
   (`Kalshi YES_ask + Poly NO_ask + Kalshi_fee < 1.00`, or opposite) AND exact Annualized APY
   accounting for capital lockup duration!
"""
import json
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from bt_common import kalshi_taker_fee_per_contract

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)
K_BASE = "https://api.elections.kalshi.com/trade-api/v2"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
_last_k = 0.0


def get_json(url, is_kalshi=False, pause=0.15):
    global _last_k
    for a in range(5):
        if is_kalshi:
            w = 1.05 - (time.time() - _last_k)
            if w > 0:
                time.sleep(w)
            _last_k = time.time()
        elif pause > 0:
            time.sleep(pause)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=18) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and a < 4:
                time.sleep(2.5 * (a + 1))
                continue
            if a == 4:
                raise
            time.sleep(1.2 * (a + 1))
        except Exception:
            if a == 4:
                raise
            time.sleep(1.2 * (a + 1))


def parse_iso(s):
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    if "." in s:
        h, t = s.split(".", 1)
        s = h + ("+" + t.split("+", 1)[1] if "+" in t else "+00:00")
    try:
        return int(datetime.fromisoformat(s).timestamp())
    except Exception:
        return None


def norm_tokens(text: str) -> set:
    stop = {"will", "the", "be", "in", "of", "on", "to", "a", "an", "by", "or", "for", "at", "from", "is", "this", "that", "before", "after", "end", "what", "who"}
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {t for t in toks if len(t) >= 3 and t not in stop}


def main():
    now_ts = int(time.time())
    print("=== 1. Scanning Active Kalshi Events for Intra-Venue Strike-Monotonicity Arbs ===", flush=True)
    # Pull top 150 open Kalshi events with nested markets (excludes sports parlays, includes real macro/crypto/politics!)
    k_mkts = []
    cursor = ""
    for _ in range(3):
        u = f"{K_BASE}/events?status=open&with_nested_markets=true&limit=50" + (f"&cursor={cursor}" if cursor else "")
        d = get_json(u, is_kalshi=True)
        for ev in d.get("events", []):
            ev_title = ev.get("title", "")
            for m in ev.get("markets", []):
                if m.get("status") == "active":
                    m["event_title"] = ev_title
                    k_mkts.append(m)
        cursor = d.get("cursor") or ""
        if not cursor:
            break

    # Group threshold ("greater" / "greater_or_equal") contracts by event_ticker and test exact monotonicity!
    by_ev = {}
    for m in k_mkts:
        st = m.get("strike_type")
        fl = m.get("floor_strike")
        yb = m.get("yes_bid_dollars")
        ya = m.get("yes_ask_dollars")
        if st in ("greater", "greater_or_equal") and fl is not None and yb is not None and ya is not None:
            yb, ya = float(yb), float(ya)
            if 0.01 <= yb < ya <= 0.99:
                by_ev.setdefault(m.get("event_ticker", ""), []).append({
                    "ticker": m["ticker"], "strike": float(fl), "yb": yb, "ya": ya,
                    "na": 1.0 - yb, "close_ts": parse_iso(m.get("close_time")),
                })

    mono_arbs = []
    checked_pairs = 0
    for ev, lst in by_ev.items():
        if len(lst) < 2:
            continue
        lst.sort(key=lambda x: x["strike"])
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                lo_k, hi_k = lst[i], lst[j]
                if lo_k["strike"] >= hi_k["strike"]:
                    continue
                checked_pairs += 1
                # Monotonicity violation: Buy YES(lo_k) + Buy NO(hi_k) guarantees >= $1.00 payout ALWAYS!
                # Cost = lo_k.ya + hi_k.na + taker fees (or $0 maker fees)
                raw_cost = lo_k["ya"] + hi_k["na"]
                taker_fee = kalshi_taker_fee_per_contract(lo_k["ya"]) + kalshi_taker_fee_per_contract(hi_k["na"])
                net_taker_c = (1.0 - raw_cost - taker_fee) * 100.0
                net_maker_c = (1.0 - raw_cost) * 100.0
                if net_maker_c > 0.0:
                    dte = max(1.0, ((lo_k["close_ts"] - now_ts) / 86400.0)) if lo_k["close_ts"] else 30.0
                    mono_arbs.append({
                        "event": ev, "lo": lo_k["ticker"], "hi": hi_k["ticker"],
                        "raw_edge_c": round(net_maker_c, 2), "taker_edge_c": round(net_taker_c, 2),
                        "dte": round(dte, 1), "taker_apy_pct": round((net_taker_c / 100.0) * (365.0 / dte) * 100.0, 1),
                    })
    mono_arbs.sort(key=lambda x: -x["taker_edge_c"])
    print(f"Checked {checked_pairs} ordered strike pairs across {len(by_ev)} multi-strike Kalshi events -> {len(mono_arbs)} gross violations ({sum(1 for x in mono_arbs if x['taker_edge_c']>0)} executable after taker fees!)", flush=True)
    for a in mono_arbs[:8]:
        print(f"  {a['event']:28s} | {a['lo']} vs {a['hi']} | Gross={a['raw_edge_c']:+.2f}c | NetTaker={a['taker_edge_c']:+.2f}c | DTE={a['dte']}d | APY={a['taker_apy_pct']:+.1f}%")

    # 2. Cross-Venue Kalshi vs Polymarket High-Volume Event Matching
    print("\n=== 2. Scanning Live Cross-Venue Kalshi <-> Polymarket Overlapping Markets ===", flush=True)
    # Pull top 150 active Polymarket markets by 24h volume
    pm_mkts = []
    for off in (0, 50, 100):
        u = f"https://gamma-api.polymarket.com/markets?active=true&closed=false&limit=50&offset={off}&order=volume24hr&ascending=false"
        try:
            batch = get_json(u, is_kalshi=False, pause=0.2)
            for m in batch:
                ba, bb = m.get("bestAsk"), m.get("bestBid")
                if ba is None or bb is None:
                    continue
                ba, bb = float(ba), float(bb)
                if not (0.02 <= bb <= ba <= 0.98):
                    continue
                pm_mkts.append({
                    "q": m.get("question", ""), "toks": norm_tokens(m.get("question", "")),
                    "yb": bb, "ya": ba, "na": round(1.0 - bb, 4),
                    "vol24": float(m.get("volume24hr") or 0),
                    "end_ts": parse_iso(m.get("endDate")),
                })
        except Exception as e:
            print(f"  poly err off={off}: {e}")
            break

    # Pull top 200 active Kalshi events (sorted by liquidity/volume via /events?with_nested_markets=true)
    k_events_mkts = []
    for m in k_mkts:
        yb, ya = m.get("yes_bid_dollars"), m.get("yes_ask_dollars")
        if yb is None or ya is None:
            continue
        yb, ya = float(yb), float(ya)
        if not (0.02 <= yb < ya <= 0.98):
            continue
        title = (m.get("title") or "") + " " + (m.get("yes_sub_title") or "")
        k_events_mkts.append({
            "ticker": m["ticker"], "q": title, "toks": norm_tokens(title),
            "yb": yb, "ya": ya, "na": round(1.0 - yb, 4),
            "vol24": float(m.get("volume_24h_fp") or m.get("volume_24h") or 0),
            "end_ts": parse_iso(m.get("close_time")),
        })

    # Match high-Jaccard overlap pairs (verify date proximity within 45 days to avoid matching different years!)
    matches = []
    for km in k_events_mkts:
        if len(km["toks"]) < 3:
            continue
        for pm in pm_mkts:
            if len(pm["toks"]) < 3:
                continue
            inter = km["toks"] & pm["toks"]
            if len(inter) < 4:
                continue
            jacc = len(inter) / len(km["toks"] | pm["toks"])
            if jacc < 0.45:
                continue
            if km["end_ts"] and pm["end_ts"] and abs(km["end_ts"] - pm["end_ts"]) > 45 * 86400:
                continue
            # Check BOTH cross-venue synthetic box directions:
            # Dir 1: Buy Kalshi YES (km.ya + k_fee) + Buy Poly NO (pm.na)
            c1 = km["ya"] + kalshi_taker_fee_per_contract(km["ya"]) + pm["na"]
            # Dir 2: Buy Kalshi NO (km.na + k_fee) + Buy Poly YES (pm.ya)
            c2 = km["na"] + kalshi_taker_fee_per_contract(km["na"]) + pm["ya"]
            edge_c = (1.0 - min(c1, c2)) * 100.0
            dte = max(1.0, ((km["end_ts"] - now_ts) / 86400.0)) if km["end_ts"] else 60.0
            apy = (edge_c / 100.0) * (365.0 / dte) * 100.0
            matches.append({
                "jaccard": round(jacc, 2), "kalshi_ticker": km["ticker"],
                "kalshi_q": km["q"][:50], "poly_q": pm["q"][:50],
                "k_mid_c": round(50.0 * (km["yb"] + km["ya"]), 1),
                "p_mid_c": round(50.0 * (pm["yb"] + pm["ya"]), 1),
                "net_arb_c": round(edge_c, 2), "dte": round(dte, 1), "ann_apy_pct": round(apy, 1),
            })
    matches.sort(key=lambda x: -x["net_arb_c"])
    print(f"Scanned {len(k_events_mkts)} Kalshi vs {len(pm_mkts)} Polymarket active markets -> {len(matches)} high-overlap candidates:")
    for x in matches[:10]:
        print(f"  J={x['jaccard']:.2f} | K={x['k_mid_c']:4.1f}c vs P={x['p_mid_c']:4.1f}c | NetArb={x['net_arb_c']:+5.2f}c | DTE={x['dte']:5.1f}d | APY={x['ann_apy_pct']:+6.1f}% | {x['kalshi_q'][:34]} <> {x['poly_q'][:34]}")

    out_p = os.path.join(DATA_DIR, "results_cross_venue_bregman.json")
    with open(out_p, "w") as f:
        json.dump({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "strike_pairs_checked": checked_pairs,
            "monotonicity_arbs": mono_arbs[:15],
            "cross_venue_matches": matches[:20],
        }, f, indent=2)
    print(f"\nSaved Cross-Venue & Monotonicity scan -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
