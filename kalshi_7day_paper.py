#!/usr/bin/env python3
"""7-Day Autonomous Live Paper-Trading Harness for Kalshi `series_lip` KKT Single-Sided Quoter.

Designed for an honest, zero-illusion 1-week live forward test against REAL Kalshi orderbooks & trade tape:
  1. Zero API keys needed (100% public Kalshi REST v2 market data).
  2. Auto-rotates every 6 hours straight from live `/incentive_programs?status=active` so expiring markets
     are cleanly exited (with real spread closeout on any leftover inventory) and fresh pools rotate in.
  3. Honest Real-Trade Adverse-Fill Engine: polls `/markets/trades?ticker=...&min_ts=...` every cycle and
     books adverse fills whenever REAL prints hit or cross our resting quotes (even if price bounces back
     between polls!), plus passive maker unwind fills when holding inventory.
  4. Exact Time-Integrated LIP Accrual: credits BOTH `1x Live Book` and `2x Rival-Bot Conservative` USD
     rewards strictly for actual online seconds (`dt` capped at 180s so laptop sleep never fakes rewards!).
  5. Boyd-Vandenberghe KKT Single-Sided Water-Filling + Cartea-Jaimungal (`vol_24h <= 1500`) Toxicity Filter
     + Feil & Nendel (arXiv Jul 2026) Logit-Space HJB Quote & 30-Min News-Jump Kill Switch.
  6. Atomic JSON checkpointing (`data/paper_7day_state.json`) + CSV telemetry (`data/paper_7day_log.csv`)
     + instant one-command scoreboard (`python3 kalshi_7day_paper.py --status`).

Usage:
  # Start a 7-day ($20k paper bankroll) live test (use `caffeinate -i` on macOS to prevent idle sleep):
  caffeinate -i python3 -u kalshi_7day_paper.py --capital 20000 --days 7

  # Check live scoreboard anytime in another terminal:
  python3 kalshi_7day_paper.py --status
"""
import argparse
import csv
import json
import math
import os
import signal
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from kalshi_lip_quoter import (
    exact_kalshi_side_score,
    exact_kalshi_side_share,
    logit,
    solve_kkt_waterfilling,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)
STATE_PATH = os.path.join(DATA_DIR, "paper_7day_state.json")
CSV_PATH = os.path.join(DATA_DIR, "paper_7day_log.csv")
BASE = "https://api.elections.kalshi.com/trade-api/v2"
HEADERS = {"User-Agent": "Mozilla/5.0"}

_STOP = False
_last_req = 0.0


def _handle_sig(signum, frame):
    global _STOP
    _STOP = True
    print("\n[SIGNAL] Graceful stop requested — saving paper checkpoint...", flush=True)


signal.signal(signal.SIGINT, _handle_sig)
signal.signal(signal.SIGTERM, _handle_sig)


def parse_iso(s: Optional[str]) -> Optional[int]:
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    if "." in s:
        h, t = s.split(".", 1)
        if "+" in t:
            s = h + "+" + t.split("+", 1)[1]
        elif "-" in t:
            s = h + "-" + t.split("-", 1)[1]
        else:
            s = h + "+00:00"
    try:
        return int(datetime.fromisoformat(s).timestamp())
    except Exception:
        return None


def kget(path: str, params: Optional[dict] = None) -> dict:
    global _last_req
    url = BASE + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        wait = 0.55 - (time.time() - _last_req)
        if wait > 0:
            time.sleep(wait)
        _last_req = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=20) as r:
                raw = r.read().decode("utf-8", "replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 4:
                time.sleep(2.5 * (attempt + 1))
                continue
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
    return {}


def get_orderbook(ticker: str) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    ob = kget(f"/markets/{ticker}/orderbook")
    ofp = ob.get("orderbook_fp") or {}
    yb = [(float(px), float(q)) for px, q in (ofp.get("yes_dollars") or []) if float(q) > 0]
    nb = [(float(px), float(q)) for px, q in (ofp.get("no_dollars") or []) if float(q) > 0]
    return yb, nb


def get_recent_trades(ticker: str, min_ts: int) -> List[dict]:
    resp = kget("/markets/trades", {"ticker": ticker, "min_ts": int(min_ts), "limit": 50})
    return resp.get("trades") or []


def discover_live_kkt_portfolio(
    capital: float,
    max_markets: int,
    max_vol_24h: float,
    comp_mult: float = 1.5,
) -> Tuple[float, Dict[str, dict]]:
    """Live scan of Kalshi `/incentive_programs?status=active` -> Cartea-Jaimungal filter -> KKT Water-Filling."""
    print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}] Auto-scanning live Kalshi `series_lip` pools...", flush=True)
    progs = []
    cursor = ""
    for _ in range(8):
        params = {"status": "active", "limit": 200}
        if cursor:
            params["cursor"] = cursor
        d = kget("/incentive_programs", params)
        batch = d.get("incentive_programs") or []
        progs.extend(batch)
        cursor = d.get("next_cursor") or ""
        if not cursor or len(progs) >= 1600:
            break

    now_ts = int(time.time())
    by_mkt = {}
    for p in progs:
        if p.get("incentive_type") != "liquidity":
            continue
        tkr = p.get("market_ticker")
        if not tkr:
            continue
        st = parse_iso(p.get("start_date"))
        et = parse_iso(p.get("end_date"))
        if et is not None and et < now_ts + 3600:
            continue  # skip reward periods ending within 1 hour
        rew_usd = float(p.get("period_reward") or 0) / 10000.0
        dur_days = max(1.0, ((et - st) / 86400.0)) if (st and et and et > st) else 7.0
        wk_usd = rew_usd * (7.0 / dur_days)
        if wk_usd < 100.0:
            continue
        if tkr not in by_mkt or wk_usd > by_mkt[tkr]["pool_wk"]:
            by_mkt[tkr] = {
                "ticker": tkr,
                "series": p.get("series_ticker", ""),
                "pool_wk": round(wk_usd, 2),
                "target_sz": float(p.get("target_size_fp") or p.get("target_size") or 1000.0),
                "discount_factor": float(p.get("discount_factor_bps") or 5000) / 10000.0,
                "end_ts": et or (now_ts + 86400 * 7),
            }

    # Diverse top 90 highest-paying pools (max 4 per series so we aren't correlated to 1 event)
    all_mkts = sorted(by_mkt.values(), key=lambda x: -x["pool_wk"])
    sample, seen_ser = [], {}
    for m in all_mkts:
        s = m["series"]
        if seen_ser.get(s, 0) >= 4:
            continue
        seen_ser[s] = seen_ser.get(s, 0) + 1
        sample.append(m)
        if len(sample) >= 90:
            break

    # Batch fetch market metadata for status, close_time, and 24h volume
    meta_map = {}
    for k in range(0, len(sample), 30):
        tkrs = ",".join(m["ticker"] for m in sample[k:k + 30])
        resp = kget("/markets", {"tickers": tkrs, "limit": 100})
        for mk in resp.get("markets") or []:
            meta_map[mk["ticker"]] = mk

    sides = []
    for m in sample:
        mk = meta_map.get(m["ticker"])
        if not mk or mk.get("status") != "active":
            continue
        close_ts = parse_iso(mk.get("close_time")) or m["end_ts"]
        if close_ts < now_ts + 6 * 3600:
            continue  # require >= 6h before market close
        vol_24h = float(mk.get("volume_24h_fp") or mk.get("volume_24h") or 0.0)
        if vol_24h > max_vol_24h:
            continue  # Cartea-Jaimungal lambda-toxicity filter!
        try:
            yb, nb = get_orderbook(m["ticker"])
        except Exception:
            continue
        best_yb = max((px for px, _ in yb), default=0.0)
        best_nb = max((px for px, _ in nb), default=0.0)
        best_ya = (1.0 - best_nb) if best_nb > 0 else 1.0
        if not (0.03 <= best_yb < best_ya <= 0.97):
            continue  # must match live quoter valid spread bounds!

        y_sc, y_q, yb_c = exact_kalshi_side_score(yb, m["target_sz"], m["discount_factor"])
        n_sc, n_q, nb_c = exact_kalshi_side_score(nb, m["target_sz"], m["discount_factor"])
        y_dep = sum(q for _, q in yb)
        n_dep = sum(q for _, q in nb)
        for sname, px_c, C0, own_dep, opp_q in [
            ("yes", yb_c, y_sc, y_dep, n_q),
            ("no", nb_c, n_sc, n_dep, y_q),
        ]:
            if not opp_q or not (4 <= px_c <= 95):
                continue
            px = px_c / 100.0
            min_q_qual = max(0.0, m["target_sz"] - own_dep)
            if min_q_qual > m["target_sz"]:
                continue
            alpha = max(0.0025, 0.000018 * vol_24h * px * (1.0 - px))
            sides.append({
                "ticker": m["ticker"], "series": m["series"], "side": sname,
                "price": px, "r_wk": 0.5 * m["pool_wk"], "pool_wk": m["pool_wk"],
                "C_comp": C0, "own_dep": own_dep, "min_q_qual": min_q_qual,
                "T_cap": m["target_sz"], "w_mult": 1.0,
                "discount_factor": m["discount_factor"],
                "alpha_wk": alpha, "vol_24h": vol_24h, "end_ts": min(m["end_ts"], close_ts),
            })

    lam_star, alloc = solve_kkt_waterfilling(sides, budget=capital, comp_mult=comp_mult)
    # Enforce exact Kalshi `own_dep + q_opt >= target_size` qualification rule!
    qualified_alloc = []
    for a in alloc:
        q = max(a["q_opt"], int(math.ceil(a["min_q_qual"])))
        q = min(q, int(a["T_cap"]))
        if a["own_dep"] + q < a["T_cap"]:
            continue  # still cannot qualify for LIP snapshots
        est_net_wk = a["r_wk"] * q / (max(10.0, a["C_comp"] * comp_mult) + q) - a["alpha_wk"] * q
        if est_net_wk <= 5.0:
            continue
        qualified_alloc.append({**a, "q_opt": q, "cap_opt": round(q * a["price"], 2), "est_net_wk": est_net_wk})

    # Sort by expected net weekly USD earned (deploying full bankroll into highest-dollar qualifying pools!)
    qualified_alloc.sort(key=lambda a: -a["est_net_wk"])

    by_tkr: Dict[str, List[dict]] = {}
    used_cap = 0.0
    for a in qualified_alloc:
        if a["ticker"] not in by_tkr and len(by_tkr) >= max_markets:
            continue
        if used_cap + a["cap_opt"] > capital * 1.02:
            continue
        by_tkr.setdefault(a["ticker"], []).append(a)
        used_cap += a["cap_opt"]

    selected = {}
    for tkr, slist in by_tkr.items():
        qy = sum(a["q_opt"] for a in slist if a["side"] == "yes")
        qn = sum(a["q_opt"] for a in slist if a["side"] == "no")
        ms = "both" if (qy > 0 and qn > 0) else ("yes" if qy > 0 else "no")
        selected[tkr] = {
            "ticker": tkr,
            "series": slist[0]["series"],
            "pool_wk": slist[0]["pool_wk"],
            "target_sz": slist[0]["T_cap"],
            "discount_factor": slist[0]["discount_factor"],
            "end_ts": slist[0]["end_ts"],
            "vol_24h": slist[0]["vol_24h"],
            "mode_sides": ms,
            "kkt_qty_y": int(qy),
            "kkt_qty_n": int(qn),
            "alloc_usd": round(sum(a["cap_opt"] for a in slist), 2),
        }
    print(
        f"[KKT Rotation] Scanned {len(all_mkts)} active pools -> {len(sides)} calm sides -> "
        f"Selected {len(selected)} markets (lambda*={lam_star:.4f}/wk, cap=${sum(x['alloc_usd'] for x in selected.values()):,.0f})",
        flush=True,
    )
    return lam_star, selected


def book_fill(pos: dict, is_buy_yes: bool, fill_q: float, yes_px: float):
    """Update exact FIFO-like average cost & realized PnL for a YES-equivalent fill."""
    if fill_q <= 0:
        return
    inv = pos["inv_yes"]
    avg = pos["avg_cost_yes"]
    if is_buy_yes:
        if inv < 0:
            close_q = min(fill_q, -inv)
            pos["realized_pnl"] += close_q * (avg - yes_px)
            inv += close_q
            rem = fill_q - close_q
            if rem > 0:
                inv += rem
                avg = yes_px
        else:
            tot = inv + fill_q
            avg = (inv * avg + fill_q * yes_px) / max(1e-9, tot)
            inv = tot
    else:
        if inv > 0:
            close_q = min(fill_q, inv)
            pos["realized_pnl"] += close_q * (yes_px - avg)
            inv -= close_q
            rem = fill_q - close_q
            if rem > 0:
                inv -= rem
                avg = yes_px
        else:
            tot = -inv + fill_q
            avg = (-inv * avg + fill_q * yes_px) / max(1e-9, tot)
            inv = -tot
    pos["inv_yes"] = round(inv, 4)
    pos["avg_cost_yes"] = round(avg, 6)
    pos["fills"] += 1


def process_real_trade_fills(pos: dict, trades: List[dict], yb: List[Tuple[float, float]], nb: List[Tuple[float, float]]) -> int:
    """Book honest adverse fills using BOTH actual public Kalshi trades since last poll AND top-of-book crosses."""
    seen = set(pos.get("seen_trade_ids") or [])
    new_fills = 0
    bid_y, qty_y = pos.get("bid_y"), int(pos.get("bid_y_qty") or 0)
    bid_n, qty_n = pos.get("bid_n"), int(pos.get("bid_n_qty") or 0)

    # 1. Process every real public trade print since last poll!
    for tr in reversed(trades):
        tid = tr.get("trade_id")
        if not tid or tid in seen:
            continue
        seen.add(tid)
        cnt = float(tr.get("count_fp") or tr.get("count") or 0.0)
        ypx = float(tr.get("yes_price_dollars") or 0.0)
        npx = float(tr.get("no_price_dollars") or (1.0 - ypx))
        if cnt <= 0 or not (0.01 <= ypx <= 0.99):
            continue

        # If a real trade printed AT OR BELOW our resting YES bid, we get filled (up to 50% of trade volume)!
        if bid_y is not None and qty_y > 0 and ypx <= bid_y + 1e-6:
            fq = min(float(qty_y), cnt * 0.50)
            if fq >= 1.0:
                book_fill(pos, True, fq, bid_y)
                qty_y = max(0, int(qty_y - fq))
                new_fills += 1

        # If a real trade printed AT OR BELOW our resting NO bid (i.e. YES >= 1 - bid_n), we get filled on NO!
        if bid_n is not None and qty_n > 0 and npx <= bid_n + 1e-6:
            fq = min(float(qty_n), cnt * 0.50)
            if fq >= 1.0:
                book_fill(pos, False, fq, 1.0 - bid_n)
                qty_n = max(0, int(qty_n - fq))
                new_fills += 1

    # 2. Fallback: if best ask crossed our resting quote right now with zero trade record captured
    best_yb = max((px for px, _ in yb), default=0.0)
    best_nb = max((px for px, _ in nb), default=0.0)
    best_ya = (1.0 - best_nb) if best_nb > 0 else 1.0
    best_na = (1.0 - best_yb) if best_yb > 0 else 1.0
    if new_fills == 0:
        if bid_y is not None and qty_y > 0 and best_ya <= bid_y:
            book_fill(pos, True, max(1.0, qty_y * 0.20), bid_y)
            new_fills += 1
        if bid_n is not None and qty_n > 0 and best_na <= bid_n:
            book_fill(pos, False, max(1.0, qty_n * 0.20), 1.0 - bid_n)
            new_fills += 1

    # Keep last 200 trade IDs bounded
    pos["seen_trade_ids"] = list(seen)[-200:]
    return new_fills


def compute_kkt_quotes_and_shares(
    pos: dict,
    yb: List[Tuple[float, float]],
    nb: List[Tuple[float, float]],
    now: float,
) -> Tuple[Optional[float], int, Optional[float], int, float, float, float]:
    """Feil & Nendel (arXiv Jul 2026) logit-space HJB quote & jump-kill + exact 1x & 2x Kalshi LIP share."""
    best_yb = max((px for px, _ in yb), default=0.0)
    best_nb = max((px for px, _ in nb), default=0.0)
    best_ya = (1.0 - best_nb) if best_nb > 0 else 1.0
    if best_yb <= 0.02 or best_ya >= 0.98 or best_ya <= best_yb:
        return None, 0, None, 0, pos.get("last_mid") or 0.5, 0.0, 0.0

    mid = 0.5 * (best_yb + best_ya)
    hist = [(t, m) for t, m in (pos.get("mid_history") or []) if now - t <= 180.0]
    hist.append((now, mid))
    pos["mid_history"] = hist[-20:]

    if len(hist) >= 2:
        m_min = min(m for _, m in hist)
        m_max = max(m for _, m in hist)
        if (m_max - m_min) * 100.0 >= 4.5 or abs(logit(m_max) - logit(m_min)) >= 0.35:
            pos["cooldown_until"] = now + 1800.0
            return None, 0, None, 0, mid, 0.0, 0.0

    if now < pos.get("cooldown_until", 0.0):
        return None, 0, None, 0, mid, 0.0, 0.0

    ms = pos["mode_sides"]
    inv_y = pos["inv_yes"]
    q_yb, qty_y, q_nb, qty_n = None, 0, None, 0

    if ms in ("yes", "both") and pos["kkt_qty_y"] > 0:
        ivf = max(0.0, min(1.0, inv_y / max(50.0, float(pos["kkt_qty_y"]))))
        sk_c = int(round(ivf * 2.0))
        q_yb = round(max(0.02, min(best_ya - 0.01, best_yb - sk_c / 100.0)), 2)
        qty_y = 0 if ivf >= 0.95 else int(round(pos["kkt_qty_y"] * (1.0 - 0.5 * ivf)))

    if ms in ("no", "both") and pos["kkt_qty_n"] > 0:
        inv_n = max(0.0, -inv_y)
        ivf = max(0.0, min(1.0, inv_n / max(50.0, float(pos["kkt_qty_n"]))))
        sk_c = int(round(ivf * 2.0))
        q_nb = round(max(0.02, min(1.0 - best_yb - 0.01, best_nb - sk_c / 100.0)), 2)
        qty_n = 0 if ivf >= 0.95 else int(round(pos["kkt_qty_n"] * (1.0 - 0.5 * ivf)))

    # Passive maker unwind when filled on single-sided leg
    if ms == "yes" and inv_y >= 1.0:
        unwind_ya = round(max(best_yb + 0.01, best_ya - 0.01), 2)
        q_nb = round(max(0.02, min(0.98, 1.0 - unwind_ya)), 2)
        qty_n = int(round(inv_y))
    elif ms == "no" and inv_y <= -1.0:
        q_yb = round(max(0.02, min(best_ya - 0.01, best_yb + 0.01)), 2)
        qty_y = int(round(-inv_y))

    # Exact Kalshi LIP Share: 1x Live Book AND 2x Crowded Rival-Bot Shadow Book!
    t_sz, df = pos["target_sz"], pos["discount_factor"]
    sh_y1, ok_y1 = exact_kalshi_side_share(yb, q_yb, qty_y, t_sz, df)
    sh_n1, ok_n1 = exact_kalshi_side_share(nb, q_nb, qty_n, t_sz, df)
    share_1x = 0.5 * (sh_y1 + sh_n1) if (ok_y1 and ok_n1) else 0.0

    yb_2x = [(px, q * 2.0) for px, q in yb]
    nb_2x = [(px, q * 2.0) for px, q in nb]
    sh_y2, ok_y2 = exact_kalshi_side_share(yb_2x, q_yb, qty_y, t_sz, df)
    sh_n2, ok_n2 = exact_kalshi_side_share(nb_2x, q_nb, qty_n, t_sz, df)
    share_2x = 0.5 * (sh_y2 + sh_n2) if (ok_y2 and ok_n2) else 0.0

    return q_yb, qty_y, q_nb, qty_n, mid, share_1x, share_2x


def save_state(state: dict):
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_PATH)


def print_status(state: dict):
    hrs = state["online_seconds"] / 3600.0
    cap = max(1.0, state["capital"])
    dep = sum(p["alloc_usd"] for p in state["active"].values())
    r1 = state["accrued_rew_1x_usd"]
    r2 = state["accrued_rew_2x_usd"]
    realized = state["closed_realized_pnl"] + sum(p["realized_pnl"] for p in state["active"].values())
    unreal = sum(
        p["inv_yes"] * ((p.get("last_mid") or p["avg_cost_yes"]) - p["avg_cost_yes"])
        for p in state["active"].values() if abs(p["inv_yes"]) > 1e-6
    )
    trd_tot = realized + unreal
    net1 = r1 + trd_tot
    net2 = r2 + trd_tot
    wk_scale = (168.0 / hrs) if hrs >= 0.05 else 0.0
    fills = state["closed_fills"] + sum(p["fills"] for p in state["active"].values())

    print("=" * 92)
    print(f"KALSHI 7-DAY LIVE PAPER SCORECARD | Started: {state['started_utc']} | Updated: {state.get('updated_utc', 'N/A')}")
    print("=" * 92)
    print(f"  Paper Bankroll     : ${cap:,.0f} (Currently Deployed: ${dep:,.0f} across {len(state['active'])} live pools)")
    print(f"  Verified Online    : {hrs:.2f} hours ({state['cycles']} cycles, {state['rotations']} auto-rotations)")
    print(f"  Real Tape Fills    : {fills} fills | Trade PnL (Realized + MTM): ${trd_tot:+,.2f} (Realized ${realized:+,.2f}, Unr ${unreal:+,.2f})")
    print(f"  LIP Accrued (1x)   : ${r1:+,.2f}  --> NET 1x PAPER PNL: ${net1:+,.2f}  (Pace: ${net1*wk_scale:+,.0f}/wk | ${net1*wk_scale*52:+,.0f}/yr)")
    print(f"  LIP Accrued (2x)   : ${r2:+,.2f}  --> NET 2x PAPER PNL: ${net2:+,.2f}  (Pace: ${net2*wk_scale:+,.0f}/wk | ${net2*wk_scale*52:+,.0f}/yr)")
    print("-" * 92)
    print(f"  {'Ticker':30s} | {'Leg':4s} {'Pool/Wk':>8s} {'Alloc':>6s} | {'Sh1x%':>6s} {'Sh2x%':>6s} | {'InvY':>6s} {'Fills':>5s} {'Rew1x$':>7s} {'Trd$':>7s}")
    print("-" * 92)
    for tkr, p in sorted(state["active"].items(), key=lambda kv: -kv[1]["accrued_1x"]):
        u = p["inv_yes"] * ((p.get("last_mid") or p["avg_cost_yes"]) - p["avg_cost_yes"]) if abs(p["inv_yes"]) > 1e-6 else 0.0
        print(
            f"  {tkr:30s} | {p['mode_sides'].upper():4s} ${p['pool_wk']:7,.0f} ${p['alloc_usd']:5,.0f} | "
            f"{p.get('last_sh1x',0)*100:5.1f}% {p.get('last_sh2x',0)*100:5.1f}% | "
            f"{p['inv_yes']:+6.0f} {p['fills']:5d} ${p['accrued_1x']:6.2f} ${p['realized_pnl']+u:+6.2f}"
        )
    print("=" * 92)


def main():
    ap = argparse.ArgumentParser(description="7-Day Autonomous Kalshi Live Paper Trader (KKT + Real Tape Fills)")
    ap.add_argument("--capital", type=float, default=20000.0)
    ap.add_argument("--max-markets", type=int, default=25)
    ap.add_argument("--max-vol-24h", type=float, default=1500.0)
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--interval", type=float, default=60.0, help="Seconds between full live book+tape polls")
    ap.add_argument("--rotate-hours", type=float, default=6.0, help="Hours between live pool auto-rotations")
    ap.add_argument("--max-cycles", type=int, default=0, help="Optional hard cap on cycles (0 = run full --days)")
    ap.add_argument("--resume", action="store_true", help="Resume from existing data/paper_7day_state.json")
    ap.add_argument("--status", action="store_true", help="Print live scoreboard from saved state and exit")
    args = ap.parse_args()

    if args.status:
        if not os.path.exists(STATE_PATH):
            raise SystemExit(f"No paper state found at {STATE_PATH}. Start a run first!")
        with open(STATE_PATH) as f:
            print_status(json.load(f))
        return

    if args.resume and os.path.exists(STATE_PATH):
        with open(STATE_PATH) as f:
            state = json.load(f)
        print(f"Resuming 7-day paper session from {STATE_PATH} ({state['online_seconds']/3600:.2f}h elapsed)...", flush=True)
    else:
        state = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "capital": args.capital,
            "max_markets": args.max_markets,
            "max_vol_24h": args.max_vol_24h,
            "target_seconds": args.days * 86400.0,
            "online_seconds": 0.0,
            "cycles": 0,
            "rotations": 0,
            "last_rotation_ts": 0.0,
            "accrued_rew_1x_usd": 0.0,
            "accrued_rew_2x_usd": 0.0,
            "closed_realized_pnl": 0.0,
            "closed_fills": 0,
            "active": {},
        }

    new_csv = not os.path.exists(CSV_PATH)
    last_loop_ts = time.time()

    while not _STOP:
        if state["online_seconds"] >= state["target_seconds"]:
            print(f"\n[COMPLETE] Reached target {args.days:.2f} days online!", flush=True)
            break
        if args.max_cycles > 0 and state["cycles"] >= args.max_cycles:
            break

        now = time.time()
        # Rotate pools every `--rotate-hours` (or on startup)
        if not state["active"] or (now - state["last_rotation_ts"]) >= args.rotate_hours * 3600.0:
            try:
                _, new_sel = discover_live_kkt_portfolio(
                    capital=state["capital"],
                    max_markets=args.max_markets,
                    max_vol_24h=args.max_vol_24h,
                )
                # Close out any rotated-out markets cleanly at live bid/ask (real spread haircut!)
                for old_tkr in list(state["active"].keys()):
                    if old_tkr not in new_sel:
                        p = state["active"].pop(old_tkr)
                        if abs(p["inv_yes"]) > 1e-6:
                            try:
                                yb, nb = get_orderbook(old_tkr)
                                by = max((px for px, _ in yb), default=p.get("last_mid") or 0.5)
                                ay = (1.0 - max((px for px, _ in nb), default=0.0)) if nb else (p.get("last_mid") or 0.5)
                                exit_px = by if p["inv_yes"] > 0 else ay
                            except Exception:
                                exit_px = p.get("last_mid") or p["avg_cost_yes"]
                            book_fill(p, p["inv_yes"] < 0, abs(p["inv_yes"]), exit_px)
                        state["closed_realized_pnl"] += p["realized_pnl"]
                        state["closed_fills"] += p["fills"]

                # Add / update selected markets
                for tkr, cfg in new_sel.items():
                    if tkr in state["active"]:
                        state["active"][tkr].update(cfg)
                    else:
                        state["active"][tkr] = {
                            **cfg,
                            "inv_yes": 0.0, "avg_cost_yes": 0.0, "realized_pnl": 0.0,
                            "fills": 0, "accrued_1x": 0.0, "accrued_2x": 0.0,
                            "bid_y": None, "bid_y_qty": 0, "bid_n": None, "bid_n_qty": 0,
                            "last_mid": None, "mid_history": [], "cooldown_until": 0.0,
                            "last_trade_ts": int(now) - 10, "seen_trade_ids": [],
                            "last_sh1x": 0.0, "last_sh2x": 0.0,
                        }
                state["last_rotation_ts"] = now
                state["rotations"] += 1
            except Exception as e:
                print(f"[warn] pool rotation failed (keeping active set): {e}", flush=True)

        loop_start = time.time()
        dt = max(1.0, min(180.0, loop_start - last_loop_ts)) if state["cycles"] > 0 else 0.0
        last_loop_ts = loop_start
        wk_sec = 7.0 * 86400.0

        cyc_fills = 0
        cyc_wk_rate_1x = 0.0
        cyc_wk_rate_2x = 0.0

        for tkr, p in list(state["active"].items()):
            if _STOP:
                break
            try:
                yb, nb = get_orderbook(tkr)
                trades = get_recent_trades(tkr, p.get("last_trade_ts", int(loop_start) - 60))
            except Exception as e:
                print(f"  [warn] poll {tkr}: {e}", flush=True)
                continue

            now_m = time.time()
            # Book real fills against our PRIOR cycle's resting quotes first!
            if state["cycles"] > 0:
                cyc_fills += process_real_trade_fills(p, trades, yb, nb)
                # Accrue exact USD LIP reward for elapsed online seconds using prior resting share
                if dt > 0:
                    d1 = p["pool_wk"] * p.get("last_sh1x", 0.0) * (dt / wk_sec)
                    d2 = p["pool_wk"] * p.get("last_sh2x", 0.0) * (dt / wk_sec)
                    p["accrued_1x"] += d1
                    p["accrued_2x"] += d2
                    state["accrued_rew_1x_usd"] += d1
                    state["accrued_rew_2x_usd"] += d2

            p["last_trade_ts"] = int(now_m) - 5
            q_yb, qty_y, q_nb, qty_n, mid, sh1, sh2 = compute_kkt_quotes_and_shares(p, yb, nb, now_m)
            p["bid_y"], p["bid_y_qty"], p["bid_n"], p["bid_n_qty"] = q_yb, qty_y, q_nb, qty_n
            p["last_mid"], p["last_sh1x"], p["last_sh2x"] = mid, sh1, sh2
            cyc_wk_rate_1x += p["pool_wk"] * sh1
            cyc_wk_rate_2x += p["pool_wk"] * sh2

        state["online_seconds"] += dt
        state["cycles"] += 1
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        save_state(state)

        realized = state["closed_realized_pnl"] + sum(p["realized_pnl"] for p in state["active"].values())
        unreal = sum(
            p["inv_yes"] * ((p.get("last_mid") or p["avg_cost_yes"]) - p["avg_cost_yes"])
            for p in state["active"].values() if abs(p["inv_yes"]) > 1e-6
        )
        trd_tot = realized + unreal
        net1 = state["accrued_rew_1x_usd"] + trd_tot
        net2 = state["accrued_rew_2x_usd"] + trd_tot
        dep = sum(p["alloc_usd"] for p in state["active"].values())

        with open(CSV_PATH, "a", newline="") as f:
            w = csv.writer(f)
            if new_csv:
                w.writerow([
                    "ts_utc", "cycle", "online_hrs", "deployed_usd", "runrate_1x_wk", "runrate_2x_wk",
                    "accrued_1x_usd", "accrued_2x_usd", "trade_pnl_usd", "net_1x_usd", "net_2x_usd", "cyc_fills",
                ])
                new_csv = False
            w.writerow([
                state["updated_utc"], state["cycles"], round(state["online_seconds"] / 3600.0, 4),
                round(dep, 2), round(cyc_wk_rate_1x, 2), round(cyc_wk_rate_2x, 2),
                round(state["accrued_rew_1x_usd"], 4), round(state["accrued_rew_2x_usd"], 4),
                round(trd_tot, 4), round(net1, 4), round(net2, 4), cyc_fills,
            ])

        print(
            f"[Cyc {state['cycles']:4d} | {state['online_seconds']/3600:5.2f}h] Dep=${dep:6,.0f} | "
            f"RunRate 1x=${cyc_wk_rate_1x:6,.0f}/wk (2x=${cyc_wk_rate_2x:6,.0f}/wk) | "
            f"Accrued 1x=${state['accrued_rew_1x_usd']:6.2f} 2x=${state['accrued_rew_2x_usd']:6.2f} | "
            f"Trd=${trd_tot:+6.2f} ({cyc_fills} fills) | NET 1x=${net1:+6.2f} 2x=${net2:+6.2f}",
            flush=True,
        )

        if not _STOP and (args.max_cycles == 0 or state["cycles"] < args.max_cycles):
            rem = args.interval - (time.time() - loop_start)
            if rem > 0:
                time.sleep(rem)

    print_status(state)


if __name__ == "__main__":
    main()
