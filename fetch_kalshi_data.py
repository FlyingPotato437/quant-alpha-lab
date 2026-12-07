#!/usr/bin/env python3
"""Politely fetch real settled Kalshi datasets (~1.15s pacing -> zero 429s, max batching):
1. 7-city daily weather (KXHIGH*, ~69 days = ~2,898 contracts) + hourly bid/ask candlesticks (~35 calls)
2. KXBTC15M (360 markets) & KXETH15M (180 markets) + 1-min bid/ask candlesticks (~14 calls)
3. KXBTCD active hourly BTC strike ladders + 1-min candlesticks (~6 calls)
4. Multi-category settled markets + trade-level tape (~80 markets x 100 trades = ~8,000 trades)
"""
import calendar
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT_DIR, exist_ok=True)
BASE = "https://api.elections.kalshi.com/trade-api/v2"
HEADERS = {"User-Agent": "Mozilla/5.0 (quant-alpha-lab)"}
LAST_CALL = 0.0


def kget(path, params=None, min_gap=1.15):
    global LAST_CALL
    url = BASE + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for attempt in range(7):
        now = time.time()
        if now - LAST_CALL < min_gap:
            time.sleep(min_gap - (now - LAST_CALL))
        LAST_CALL = time.time()
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = 2.0 * (attempt + 1)
                print(f"    [429 backoff {wait:.0f}s on {path}]", flush=True)
                time.sleep(wait)
                continue
            body = e.read().decode("utf-8", "replace")[:200]
            raise RuntimeError(f"HTTP {e.code} on {path}: {body}")
        except Exception as e:
            if attempt == 6:
                raise
            time.sleep(2.0)
    raise RuntimeError(f"Persistent 429 on {url}")


def parse_ts(iso_str):
    return calendar.timegm(time.strptime(iso_str[:19], "%Y-%m-%dT%H:%M:%S"))


def fetch_settled_markets(series_ticker, max_markets=500):
    out = []
    cursor = None
    while len(out) < max_markets:
        params = {"series_ticker": series_ticker, "status": "settled", "limit": min(1000, max_markets - len(out))}
        if cursor:
            params["cursor"] = cursor
        res = kget("/markets", params)
        ms = res.get("markets", [])
        if not ms:
            break
        out.extend(ms)
        cursor = res.get("cursor")
        if not cursor or len(ms) < 50:
            break
    return out[:max_markets]


def slim_market(m):
    return {
        "ticker": m["ticker"],
        "event_ticker": m["event_ticker"],
        "title": m.get("title"),
        "yes_sub_title": m.get("yes_sub_title"),
        "strike_type": m.get("strike_type"),
        "floor_strike": m.get("floor_strike"),
        "cap_strike": m.get("cap_strike"),
        "result": m.get("result"),
        "volume": float(m.get("volume_fp") or m.get("volume") or 0),
        "open_time": m.get("open_time"),
        "close_time": m.get("close_time"),
        "last_price": float(m.get("last_price_dollars") or 0),
    }


def slim_candle(c):
    yb = c.get("yes_bid") or {}
    ya = c.get("yes_ask") or {}
    pr = c.get("price") or {}
    return {
        "ts": c["end_period_ts"],
        "yb": float(yb["close_dollars"]) if yb.get("close_dollars") is not None else None,
        "ya": float(ya["close_dollars"]) if ya.get("close_dollars") is not None else None,
        "p": float(pr["close_dollars"]) if pr.get("close_dollars") is not None else (
            float(pr["previous_dollars"]) if pr.get("previous_dollars") is not None else None
        ),
        "v": float(c.get("volume_fp") or 0),
        "oi": float(c.get("open_interest_fp") or 0),
    }


def fetch_weather():
    print("=== 1. Fetching Kalshi 7-City Weather Markets + Hourly Candlesticks ===", flush=True)
    cities = ["KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHAUS", "KXHIGHLAX", "KXHIGHDEN", "KXHIGHPHIL"]
    all_weather = {}
    by_day_global = {}
    for series in cities:
        ms = fetch_settled_markets(series, max_markets=500)
        by_ev = {}
        for m in ms:
            if m.get("result") not in ("yes", "no"):
                continue
            by_ev.setdefault(m["event_ticker"], []).append(slim_market(m))
        ev_keys = sorted(by_ev.keys(), key=lambda ev: min(m["open_time"] for m in by_ev[ev]))
        kept_events = {ev: by_ev[ev] for ev in ev_keys}
        all_weather[series] = {"events": kept_events, "candles": {}}
        for ev in ev_keys:
            day_key = min(m["open_time"] for m in kept_events[ev])[:10]
            for m in kept_events[ev]:
                by_day_global.setdefault(day_key, []).append((series, m))
        print(f"  {series}: {len(kept_events)} days ({ev_keys[0]}..{ev_keys[-1]}), {sum(len(v) for v in kept_events.values())} contracts", flush=True)

    days_sorted = sorted(by_day_global.keys())
    print(f"  Fetching hourly candlesticks across {len(days_sorted)} days in 2-day cross-city batches...", flush=True)
    for i in range(0, len(days_sorted), 2):
        chunk_days = days_sorted[i:i + 2]
        pairs = [p for d in chunk_days for p in by_day_global[d]]
        # Max 95 tickers per call (2 days x 7 cities x 6 brackets = 84 tickers -> 1 call!)
        for j in range(0, len(pairs), 95):
            sub = pairs[j:j + 95]
            tickers = [m["ticker"] for _, m in sub]
            series_of = {m["ticker"]: s for s, m in sub}
            t0 = min(parse_ts(m["open_time"]) for _, m in sub)
            t1 = max(parse_ts(m["close_time"]) for _, m in sub)
            try:
                res = kget(
                    "/markets/candlesticks",
                    {"market_tickers": ",".join(tickers), "start_ts": t0, "end_ts": t1, "period_interval": 60},
                )
                for item in res.get("markets", []):
                    tk = item["market_ticker"]
                    all_weather[series_of[tk]]["candles"][tk] = [slim_candle(c) for c in item.get("candlesticks", [])]
            except Exception as e:
                print(f"  weather candle err {chunk_days}: {e}", flush=True)
        if (i // 2) % 10 == 0:
            print(f"    progress: day {i+1}/{len(days_sorted)} ({chunk_days[0]})", flush=True)

    with open(os.path.join(OUT_DIR, "kalshi_weather.json"), "w") as f:
        json.dump(all_weather, f)
    print(f"Saved kalshi_weather.json ({sum(len(v['candles']) for v in all_weather.values())} contracts w/ candles)", flush=True)


def fetch_crypto_15m():
    print("\n=== 2. Fetching Kalshi KXBTC15M & KXETH15M + 1-Minute Candlesticks ===", flush=True)
    out = {}
    for series, n_mkts in [("KXBTC15M", 360), ("KXETH15M", 180)]:
        ms = [slim_market(m) for m in fetch_settled_markets(series, max_markets=n_mkts) if m.get("result") in ("yes", "no")]
        ms.sort(key=lambda x: x["open_time"])
        candles = {}
        # 40 consecutive 15m markets = 10h span (40 * 15 = 600 candles/call)
        for i in range(0, len(ms), 40):
            chunk = ms[i:i + 40]
            tickers = [m["ticker"] for m in chunk]
            t0 = min(parse_ts(m["open_time"]) for m in chunk)
            t1 = max(parse_ts(m["close_time"]) for m in chunk)
            try:
                res = kget(
                    "/markets/candlesticks",
                    {"market_tickers": ",".join(tickers), "start_ts": t0, "end_ts": t1, "period_interval": 1},
                )
                for item in res.get("markets", []):
                    candles[item["market_ticker"]] = [slim_candle(c) for c in item.get("candlesticks", [])]
            except Exception as e:
                print(f"  15m candle err {series} [{i}]: {e}", flush=True)
        out[series] = {"markets": ms, "candles": candles}
        print(f"  {series}: {len(ms)} markets, {len(candles)} w/ 1m candles", flush=True)

    with open(os.path.join(OUT_DIR, "kalshi_crypto15m.json"), "w") as f:
        json.dump(out, f)
    print("Saved kalshi_crypto15m.json", flush=True)


def fetch_btcd_and_calibration():
    print("\n=== 3. Fetching KXBTCD Hourly Ladders & Multi-Category Calibration Tape ===", flush=True)
    btcd_raw = fetch_settled_markets("KXBTCD", max_markets=1000)
    btcd_active = [slim_market(m) for m in btcd_raw if m.get("result") in ("yes", "no") and float(m.get("volume_fp") or m.get("volume") or 0) >= 50]
    btcd_active.sort(key=lambda x: x["open_time"])
    btcd_candles = {}
    for i in range(0, min(len(btcd_active), 250), 50):
        chunk = btcd_active[i:i + 50]
        t0 = min(parse_ts(m["open_time"]) for m in chunk)
        t1 = max(parse_ts(m["close_time"]) for m in chunk)
        try:
            res = kget(
                "/markets/candlesticks",
                {"market_tickers": ",".join(m["ticker"] for m in chunk), "start_ts": t0, "end_ts": t1, "period_interval": 1},
            )
            for item in res.get("markets", []):
                btcd_candles[item["market_ticker"]] = [slim_candle(c) for c in item.get("candlesticks", [])]
        except Exception as e:
            print(f"  btcd candle err [{i}]: {e}", flush=True)
    print(f"  KXBTCD: {len(btcd_active)} active, {len(btcd_candles)} w/ 1m candles", flush=True)
    with open(os.path.join(OUT_DIR, "kalshi_btcd.json"), "w") as f:
        json.dump({"markets": btcd_active, "candles": btcd_candles}, f)

    # Multi-category calibration tape across Weather, Crypto, SPX, and General settled markets
    cal_markets = {}
    for st in ["KXINX", "KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXBTC15M", "KXETH15M", "KXBTCD"]:
        for m in fetch_settled_markets(st, max_markets=150):
            if m.get("result") in ("yes", "no") and float(m.get("volume_fp") or m.get("volume") or 0) >= 200:
                cal_markets[m["ticker"]] = {**slim_market(m), "series": st}

    # Add 2,000 recent general settled markets (sports, econ, politics, entertainment, etc.)
    cursor = None
    for _ in range(2):
        params = {"status": "settled", "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        res = kget("/markets", params)
        for m in res.get("markets", []):
            vol = float(m.get("volume_fp") or m.get("volume") or 0)
            if m.get("result") in ("yes", "no") and vol >= 300 and m["ticker"] not in cal_markets:
                cal_markets[m["ticker"]] = {**slim_market(m), "series": m["ticker"].split("-")[0]}
        cursor = res.get("cursor")
        if not cursor:
            break

    by_series = {}
    for m in cal_markets.values():
        by_series.setdefault(m["series"], []).append(m)
    selected = []
    for s, mlist in sorted(by_series.items(), key=lambda kv: -len(kv[1])):
        mlist.sort(key=lambda x: -x["volume"])
        selected.extend(mlist[:12])
        if len(selected) >= 90:
            break

    trades_out = []
    for idx, m in enumerate(selected):
        try:
            res = kget("/markets/trades", {"ticker": m["ticker"], "limit": 100})
            for tr in res.get("trades", []):
                trades_out.append({
                    "ticker": m["ticker"],
                    "series": m["series"],
                    "result": m["result"],
                    "close_time": m["close_time"],
                    "created_time": tr["created_time"],
                    "yes_price": float(tr["yes_price_dollars"]),
                    "no_price": float(tr["no_price_dollars"]),
                    "count": float(tr["count_fp"]),
                    "taker_side": tr.get("taker_side"),
                })
        except Exception as e:
            print(f"  trade err {m['ticker']}: {e}", flush=True)
        if idx % 30 == 0:
            print(f"    trades progress: {idx+1}/{len(selected)} ({len(trades_out)} trades)", flush=True)

    with open(os.path.join(OUT_DIR, "kalshi_calibration_tape.json"), "w") as f:
        json.dump({"markets": cal_markets, "trades": trades_out}, f)
    print(f"Saved kalshi_calibration_tape.json ({len(cal_markets)} mkts, {len(trades_out)} trades)", flush=True)


if __name__ == "__main__":
    fetch_weather()
    fetch_crypto_15m()
    fetch_btcd_and_calibration()
    print("\nALL KALSHI DATA FETCHED SUCCESSFULLY.", flush=True)
