#!/usr/bin/env python3
"""Fetch real historical external datasets (Open-Meteo, IEM NWS CLI/ASOS, Hyperliquid, Deribit)."""
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT_DIR, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (quant-alpha-lab)"}

# Exact NWS CLI stations used by Kalshi daily high temperature markets
CITIES = {
    "KXHIGHNY":   {"station": "KNYC", "asos": "NYC", "lat": 40.7789, "lon": -73.9692, "tz": "America/New_York"},
    "KXHIGHCHI":  {"station": "KMDW", "asos": "MDW", "lat": 41.7868, "lon": -87.7522, "tz": "America/Chicago"},
    "KXHIGHMIA":  {"station": "KMIA", "asos": "MIA", "lat": 25.7959, "lon": -80.2870, "tz": "America/New_York"},
    "KXHIGHAUS":  {"station": "KAUS", "asos": "AUS", "lat": 30.1945, "lon": -97.6699, "tz": "America/Chicago"},
    "KXHIGHLAX":  {"station": "KLAX", "asos": "LAX", "lat": 33.9425, "lon": -118.4081, "tz": "America/Los_Angeles"},
    "KXHIGHDEN":  {"station": "KDEN", "asos": "DEN", "lat": 39.8561, "lon": -104.6737, "tz": "America/Denver"},
    "KXHIGHPHIL": {"station": "KPHL", "asos": "PHL", "lat": 39.8721, "lon": -75.2411, "tz": "America/New_York"},
}


def http_json(url, method="GET", body=None, pause=0.15, retries=4):
    data = json.dumps(body).encode() if body is not None else None
    h = dict(HEADERS)
    if data is not None:
        h["Content-Type"] = "application/json"
    for attempt in range(retries):
        time.sleep(pause)
        try:
            req = urllib.request.Request(url, data=data, headers=h, method=method)
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(1.0 * (attempt + 1))


def http_text(url, pause=0.2, retries=4):
    for attempt in range(retries):
        time.sleep(pause)
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def fetch_weather_external():
    print("=== Fetching Weather External Data (Open-Meteo + IEM CLI + IEM ASOS) ===")
    start_date = "2026-06-01"
    end_date = "2026-12-06"
    models = "gfs_seamless,ecmwf_ifs025,icon_seamless,gem_seamless,ncep_nbm_conus,gfs_hrrr"
    weather = {}
    for series, cfg in CITIES.items():
        lat, lon, tz = cfg["lat"], cfg["lon"], cfg["tz"]
        entry = {"meta": cfg}
        # 1. Open-Meteo 6-model historical daily max forecasts
        url_hf = (
            f"https://historical-forecast-api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}&daily=temperature_2m_max&models={models}"
            f"&temperature_unit=fahrenheit&timezone={tz}&start_date={start_date}&end_date={end_date}"
        )
        entry["hist_forecasts"] = http_json(url_hf, pause=0.25)["daily"]

        # 2. Open-Meteo Previous Runs (strictly day-1 and day-2 prior forecasts, hourly -> daily max)
        url_pr = (
            f"https://previous-runs-api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}"
            f"&hourly=temperature_2m,temperature_2m_previous_day1,temperature_2m_previous_day2"
            f"&temperature_unit=fahrenheit&timezone={tz}&start_date={start_date}&end_date={end_date}"
        )
        pr_hourly = http_json(url_pr, pause=0.25)["hourly"]
        # Aggregate hourly previous_day1/day2 into daily max per local date
        by_day = {}
        times = pr_hourly["time"]
        d0 = pr_hourly["temperature_2m"]
        d1 = pr_hourly["temperature_2m_previous_day1"]
        d2 = pr_hourly["temperature_2m_previous_day2"]
        for t_str, v0, v1, v2 in zip(times, d0, d1, d2):
            day = t_str[:10]
            rec = by_day.setdefault(day, {"d0": [], "d1": [], "d2": []})
            if v0 is not None:
                rec["d0"].append(v0)
            if v1 is not None:
                rec["d1"].append(v1)
            if v2 is not None:
                rec["d2"].append(v2)
        entry["prev_runs_daily_max"] = {
            day: {
                "d0_max": max(v["d0"]) if v["d0"] else None,
                "d1_max": max(v["d1"]) if v["d1"] else None,
                "d2_max": max(v["d2"]) if v["d2"] else None,
            }
            for day, v in sorted(by_day.items())
        }

        # 3. IEM official NWS CLI settled highs for 2026
        url_cli = f"https://mesonet.agron.iastate.edu/json/cli.py?station={cfg['station']}&year=2026"
        cli_rows = http_json(url_cli, pause=0.2).get("results", [])
        entry["cli"] = {r["valid"]: r["high"] for r in cli_rows if r.get("high") is not None}

        # 4. IEM ASOS hourly observations (for intraday afternoon lock-in backtest, local time!)
        url_asos = (
            f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"
            f"station={cfg['asos']}&data=tmpf&year1=2026&month1=6&day1=1&year2=2026&month2=12&day2=7"
            f"&tz={tz}&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3"
        )
        asos_txt = http_text(url_asos, pause=0.3)
        asos_by_day = {}
        for line in asos_txt.splitlines()[1:]:
            parts = line.split(",")
            if len(parts) < 3 or parts[2] in ("M", "", "null"):
                continue
            try:
                tmpf = float(parts[2])
            except ValueError:
                continue
            ts = parts[1]  # YYYY-MM-DD HH:MM local time
            day, hm = ts[:10], ts[11:16]
            hr = int(hm[:2]) + int(hm[3:5]) / 60.0
            asos_by_day.setdefault(day, []).append((round(hr, 2), tmpf))
        entry["asos_hourly"] = asos_by_day
        weather[series] = entry
        print(f"  {series} ({cfg['station']}): CLI={len(entry['cli'])} days, ASOS={len(asos_by_day)} days")

    with open(os.path.join(OUT_DIR, "weather_external.json"), "w") as f:
        json.dump(weather, f)
    print("Saved weather_external.json")


def fetch_hyperliquid_and_deribit():
    print("\n=== Fetching Hyperliquid Perps (120d 1h candles + funding + 7d 1m BTC/ETH) & Deribit DVOL ===")
    now_ms = int(time.time() * 1000)
    start_120d = now_ms - 120 * 24 * 3600 * 1000
    start_7d = now_ms - 7 * 24 * 3600 * 1000

    # Get universe and pick liquid well-known perp coins that exist on Hyperliquid
    meta_ctxs = http_json("https://api.hyperliquid.xyz/info", "POST", {"type": "metaAndAssetCtxs"})
    universe = meta_ctxs[0]["universe"]
    ctxs = meta_ctxs[1]
    ranked = []
    for u, c in zip(universe, ctxs):
        try:
            vol = float(c.get("dayNtlVlm", 0) or 0)
            oi = float(c.get("openInterest", 0) or 0) * float(c.get("markPx", 0) or 0)
            ranked.append((vol, oi, u["name"]))
        except Exception:
            pass
    ranked.sort(reverse=True)
    # Top 35 by 24h notional volume
    top_coins = [name for _, _, name in ranked[:35]]
    print("Top 35 Hyperliquid coins by volume:", top_coins[:15], "...")

    hl_1h = {}
    hl_funding = {}
    for coin in top_coins:
        # Fetch 1h candles in 2 chunks (60d each, ~1440 bars each)
        candles = []
        for s_ms, e_ms in [(start_120d, start_120d + 60 * 86400 * 1000), (start_120d + 60 * 86400 * 1000, now_ms)]:
            try:
                cs = http_json(
                    "https://api.hyperliquid.xyz/info", "POST",
                    {"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": s_ms, "endTime": e_ms}},
                    pause=0.08
                )
                candles.extend(cs)
            except Exception as e:
                print(f"  candle err {coin}: {e}")
        # Deduplicate by open time
        uniq = {c["t"]: [c["t"], float(c["o"]), float(c["h"]), float(c["l"]), float(c["c"]), float(c["v"])] for c in candles}
        hl_1h[coin] = [uniq[k] for k in sorted(uniq)]

        # Fetch hourly funding history (500 records per call -> paginate ~6 calls for 120d = 2880 hrs)
        f_rows = {}
        cur = start_120d
        for _ in range(8):
            try:
                fs = http_json(
                    "https://api.hyperliquid.xyz/info", "POST",
                    {"type": "fundingHistory", "coin": coin, "startTime": cur},
                    pause=0.08
                )
            except Exception as e:
                print(f"  funding err {coin}: {e}")
                break
            if not fs:
                break
            for r in fs:
                f_rows[r["time"]] = [r["time"], float(r["fundingRate"]), float(r["premium"])]
            last_t = fs[-1]["time"]
            if len(fs) < 490 or last_t <= cur:
                break
            cur = last_t + 1
        hl_funding[coin] = [f_rows[k] for k in sorted(f_rows)]

    print(f"Fetched HL 1h data for {len(hl_1h)} coins (BTC candles={len(hl_1h.get('BTC', []))}, funding={len(hl_funding.get('BTC', []))})")
    with open(os.path.join(OUT_DIR, "hyperliquid_120d.json"), "w") as f:
        json.dump({"coins": top_coins, "candles_1h": hl_1h, "funding_1h": hl_funding}, f)

    # Fetch 1-minute BTC, ETH, SOL candles for last 7 days (for KXBTC15M / KXETH15M / KXSOL15M)
    hl_1m = {}
    for coin in ["BTC", "ETH", "SOL"]:
        c_map = {}
        # 24h chunks = 1440 bars each
        for day_i in range(7):
            s_ms = start_7d + day_i * 86400 * 1000
            e_ms = min(now_ms, s_ms + 86400 * 1000)
            cs = http_json(
                "https://api.hyperliquid.xyz/info", "POST",
                {"type": "candleSnapshot", "req": {"coin": coin, "interval": "1m", "startTime": s_ms, "endTime": e_ms}},
                pause=0.1
            )
            for c in cs:
                c_map[c["t"]] = [c["t"], float(c["o"]), float(c["h"]), float(c["l"]), float(c["c"]), float(c["v"])]
        hl_1m[coin] = [c_map[k] for k in sorted(c_map)]
        print(f"  HL 1m {coin}: {len(hl_1m[coin])} bars")
    with open(os.path.join(OUT_DIR, "hyperliquid_1m_7d.json"), "w") as f:
        json.dump(hl_1m, f)

    # Fetch Deribit hourly DVOL for BTC & ETH (last 120d in 30d chunks)
    dvol = {}
    for cur_name in ["BTC", "ETH"]:
        rows = {}
        for chunk in range(4):
            s_ms = start_120d + chunk * 30 * 86400 * 1000
            e_ms = min(now_ms, s_ms + 30 * 86400 * 1000)
            try:
                res = http_json(
                    f"https://www.deribit.com/api/v2/public/get_volatility_index_data?"
                    f"currency={cur_name}&start_timestamp={s_ms}&end_timestamp={e_ms}&resolution=3600",
                    pause=0.15
                )
                for row in res.get("result", {}).get("data", []):
                    rows[row[0]] = row  # [ts_ms, open, high, low, close]
            except Exception as e:
                print(f"  DVOL err {cur_name}: {e}")
        dvol[cur_name] = [rows[k] for k in sorted(rows)]
        print(f"  Deribit DVOL {cur_name}: {len(dvol[cur_name])} hourly points")
    with open(os.path.join(OUT_DIR, "deribit_dvol.json"), "w") as f:
        json.dump(dvol, f)


if __name__ == "__main__":
    fetch_weather_external()
    fetch_hyperliquid_and_deribit()
    print("\nALL EXTERNAL DATA FETCHED SUCCESSFULLY.")
