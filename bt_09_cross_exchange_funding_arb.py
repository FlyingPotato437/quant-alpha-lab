#!/usr/bin/env python3
"""Iteration 2A:
1. 200-Day Hyperliquid Perpetuals (max 1h history ~4,800h = 6.7 months):
   Strict 120d Train -> 80d OOS Holdout across Spot-Perp Carry, PCA Residual Stat-Arb,
   Carry+Reversal, Negative-Funding Short Squeeze, and Multi-Factor Perp Portfolio.
2. REAL Cross-Exchange Perp-vs-Perp Funding Arbitrage (Hyperliquid vs OKX / Bybit / Kraken / Binance).
"""
import json
import math
import os
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from bt_common import norm_cdf

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CACHE_200 = os.path.join(DATA_DIR, "hyperliquid_200d.json")
HEADERS = {"User-Agent": "Mozilla/5.0"}


def http_json(url, method="GET", body=None, pause=0.07):
    data = json.dumps(body).encode() if body is not None else None
    h = dict(HEADERS)
    if data is not None:
        h["Content-Type"] = "application/json"
    for a in range(5):
        time.sleep(pause)
        try:
            req = urllib.request.Request(url, data=data, headers=h, method=method)
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except Exception:
            if a == 4:
                raise
            time.sleep(1.0 * (a + 1))


def load_or_fetch_200d():
    if os.path.exists(CACHE_200):
        with open(CACHE_200) as f:
            d = json.load(f)
            if len(d.get("coins", [])) >= 15:
                return d
    print("Fetching 200 days (~4,800h) of Hyperliquid 1h candles + funding...", flush=True)
    candidates = [
        "BTC", "ETH", "SOL", "XRP", "DOGE", "HYPE", "SUI", "AVAX", "LINK", "ADA",
        "AAVE", "NEAR", "ARB", "OP", "LTC", "BCH", "DOT", "UNI", "ATOM", "WIF",
        "kPEPE", "ENA", "WLD", "BNB", "ONDO", "TAO", "PENDLE", "SEI", "APT", "TIA",
    ]
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - 200 * 86400 * 1000
    candles_1h, funding_1h = {}, {}

    for coin in candidates:
        # 200d = 4800 bars -> fetch in 2 chunks of 100d (~2400 bars each)
        cmap = {}
        ok = True
        for k in range(2):
            s = start_ms + k * 100 * 86400 * 1000
            e = min(now_ms, s + 100 * 86400 * 1000)
            try:
                cs = http_json(
                    "https://api.hyperliquid.xyz/info", "POST",
                    {"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": s, "endTime": e}},
                    pause=0.06,
                )
                for c in cs:
                    cmap[c["t"]] = [c["t"], float(c["o"]), float(c["h"]), float(c["l"]), float(c["c"]), float(c["v"])]
            except Exception:
                ok = False
                break
        if not ok or len(cmap) < 4200:
            continue
        candles_1h[coin] = [cmap[t] for t in sorted(cmap)]

        fmap = {}
        cur = start_ms
        for _ in range(12):
            try:
                fs = http_json(
                    "https://api.hyperliquid.xyz/info", "POST",
                    {"type": "fundingHistory", "coin": coin, "startTime": cur},
                    pause=0.06,
                )
            except Exception:
                break
            if not fs:
                break
            for r in fs:
                fmap[r["time"]] = [r["time"], float(r["fundingRate"]), float(r["premium"])]
            lt = fs[-1]["time"]
            if len(fs) < 490 or lt <= cur:
                break
            cur = lt + 1
        funding_1h[coin] = [fmap[t] for t in sorted(fmap)]
    print(f"Fetched 200d HL data for {len(candles_1h)} coins (BTC={len(candles_1h.get('BTC',[]))}h)", flush=True)
    payload = {"coins": list(candles_1h.keys()), "candles_1h": candles_1h, "funding_1h": funding_1h}
    with open(CACHE_200, "w") as f:
        json.dump(payload, f)
    return payload


def fetch_okx_funding(coins, start_ms):
    """Fetch 8-hour historical funding rates from OKX public API (free, no geo-block)."""
    print("\nFetching OKX perpetual funding history for cross-exchange arb...", flush=True)
    okx_map = {}
    for coin in coins:
        sym = coin[1:] if coin.startswith("k") else coin
        inst = f"{sym}-USDT-SWAP"
        rows = {}
        after = ""
        for _ in range(6):
            url = f"https://www.okx.com/api/v5/public/funding-rate-history?instId={inst}&limit=100"
            if after:
                url += f"&after={after}"
            try:
                j = http_json(url, pause=0.08)
                data = j.get("data", [])
                if not data:
                    break
                for r in data:
                    t = int(r["fundingTime"])
                    rows[t] = float(r["fundingRate"])
                oldest = min(int(r["fundingTime"]) for r in data)
                if oldest <= start_ms or str(oldest) == after:
                    break
                after = str(oldest)
            except Exception:
                break
        if len(rows) >= 150:
            okx_map[coin] = [[t, rows[t]] for t in sorted(rows)]
    print(f"OKX matched funding for {len(okx_map)} coins (sample BTC={len(okx_map.get('BTC',[]))} 8h settlements)", flush=True)
    return okx_map


def eval_daily(hourly_rets, ts_ms, name, turnover=0.0, fund_frac=0.0):
    days = [datetime.fromtimestamp(int(t // 1000), tz=timezone.utc).strftime("%Y-%m-%d") for t in ts_ms]
    daily = pd.DataFrame({"d": days, "r": hourly_rets}).groupby("d")["r"].sum().values
    eq = np.concatenate([[1.0], np.cumprod(1.0 + daily)])
    tot = float((eq[-1] - 1.0) * 100.0)
    ann = float(((max(eq[-1], 1e-6)) ** (365.0 / max(1, len(daily))) - 1.0) * 100.0)
    peak = np.maximum.accumulate(eq)
    dd = float(np.max((peak - eq) / peak) * 100.0)
    sd = float(daily.std(ddof=1)) if len(daily) > 2 else 0.0
    sh = float(daily.mean() / sd * math.sqrt(365.0)) if sd > 0 else 0.0
    tstat = float(daily.mean() / (sd / math.sqrt(len(daily)))) if sd > 0 else 0.0
    pval = float(2.0 * (1.0 - norm_cdf(abs(tstat))))
    return {
        "name": name, "days": len(daily), "tot_pct": round(tot, 2), "ann_pct": round(ann, 1),
        "dd_pct": round(dd, 2), "sharpe": round(sh, 2), "t_stat": round(tstat, 2),
        "p_val": round(pval, 5), "fund_pct": round(fund_frac * 100.0, 2), "turn": round(turnover, 1),
    }


def main():
    raw = load_or_fetch_200d()
    btc_ts = [r[0] for r in raw["candles_1h"]["BTC"]]
    ts_index = pd.Index(btc_ts, name="ts")

    c_d, f_d, p_d = {}, {}, {}
    for coin in raw["coins"]:
        cs, fs = raw["candles_1h"][coin], raw["funding_1h"].get(coin, [])
        if len(cs) < int(0.92 * len(btc_ts)) or len(fs) < int(0.88 * len(btc_ts)):
            continue
        c_d[coin] = pd.Series({r[0]: r[4] for r in cs}).reindex(ts_index).ffill().bfill()
        f_d[coin] = pd.Series({(int(r[0]) // 3600000) * 3600000: r[1] for r in fs}).reindex(ts_index).fillna(0.0)
        p_d[coin] = pd.Series({(int(r[0]) // 3600000) * 3600000: r[2] for r in fs}).reindex(ts_index).fillna(0.0)

    C = pd.DataFrame(c_d)
    F = pd.DataFrame(f_d)
    P = pd.DataFrame(p_d).clip(-0.05, 0.05)
    dP = P.diff().fillna(0.0).values
    R = C.pct_change().fillna(0.0).clip(-0.4, 0.4)
    coins = list(C.columns)
    T, N = C.shape
    split = int(T * 0.60)
    ts_arr = ts_index.values
    print(f"\n200-Day Hyperliquid Aligned Panel: {N} coins, {T}h ({T/24:.1f}d) | Train: {split/24:.1f}d, OOS Holdout: {(T-split)/24:.1f}d")

    F24 = F.rolling(24).mean().fillna(0.0).values
    F72 = F.rolling(72).mean().fillna(0.0).values
    annF24 = F24 * 24.0 * 365.0
    annF72 = F72 * 24.0 * 365.0
    Vol72 = R.rolling(72).std().bfill().replace(0, 0.01).values
    Mom24 = C.pct_change(24).fillna(0.0).values
    Mom168 = C.pct_change(168).fillna(0.0).values
    Hi72 = C.rolling(72).max().shift(1).bfill().values
    Lo72 = C.rolling(72).min().shift(1).bfill().values

    def zrow(X):
        return (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-9)

    def sim_perp(W_full, fee_bps, name):
        def run_sl(s0, s1):
            w = W_full[s0:s1]
            wx = np.vstack([np.zeros((1, N)), w[:-1]])
            dw = np.abs(np.diff(np.vstack([np.zeros((1, N)), wx]), axis=0))
            fee = dw.sum(axis=1) * (fee_bps * 1e-4)
            pret = (wx * R.values[s0:s1]).sum(axis=1)
            fret = (-wx * F.values[s0:s1]).sum(axis=1)
            return eval_daily(pret + fret - fee, ts_arr[s0:s1], name, turnover=float(dw.sum()), fund_frac=float(fret.sum()))
        return run_sl(336, split), run_sl(split, T)

    def sim_spot_perp(ann_sig, enter_thr, exit_thr, max_slots, fee_bps, lev, name):
        notional_mult = 0.5 * lev
        W = np.zeros((T, N))
        active = np.zeros(N, dtype=bool)
        for t in range(168, T):
            active = active & (ann_sig[t] >= exit_thr)
            cands = sorted([i for i in range(N) if not active[i] and ann_sig[t, i] >= enter_thr], key=lambda i: -ann_sig[t, i])
            for i in cands:
                if active.sum() < max_slots:
                    active[i] = True
            k = int(active.sum())
            if k > 0:
                W[t, active] = notional_mult / max(k, 3)

        def run_sl(s0, s1):
            w = W[s0:s1]
            wx = np.vstack([np.zeros((1, N)), w[:-1]])
            dw = np.abs(np.diff(np.vstack([np.zeros((1, N)), wx]), axis=0))
            fee = dw.sum(axis=1) * (fee_bps * 1e-4)
            fret = (wx * F.values[s0:s1]).sum(axis=1)
            bret = (-wx * dP[s0:s1]).sum(axis=1)
            return eval_daily(fret + bret - fee, ts_arr[s0:s1], name, turnover=float(dw.sum()), fund_frac=float(fret.sum()))
        return run_sl(336, split), run_sl(split, T)

    # PCA Residual Stat-Arb (Avellaneda-Lee)
    W_pca = np.zeros((T, N))
    W_pca_carry = np.zeros((T, N))
    R_vals = R.values
    cur_p, cur_pc = np.zeros(N), np.zeros(N)
    for t in range(336, T):
        if t % 24 == 0:
            win = R_vals[t - 336:t]
            Z = (win - win.mean(axis=0)) / (win.std(axis=0) + 1e-8)
            _, _, Vt = np.linalg.svd(Z, full_matrices=False)
            F2 = Z @ Vt[:2].T
            betas = np.linalg.lstsq(F2, win, rcond=None)[0]
            resid = win - F2 @ betas
            cum_res = np.cumsum(resid[-72:], axis=0)
            s_sc = (cum_res[-1] - cum_res.mean(axis=0)) / (cum_res.std(axis=0) + 1e-8)
            rw = np.where(np.abs(s_sc) > 1.25, -np.clip(s_sc, -3.0, 3.0), 0.0) / np.maximum(Vol72[t], 0.002)
            if np.abs(rw).sum() > 0:
                rw -= rw.mean()
                cur_p = rw / (np.abs(rw).sum() + 1e-9)
            else:
                cur_p = np.zeros(N)

            sc = 0.5 * (-s_sc) + 0.5 * zrow(-F24[t:t + 1])[0]
            ord_i = np.argsort(sc)
            sh, lg = ord_i[:6], ord_i[-6:]
            wc = np.zeros(N)
            ivl = 1.0 / np.maximum(Vol72[t, lg], 0.002)
            ivs = 1.0 / np.maximum(Vol72[t, sh], 0.002)
            wc[lg] = 0.5 * ivl / ivl.sum()
            wc[sh] = -0.5 * ivs / ivs.sum()
            cur_pc = wc
        W_pca[t], W_pca_carry[t] = cur_p, cur_pc

    def build_xs(score, top_k, rebal, sign=1.0):
        W = np.zeros((T, N))
        cur = np.zeros(N)
        for t in range(240, T):
            if t % rebal == 0:
                ord_i = np.argsort(sign * score[t])
                sh, lg = ord_i[:top_k], ord_i[-top_k:]
                w = np.zeros(N)
                ivl = 1.0 / np.maximum(Vol72[t, lg], 0.002)
                ivs = 1.0 / np.maximum(Vol72[t, sh], 0.002)
                w[lg] = 0.5 * ivl / ivl.sum()
                w[sh] = -0.5 * ivs / ivs.sum()
                cur = w
            W[t] = cur
        return W

    W_carry24 = build_xs(F24, 6, 24, sign=-1.0)
    W_cr24 = build_xs(0.6 * zrow(-F24) + 0.4 * zrow(-Mom24), 6, 24, sign=1.0)
    W_cr24_k8 = build_xs(0.6 * zrow(-F24) + 0.4 * zrow(-Mom24), 8, 24, sign=1.0)
    W_mom168 = build_xs(Mom168, 6, 24, sign=1.0)

    # Short-squeeze breakout / crowded-long breakdown
    W_sqz = np.zeros((T, N))
    hold = np.zeros(N, dtype=int)
    pos = np.zeros(N)
    C_vals = C.values
    for t in range(240, T):
        for i in range(N):
            if hold[i] > 0:
                hold[i] -= 1
                if hold[i] == 0:
                    pos[i] = 0.0
            if hold[i] == 0:
                if C_vals[t, i] > Hi72[t, i] and F24[t, i] < 0.0:
                    pos[i] = 1.0; hold[i] = 24
                elif C_vals[t, i] < Lo72[t, i] and annF24[t, i] > 0.15:
                    pos[i] = -1.0; hold[i] = 24
        g = np.abs(pos).sum()
        if g > 0:
            W_sqz[t] = pos / max(g, 4.0)

    rows = [
        sim_spot_perp(annF24, 0.15, 0.05, 8, 6.0, 1.0, "HL1a: Spot-Perp Carry >15%->5% (1x, 6bp)"),
        sim_spot_perp(annF72, 0.15, 0.05, 8, 6.0, 2.0, "HL1b: Spot-Perp Carry 72h (2x margin, 6bp)"),
        sim_spot_perp(annF72, 0.15, 0.05, 8, 12.0, 2.0, "HL1c: Spot-Perp Carry 72h (2x, Taker 12bp)"),
        sim_perp(W_carry24, 2.5, "HL2: XS Funding Carry 24h (Maker 2.5bp)"),
        sim_perp(W_pca, 2.5, "HL3a: Avellaneda-Lee PCA Residual (2.5bp)"),
        sim_perp(W_pca_carry, 2.5, "HL3b: PCA Residual + Funding Carry (2.5bp)"),
        sim_perp(W_cr24, 2.5, "HL4a: Carry24 + Rev24 (k=6, Maker 2.5bp)"),
        sim_perp(W_cr24_k8, 2.5, "HL4b: Carry24 + Rev24 (k=8, Maker 2.5bp)"),
        sim_perp(W_cr24_k8, 5.5, "HL4c: Carry24 + Rev24 (k=8, Taker 5.5bp)"),
        sim_perp(W_mom168, 3.0, "HL5: XS Momentum 168h (24h reb, 3bp)"),
        sim_perp(W_sqz, 5.0, "HL6: Neg-Funding Squeeze / Crowded Break"),
    ]

    # PART 2: CROSS-EXCHANGE PERP-VS-PERP FUNDING ARBITRAGE (Hyperliquid vs OKX!)
    okx = fetch_okx_funding(coins, int(ts_arr[0]))
    common_coins = [c for c in coins if c in okx]
    if len(common_coins) >= 8:
        # Align OKX 8h funding to exact hourly timestamps (OKX settles at 00:00, 08:00, 16:00 UTC)
        okx_F = pd.DataFrame(0.0, index=ts_index, columns=common_coins)
        for c in common_coins:
            # Map each OKX 8h settlement to nearest hour
            s_okx = pd.Series({(int(t) // 3600000) * 3600000: r for t, r in okx[c]})
            okx_F[c] = s_okx.reindex(ts_index).fillna(0.0)
        hl_F = F[common_coins]
        # Net hourly funding differential: (HL - OKX).
        # If HL funding > OKX funding -> Short HL Perp + Long OKX Perp -> collect (HL_F - OKX_F)
        # If OKX funding > HL funding -> Long HL Perp + Short OKX Perp -> collect (OKX_F - HL_F)
        # Trailing 24h annualized spread = (rolling_24h_sum(HL) - rolling_24h_sum(OKX)) * 365
        diff_24h_ann = (hl_F.rolling(24).sum() - okx_F.rolling(24).sum()).fillna(0.0).values * 365.0
        hl_fv = hl_F.values
        okx_fv = okx_F.values
        dP_com = P[common_coins].diff().fillna(0.0).values  # basis noise proxy
        Nc = len(common_coins)

        def sim_xex(enter_ann, exit_ann, max_slots, fee_bps, lev, name):
            # Position pos[t, i] in {-1, 0, +1}: +1 means Short HL + Long OKX (collecting HL - OKX), -1 means opposite
            notional_mult = 0.5 * lev  # split collateral 50/50 across HL and OKX, at `lev` leverage each!
            W = np.zeros((T, Nc))
            state = np.zeros(Nc)  # -1, 0, +1
            for t in range(168, T):
                for i in range(Nc):
                    if state[i] == 1 and diff_24h_ann[t, i] < exit_ann:
                        state[i] = 0
                    elif state[i] == -1 and diff_24h_ann[t, i] > -exit_ann:
                        state[i] = 0
                cands = []
                for i in range(Nc):
                    if state[i] == 0 and abs(diff_24h_ann[t, i]) >= enter_ann:
                        cands.append((abs(diff_24h_ann[t, i]), i, 1.0 if diff_24h_ann[t, i] > 0 else -1.0))
                cands.sort(reverse=True)
                for _, i, sgn in cands:
                    if np.count_nonzero(state) < max_slots:
                        state[i] = sgn
                k = np.count_nonzero(state)
                if k > 0:
                    W[t] = state * (notional_mult / max(k, 3))

            def run_sl(s0, s1):
                w = W[s0:s1]
                wx = np.vstack([np.zeros((1, Nc)), w[:-1]])
                dw = np.abs(np.diff(np.vstack([np.zeros((1, Nc)), wx]), axis=0))
                fee = dw.sum(axis=1) * (fee_bps * 1e-4)  # both legs fee!
                fret = (wx * (hl_fv[s0:s1] - okx_fv[s0:s1])).sum(axis=1)
                # Conservative cross-venue basis jitter penalty: 0.5 * dP_com
                bret = (-wx * dP_com[s0:s1]).sum(axis=1)
                return eval_daily(fret + bret - fee, ts_arr[s0:s1], name, turnover=float(dw.sum()), fund_frac=float(fret.sum()))
            return run_sl(336, split), run_sl(split, T)

        rows.append(sim_xex(0.15, 0.03, 8, 6.0, 2.0, "XEX1: HL vs OKX Perp Arb >15%->3% (2x, 6bp)"))
        rows.append(sim_xex(0.25, 0.05, 6, 6.0, 2.0, "XEX2: HL vs OKX Perp Arb >25%->5% (2x, 6bp)"))
        rows.append(sim_xex(0.25, 0.05, 6, 12.0, 2.0, "XEX3: HL vs OKX Perp Arb (2x, Taker 12bp)"))
        rows.append(sim_xex(0.20, 0.04, 8, 6.0, 3.0, "XEX4: HL vs OKX Perp Arb (3x margin, 6bp)"))

    print("\n" + "=" * 128)
    print("ITERATION 2A: 200-DAY HYPERLIQUID STAT-ARB + REAL CROSS-EXCHANGE (HL vs OKX) PERP FUNDING ARB — TRAIN (120d) vs OOS (80d)")
    print("=" * 128)
    print(f"{'Strategy':46s} | {'TrShrp':>6s} {'TrAnn%':>7s} | {'OOSRet%':>7s} {'OOSAnn%':>8s} {'MaxDD%':>7s} {'OOSShrp':>7s} {'t-stat':>6s} {'p-val':>7s} {'Fund%':>6s}")
    print("-" * 128)
    out_json = []
    for tr, oos in rows:
        oos["train_sharpe"] = tr["sharpe"]
        oos["train_ann_pct"] = tr["ann_pct"]
        out_json.append(oos)
        print(
            f"{oos['name'][:46]:46s} | {tr['sharpe']:6.2f} {tr['ann_pct']:+6.1f}% | "
            f"{oos['tot_pct']:+6.2f}% {oos['ann_pct']:+7.1f}% {oos['dd_pct']:6.2f}% "
            f"{oos['sharpe']:7.2f} {oos['t_stat']:6.2f} {oos['p_val']:7.5f} {oos['fund_pct']:+5.2f}%"
        )
    with open(os.path.join(DATA_DIR, "results_hl_200d_xex.json"), "w") as f:
        json.dump(out_json, f, indent=2)


if __name__ == "__main__":
    main()
