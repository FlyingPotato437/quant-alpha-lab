#!/usr/bin/env python3
"""Iteration 2C: 7-Year US Equity / Macro / Crypto High-Sharpe Systematic Strategies (2019-2026).
Strict Split: Train = 2019-2023 (5 yrs, 1258d), OOS Holdout = 2024-2026 (~3 yrs, 735d).
Properly credits T-bill yield (SHY) on idle daytime cash & tests Turn-of-Month, Overnight+SHY,
Vol-Targeted Multi-Asset Trend, Cross-Sectional 12-1m/3m Momentum, and Risk-Parity combinations.
"""
import json
import math
import os

import numpy as np
import pandas as pd

from bt_common import norm_cdf

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def eval_series(rets: pd.Series, name: str) -> dict:
    r = rets.dropna().values
    eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    tot = float((eq[-1] - 1.0) * 100.0)
    ann = float(((max(eq[-1], 1e-6)) ** (252.0 / max(1, len(r))) - 1.0) * 100.0)
    peak = np.maximum.accumulate(eq)
    dd = float(np.max((peak - eq) / peak) * 100.0)
    sd = float(r.std(ddof=1)) if len(r) > 2 else 0.0
    sh = float(r.mean() / sd * math.sqrt(252.0)) if sd > 0 else 0.0
    tstat = float(r.mean() / (sd / math.sqrt(len(r)))) if sd > 0 else 0.0
    pval = float(2.0 * (1.0 - norm_cdf(abs(tstat))))
    return {
        "name": name, "days": len(r), "tot_pct": round(tot, 2), "ann_pct": round(ann, 1),
        "dd_pct": round(dd, 2), "sharpe": round(sh, 2), "t_stat": round(tstat, 2), "p_val": round(pval, 5),
    }


def main():
    with open(os.path.join(DATA_DIR, "yahoo_7yr_daily.json")) as f:
        raw = json.load(f)

    idx = pd.Index([r[0] for r in raw["SPY"]], name="day")
    AC = pd.DataFrame({tk: pd.Series({r[0]: r[5] for r in rows}).reindex(idx).ffill() for tk, rows in raw.items()})
    OP = pd.DataFrame({tk: pd.Series({r[0]: r[1] for r in rows}).reindex(idx).ffill() for tk, rows in raw.items()})
    RC = pd.DataFrame({tk: pd.Series({r[0]: r[4] for r in rows}).reindex(idx).ffill() for tk, rows in raw.items()})
    R = AC.pct_change().fillna(0.0)
    # Daily SHY return proxy for risk-free T-bill cash yield
    rf_day = R["SHY"].clip(-0.005, 0.005)

    tr_m = idx < "2024-01-01"
    oos_m = idx >= "2024-01-01"

    def bt_ret(ret_s: pd.Series, name: str):
        return eval_series(ret_s[tr_m], name), eval_series(ret_s[oos_m], name)

    def bt_w(W: pd.DataFrame, fee_bps: float, name: str):
        Wl = W.shift(1).fillna(0.0)
        dw = Wl.diff().abs().fillna(0.0).sum(axis=1)
        ret = (Wl * R[W.columns]).sum(axis=1) - dw * (fee_bps * 1e-4)
        return bt_ret(ret, name)

    rows = []
    # 0. Benchmark SPY
    rows.append(bt_ret(R["SPY"], "BM0: Buy & Hold SPY"))

    # 1. QQQ Overnight Drift + Daytime T-Bill Interest (since overnight uses cash from 4pm->9:30am, idle 9:30am->4pm earns ~50% T-bill or full SHY when flat)
    on_qqq = (OP["QQQ"] / RC["QQQ"].shift(1) - 1.0).fillna(0.0) - 2.0 * 1e-4
    on_spy = (OP["SPY"] / RC["SPY"].shift(1) - 1.0).fillna(0.0) - 2.0 * 1e-4
    above200 = (AC["SPY"] > AC["SPY"].rolling(200).mean()).shift(1).astype("boolean").fillna(False).to_numpy(dtype=bool)
    ret_on_qqq = pd.Series(np.where(above200, on_qqq.values, rf_day.values), index=idx)
    rows.append(bt_ret(ret_on_qqq, "Q1: QQQ Overnight (SPY>200d) + SHY When Flat"))

    # 2. Turn-of-Month Calendar Liquidity Anomaly (last 2 trading days + first 3 trading days of each month!)
    dt_idx = pd.to_datetime(idx)
    tom = np.zeros(len(idx), dtype=bool)
    # Identify trading day index within each month (strictly deterministic calendar, zero lookahead!)
    months = dt_idx.to_period("M")
    for m_val in months.unique():
        pos = np.where(months == m_val)[0]
        if len(pos) >= 5:
            tom[pos[:3]] = True   # first 3 trading days
            tom[pos[-2:]] = True  # last 2 trading days
    # Account for ~2 roundtrips/month (4 bps/month)
    tom_changes = np.abs(np.diff(np.concatenate([[0], tom.astype(int)])))
    ret_tom_qqq = pd.Series(np.where(tom, R["QQQ"].values, rf_day.values) - tom_changes * 2e-4, index=idx)
    ret_tom_spy = pd.Series(np.where(tom, R["SPY"].values, rf_day.values) - tom_changes * 2e-4, index=idx)
    rows.append(bt_ret(ret_tom_spy, "Q2a: Turn-of-Month SPY (5d/mo) + SHY"))
    rows.append(bt_ret(ret_tom_qqq, "Q2b: Turn-of-Month QQQ (5d/mo) + SHY"))

    # 3. Volatility-Adjusted Momentum on 14 Mega-Cap Leaders (Top-4 by Sharpe(63d) & >200d SMA, weekly rebal!)
    stocks = ["NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "TSLA", "AMD", "AVGO", "NFLX", "JPM", "GS", "XOM", "LLY"]
    mom63 = AC[stocks].pct_change(63)
    mom21 = AC[stocks].pct_change(21)
    vol63 = R[stocks].rolling(63).std() * math.sqrt(252)
    sma200 = AC[stocks].rolling(200).mean()
    score_mom = (0.6 * mom63 + 0.4 * mom21) / vol63.clip(lower=0.10)
    W_lead = pd.DataFrame(0.0, index=idx, columns=stocks + ["SHY"])
    for t in range(200, len(idx)):
        if t % 5 == 0:
            sc = score_mom.iloc[t]
            valid = [s for s in stocks if AC[s].iloc[t] > sma200[s].iloc[t] and sc[s] > 0]
            valid.sort(key=lambda s: -sc[s])
            picks = valid[:4]
            if picks:
                iv = np.array([1.0 / max(vol63[s].iloc[t], 0.12) for s in picks])
                ws = iv / iv.sum()
                for s, wv in zip(picks, ws):
                    W_lead.iloc[t, W_lead.columns.get_loc(s)] = wv
            else:
                W_lead.iloc[t, W_lead.columns.get_loc("SHY")] = 1.0
        else:
            W_lead.iloc[t] = W_lead.iloc[t - 1]
    rows.append(bt_w(W_lead, 5.0, "Q3: Top-4 Vol-Adj Momentum Leaders (Weekly)"))

    # 4. Diversified Multi-Asset Trend + Risk Parity (SPY, QQQ, GLD, TLT, XLE, BTC-USD, target 16% vol!)
    assets = ["SPY", "QQQ", "GLD", "TLT", "XLE", "BTC-USD"]
    W_ma = pd.DataFrame(0.0, index=idx, columns=assets + ["SHY"])
    for a in assets:
        m_sig = 0.34 * AC[a].pct_change(21) + 0.33 * AC[a].pct_change(63) + 0.33 * AC[a].pct_change(126)
        v_a = R[a].rolling(20).std() * math.sqrt(252)
        W_ma[a] = np.where(m_sig > 0, (0.045 / v_a.clip(lower=0.06)).clip(0.0, 0.50), 0.0)
    gross = W_ma[assets].sum(axis=1)
    cap = np.where(gross > 1.5, 1.5 / gross, 1.0)
    for a in assets:
        W_ma[a] = W_ma[a] * cap
    W_ma["SHY"] = (1.0 - W_ma[assets].sum(axis=1)).clip(lower=0.0)
    rows.append(bt_w(W_ma, 5.0, "Q4: 6-Asset Vol-Targeted Trend (inc. GLD+BTC)"))

    # 5. Pure BTC Trend-Following (21d/63d Dual-SMA + Vol Targeting, idle in SHY!)
    btc_m = (AC["BTC-USD"] > AC["BTC-USD"].rolling(50).mean()) & (AC["BTC-USD"].pct_change(21) > 0)
    btc_v = R["BTC-USD"].rolling(20).std() * math.sqrt(252)
    W_btc = pd.DataFrame(0.0, index=idx, columns=["BTC-USD", "SHY"])
    W_btc["BTC-USD"] = np.where(btc_m, (0.35 / btc_v.clip(lower=0.25)).clip(0.0, 1.0), 0.0)
    W_btc["SHY"] = 1.0 - W_btc["BTC-USD"]
    rows.append(bt_w(W_btc, 8.0, "Q5: BTC Vol-Targeted Trend (50d SMA+21d Mom)"))

    # 6. Master Diversified Ensemble: 35% Q4 (Multi-Asset Trend) + 30% Q3 (Vol-Adj Leaders) + 20% Q1 (Overnight QQQ) + 15% Q2b (Turn-of-Month QQQ)
    r_q4 = (W_ma.shift(1).fillna(0.0) * R[W_ma.columns]).sum(axis=1) - W_ma.shift(1).diff().abs().fillna(0.0).sum(axis=1) * 5e-4
    r_q3 = (W_lead.shift(1).fillna(0.0) * R[W_lead.columns]).sum(axis=1) - W_lead.shift(1).diff().abs().fillna(0.0).sum(axis=1) * 5e-4
    r_master = 0.35 * r_q4 + 0.30 * r_q3 + 0.20 * ret_on_qqq + 0.15 * ret_tom_qqq
    rows.append(bt_ret(r_master, "Q6: Master 4-Sleeve Ensemble (Unlevered 1x)"))
    # 1.5x Vol-Targeted Master Ensemble (deduct 5% margin financing on the extra 0.5x!)
    r_master_15 = 1.5 * r_master - 0.5 * (0.05 / 252.0)
    rows.append(bt_ret(r_master_15, "Q7: Master 4-Sleeve Ensemble (1.5x Margin)"))

    print("=" * 124)
    print("ITERATION 2C: 7-YEAR MULTI-ASSET / EQUITY / MACRO QUANT — TRAIN (2019-2023, 5yr) vs STRICT OOS (2024-2026, ~3yr)")
    print("=" * 124)
    print(f"{'Strategy':46s} | {'TrShrp':>6s} {'TrAnn%':>7s} {'TrDD%':>6s} | {'OOSRet%':>7s} {'OOSAnn%':>8s} {'MaxDD%':>7s} {'OOSShrp':>7s} {'t-stat':>6s} {'p-val':>7s}")
    print("-" * 124)
    out_json = []
    for tr, oos in rows:
        oos["train_sharpe"] = tr["sharpe"]
        oos["train_ann_pct"] = tr["ann_pct"]
        oos["train_dd_pct"] = tr["dd_pct"]
        out_json.append(oos)
        print(
            f"{oos['name'][:46]:46s} | {tr['sharpe']:6.2f} {tr['ann_pct']:+6.1f}% {tr['dd_pct']:5.1f}% | "
            f"{oos['tot_pct']:+6.1f}% {oos['ann_pct']:+7.1f}% {oos['dd_pct']:6.2f}% "
            f"{oos['sharpe']:7.2f} {oos['t_stat']:6.2f} {oos['p_val']:7.5f}"
        )
    with open(os.path.join(DATA_DIR, "results_equities_iter2.json"), "w") as f:
        json.dump(out_json, f, indent=2)


if __name__ == "__main__":
    main()
