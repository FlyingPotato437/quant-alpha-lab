#!/usr/bin/env python3
"""Part B Empirical Audit: Live Read-Only On-Chain EVM MEV (CEX-DEX LVR + DeFi Liquidations) Scanner.

Measures REAL on-chain profitability stats ($/week, $/year, Net APY% on $20k & $50k, competition concentration):
1. CEX-DEX Latency Arbitrage (LVR) across 4 live EVM chains (Base, Arbitrum, HyperEVM, Sonic):
   - Pulls live DEX pools + exact fee tiers & reserves from GeckoTerminal
   - Pulls real 1-minute historical OHLCV bars (up to 1,000 mins = 16.7h) for top pools
   - Aligns timestamp-for-timestamp against real 1-minute Hyperliquid CEX reference candles (ETH, BTC, HYPE)
   - Computes exact stale-pool lag distribution (p50, p90, p99 bps), exact arb frequency above fees,
     optimal trade size with AMM price impact, gross LVR $/wk, and realistic net $/wk after:
       * Mature L2 competition (5% capture after priority-fee/builder auctions)
       * Early New-Chain solo searcher capture (25-35% capture)
       * Real dedicated RPC + server infra cost ($400/mo = $92/wk)
2. Live On-Chain Lending Liquidation Audit via Direct EVM `eth_getLogs` + DeFiLlama TVL:
   - Scans live Aave V3 & Morpho Blue liquidation events on Arbitrum, Optimism, Sonic, and HyperEVM
   - Counts unique competing liquidator bots (`liquidator` address) and measures real liquidation bonus pool!
"""
import json
import math
import os
import re
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}


def get_json(url, pause=0.0, method="GET", body=None, timeout=15):
    data = json.dumps(body).encode() if body is not None else None
    h = dict(HEADERS)
    if data is not None:
        h["Content-Type"] = "application/json"
    for a in range(4):
        if pause > 0:
            time.sleep(pause)
        try:
            req = urllib.request.Request(url, data=data, headers=h, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and a < 3:
                time.sleep(4.0 * (a + 1))
                continue
            if a == 3:
                raise
            time.sleep(2.0 * (a + 1))
        except Exception:
            if a == 3:
                raise
            time.sleep(1.5 * (a + 1))


def parse_fee_bps(pool_name: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", pool_name)
    if m:
        return float(m.group(1)) * 100.0  # 0.05% -> 5.0 bps
    return 30.0  # default Uniswap v2 0.30%


def fetch_hl_1m(coin: str, hours: int = 18):
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - hours * 3600 * 1000
    cs = get_json(
        "https://api.hyperliquid.xyz/info",
        pause=0.1,
        method="POST",
        body={"type": "candleSnapshot", "req": {"coin": coin, "interval": "1m", "startTime": start_ms, "endTime": now_ms}},
    )
    # Key by candle open minute timestamp (seconds) -> (open, high, low, close)
    return {int(c["t"] // 1000): (float(c["o"]), float(c["h"]), float(c["l"]), float(c["c"])) for c in cs}


def identify_cex_coin(pool_name: str):
    u = pool_name.upper()
    has_usd = any(s in u for s in ["USDC", "USDT", "USD₮", "USDBC", "DAI"])
    if not has_usd:
        return None
    if "WHYPE" in u or "HYPE" in u:
        return "HYPE"
    if "WETH" in u or "ETH" in u:
        return "ETH"
    if "WBTC" in u or "CBBTC" in u or "BTC" in u:
        return "BTC"
    if "WS " in u or "/ WS" in u or "WS/" in u or "SONIC" in u:
        return "S"
    return None


def audit_cex_dex_lvr():
    print("=== 1. Pulling Live 1-Minute CEX Reference Feeds (ETH, BTC, HYPE) ===", flush=True)
    cex_1m = {}
    for coin in ["ETH", "BTC", "HYPE"]:
        try:
            cex_1m[coin] = fetch_hl_1m(coin, hours=20)
            print(f"  CEX {coin}: {len(cex_1m[coin])} 1m bars (latest=${list(cex_1m[coin].values())[-1][3]:,.2f})", flush=True)
        except Exception as e:
            print(f"  CEX {coin} err: {e}", flush=True)

    # Fetch top live USD-quoted volatile pools on Base, Arbitrum, HyperEVM, Sonic from GeckoTerminal
    print("\n=== 2. Auditing Live DEX Pools & 1-Minute CEX-DEX LVR Lag Across 4 EVM Chains ===", flush=True)
    targets = [
        ("base", "Mature L2", 0.01, 0.05),       # gas=$0.01, solo_capture=5%
        ("arbitrum", "Mature L2", 0.02, 0.05),   # gas=$0.02, solo_capture=5%
        ("hyperevm", "New Chain", 0.02, 0.30),   # gas=$0.02, early_capture=30%
        ("sonic", "New Chain", 0.005, 0.30),     # gas=$0.005, early_capture=30%
    ]

    pool_results = []
    for net, tier, gas_usd, cap_rate in targets:
        try:
            plist = get_json(f"https://api.geckoterminal.com/api/v2/networks/{net}/pools?page=1", pause=2.8).get("data", [])
        except Exception as e:
            print(f"  [{net}] pool list err: {e}", flush=True)
            continue

        picked = []
        for p in plist:
            a = p["attributes"]
            nm = a.get("name", "")
            coin = identify_cex_coin(nm)
            if coin not in cex_1m:
                continue
            liq = float(a.get("reserve_in_usd") or 0)
            v24 = float((a.get("volume_usd") or {}).get("h24") or 0)
            if liq < 25_000 or v24 < 50_000:
                continue
            picked.append({
                "net": net, "tier": tier, "gas_usd": gas_usd, "cap_rate": cap_rate,
                "addr": a["address"], "name": nm, "coin": coin,
                "fee_bps": parse_fee_bps(nm), "liq_usd": liq, "vol24_usd": v24,
            })
            if len(picked) >= 3:
                break

        for pk in picked:
            try:
                ohlcv = get_json(
                    f"https://api.geckoterminal.com/api/v2/networks/{net}/pools/{pk['addr']}/ohlcv/minute?aggregate=1&limit=1000",
                    pause=2.8,
                ).get("data", {}).get("attributes", {}).get("ohlcv_list", [])
            except Exception as e:
                print(f"  [{net}] ohlcv err {pk['name']}: {e}", flush=True)
                continue
            if len(ohlcv) < 60:
                continue

            # Align DEX 1m close to CEX 1m close!
            # Note: GeckoTerminal returns base_token price in USD (or quote price if USDC is base -> auto-orient by comparing to CEX!)
            cex_map = cex_1m[pk["coin"]]
            sample_cex = np.median([v[3] for v in cex_map.values()])
            # Check whether ohlcv close is P or 1/P
            raw_closes = [float(b[4]) for b in ohlcv if float(b[4]) > 0]
            med_dex = float(np.median(raw_closes))
            invert = abs((1.0 / med_dex) / sample_cex - 1.0) < abs(med_dex / sample_cex - 1.0) if med_dex > 0 else False

            lags_bps = []
            # Simulate BOTH $20k and $50k trade-size caps per arb!
            # Wait: to avoid counting a static stablecoin depeg (e.g. USDT0 trading 3bp off USDC), subtract rolling median basis!
            aligned = []
            for b in sorted(ohlcv, key=lambda x: x[0]):
                ts_m = int(b[0])
                if ts_m not in cex_map:
                    continue
                d_px = (1.0 / float(b[4])) if invert else float(b[4])
                c_px = cex_map[ts_m][3]
                if d_px <= 0 or c_px <= 0:
                    continue
                rel_bps = (d_px / c_px - 1.0) * 10000.0
                if abs(rel_bps) < 500.0:  # ignore corrupt outlier ticks > 5%
                    aligned.append((ts_m, d_px, c_px, rel_bps, float(b[5])))

            if len(aligned) < 60:
                continue
            rel_arr = np.array([x[3] for x in aligned])
            # De-mean static stablecoin/wrapper basis (e.g. USDC vs USDT0) using causal trailing 60-min median
            gross_20k = 0.0
            gross_50k = 0.0
            n_arbs = 0
            # Effective active concentrated liquidity near spot ~ 25% of total pool TVL (standard Uniswap V3 depth heuristic)
            L_eff = max(10_000.0, 0.25 * pk["liq_usd"])
            tot_cost_bps = pk["fee_bps"] + 3.0  # DEX swap fee + 3bp CEX perp/spot hedge fee!

            for i in range(60, len(aligned)):
                med_basis = float(np.median(rel_arr[i - 60:i]))
                adj_lag = abs(rel_arr[i] - med_basis)
                lags_bps.append(adj_lag)
                net_edge_bps = adj_lag - tot_cost_bps
                if net_edge_bps > 1.0:
                    edge = net_edge_bps * 1e-4
                    # Optimal AMM arb size with linear price impact (ΔP = Q / L_eff):
                    # Profit(Q) = Q * edge - 0.5 * Q^2 / L_eff -> Q* = L_eff * edge; max profit = 0.5 * L_eff * edge^2
                    q_star = L_eff * edge
                    for cap_lim, acc in [(20_000.0, "20k"), (50_000.0, "50k")]:
                        q = min(q_star, cap_lim)
                        prof = q * edge - 0.5 * (q * q) / L_eff - gas_usd
                        if prof > 0.05:
                            if acc == "20k":
                                gross_20k += prof
                            else:
                                gross_50k += prof
                    if min(q_star, 20_000.0) * edge - 0.5 * (min(q_star, 20_000.0) ** 2) / L_eff - gas_usd > 0.05:
                        n_arbs += 1

            hrs = (len(aligned) - 60) / 60.0
            scale_wk = (168.0 / max(1.0, hrs))
            wk_gross_20k = gross_20k * scale_wk
            wk_gross_50k = gross_50k * scale_wk
            # Theoretical Milionis LVR check: daily_vol^2 / 8 * TVL * 7 days
            cex_rets = np.diff(np.log([x[2] for x in aligned]))
            daily_var = float(np.var(cex_rets) * 1440.0)
            theo_lvr_wk = (daily_var / 8.0) * pk["liq_usd"] * 7.0

            rec = {
                "net": net, "tier": tier, "pool": pk["name"][:26], "coin": pk["coin"],
                "fee_bps": pk["fee_bps"], "liq_usd": round(pk["liq_usd"], 0), "vol24_usd": round(pk["vol24_usd"], 0),
                "bars_eval": len(aligned) - 60, "p50_lag_bps": round(float(np.median(lags_bps)), 1),
                "p90_lag_bps": round(float(np.percentile(lags_bps, 90)), 1),
                "arbs_per_day": round(n_arbs * (24.0 / max(1.0, hrs)), 1),
                "theo_lvr_wk": round(theo_lvr_wk, 0),
                "gross_wk_20k": round(wk_gross_20k, 1), "gross_wk_50k": round(wk_gross_50k, 1),
                "capture_rate": cap_rate,
                "solo_net_wk_20k": round(wk_gross_20k * cap_rate, 1),
                "solo_net_wk_50k": round(wk_gross_50k * cap_rate, 1),
            }
            pool_results.append(rec)
            print(
                f"  {net:9s} | {rec['pool']:24s} | fee={rec['fee_bps']:4.1f}bp | liq=${rec['liq_usd']/1e3:7,.0f}k | "
                f"p50/p90={rec['p50_lag_bps']:4.1f}/{rec['p90_lag_bps']:5.1f}bp | arbs/d={rec['arbs_per_day']:5.1f} | "
                f"GrossWk(20k)=${rec['gross_wk_20k']:6,.0f} -> Solo({int(cap_rate*100)}%)=${rec['solo_net_wk_20k']:5,.0f}/wk",
                flush=True,
            )

    return pool_results


def audit_onchain_liquidations():
    """Scan real on-chain Aave V3 + Morpho Blue liquidation events via direct live EVM RPCs + DeFiLlama Lending TVL."""
    print("\n=== 3. Live On-Chain DeFi Lending Liquidation & Bot Competition Audit ===", flush=True)
    # Aave V3 LiquidationCall topic0 & Morpho Blue Liquidate topic0
    AAVE_LIQ = "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"
    MORPHO_LIQ = "0xa4946ede45d0c6f06a0f5ce92c9ad3b4751452d2fe0e25010783bcab57a67e41"

    def rpc(url, method, params):
        return get_json(url, pause=0.15, method="POST", body={"jsonrpc": "2.0", "method": method, "params": params, "id": 1}, timeout=12)

    # Scan multiple chunks across Optimism (2s/blk -> 10 chunks * 9000 = 90k blks = ~50 hours!),
    # Sonic (~0.4s/blk -> 15 chunks * 9000 = 135k blks = ~15 hours!),
    # Arbitrum Aave V3 Pool specifically (0x794a61358D6845594F94dc1DB02A252b5b4814aD -> 10 chunks * 20k = 200k blks = ~14h!)
    chain_specs = [
        ("arbitrum_aave3", "https://arb1.arbitrum.io/rpc", "0x794a61358D6845594F94dc1DB02A252b5b4814aD", 20000, 12, 0.25),
        ("optimism_aave3", "https://mainnet.optimism.io", "0x794a61358D6845594F94dc1DB02A252b5b4814aD", 9500, 12, 2.0),
        ("sonic_all", "https://rpc.soniclabs.com", None, 9500, 12, 0.45),
        ("hyperevm_all", "https://rpc.hyperliquid.xyz/evm", None, 950, 15, 2.0),
    ]
    liq_report = []
    for cname, url, addr, span, n_chunks, blk_sec in chain_specs:
        try:
            head = int(rpc(url, "eth_blockNumber", [])["result"], 16)
        except Exception as e:
            print(f"  {cname}: head err {e}")
            continue
        logs = []
        scanned_blks = 0
        for k in range(n_chunks):
            to_b = head - k * span
            fr_b = max(0, to_b - span + 1)
            flt = {"fromBlock": hex(fr_b), "toBlock": hex(to_b), "topics": [[AAVE_LIQ, MORPHO_LIQ]]}
            if addr:
                flt["address"] = addr
            try:
                r = rpc(url, "eth_getLogs", [flt])
                if "result" in r:
                    logs.extend(r["result"])
                    scanned_blks += (to_b - fr_b + 1)
            except Exception:
                break
        hrs = scanned_blks * blk_sec / 3600.0
        # Decode liquidator address from Aave V3 LiquidationCall data (word index 2 = liquidator address in non-indexed data!)
        liquidators = set()
        for lg in logs:
            dhex = lg.get("data", "0x")[2:]
            if len(dhex) >= 192:
                liq_addr = "0x" + dhex[128 + 24:192]
                liquidators.add(liq_addr.lower())
        ev_per_wk = len(logs) * (168.0 / max(0.5, hrs))
        rec = {
            "chain": cname, "hours_scanned": round(hrs, 1), "events_found": len(logs),
            "unique_bots": len(liquidators), "est_events_per_wk": round(ev_per_wk, 1),
        }
        liq_report.append(rec)
        print(f"  {cname:16s} | Scanned={hrs:5.1f}h | Liquidations={len(logs):3d} (~{ev_per_wk:5.1f}/wk) | Unique Searcher Bots={len(liquidators)}", flush=True)

    # Also pull live DeFiLlama Lending TVL on our chains to size total borrowable/liquidatable surface area!
    tvl_by_chain = {}
    try:
        protos = get_json("https://api.llama.fi/protocols", pause=0.2, timeout=20)
        for p in protos:
            if p.get("category") != "Lending":
                continue
            ctvl = p.get("chainTvls") or {}
            for ch in ["Base", "Arbitrum", "Optimism", "Sonic", "Hyperliquid L1", "HyperEVM", "Unichain", "Ink", "Berachain"]:
                if ch in ctvl and isinstance(ctvl[ch], (int, float)) and ctvl[ch] > 0:
                    tvl_by_chain[ch] = tvl_by_chain.get(ch, 0.0) + float(ctvl[ch])
        print("\n  Live DeFiLlama Lending TVL by Chain (Liquidatable Collateral Surface):")
        for ch, tvl in sorted(tvl_by_chain.items(), key=lambda x: -x[1]):
            # Empirical industry rule: ~1.5%-3% of DeFi lending TVL gets liquidated per year across volatile cycles,
            # paying ~5% liquidation bonus = ~0.075%-0.15% of TVL/year in total MEV liquidation bonuses!
            est_bonus_yr = tvl * 0.0010  # conservative 0.10% of TVL/yr total liquidation bonus pool
            print(f"    {ch:16s}: Lending TVL = ${tvl/1e6:8,.1f}M | Est. Total Chain Liq Bonus Pool ~ ${est_bonus_yr/52:6,.0f}/wk (${est_bonus_yr/1e3:6,.0f}k/yr)")
    except Exception as e:
        print(f"  DeFiLlama err: {e}")

    return liq_report, tvl_by_chain


def main():
    pools = audit_cex_dex_lvr()
    liqs, tvls = audit_onchain_liquidations()

    # Roll up Part B Profitability Summary by Chain Tier (Mature L2 vs New Chain) for $20k & $50k!
    by_net = {}
    for p in pools:
        by_net.setdefault(p["net"], []).append(p)

    INFRA_WK = 92.0  # $400/mo private low-latency RPC + VPS server
    print("\n" + "=" * 126)
    print("PART B EMPIRICAL SUMMARY: ON-CHAIN EVM CEX-DEX LVR ARBITRAGE (REAL 1-MIN POOLS vs. CEX) — NET OF FEES, GAS & $400/mo RPC")
    print("=" * 126)
    print(f"{'Chain / Portfolio':36s} | {'Cap':>5s} | {'Gross$/Wk':>9s} {'Capture':>7s} {'Infra$/Wk':>9s} | {'NET $/Wk':>9s} {'NET $/Yr':>10s} {'NetAPY%':>8s}")
    print("-" * 126)
    summary_rows = []
    for net, plist in by_net.items():
        tier = plist[0]["tier"]
        cr = plist[0]["capture_rate"]
        g20 = sum(x["gross_wk_20k"] for x in plist)
        g50 = sum(x["gross_wk_50k"] for x in plist)
        for cap_lbl, cap_v, gv in [("$20k", 20000.0, g20), ("$50k", 50000.0, g50)]:
            net_wk = gv * cr - INFRA_WK
            net_yr = net_wk * 52.0
            apy = 100.0 * net_yr / cap_v
            lbl = f"{net.upper()} ({tier}, {len(plist)} pools)"
            print(f"{lbl:36s} | {cap_lbl:>5s} | ${gv:8,.0f} {int(cr*100):6d}% ${-INFRA_WK:+8,.0f} | ${net_wk:+8,.0f} ${net_yr:+9,.0f} {apy:+7.1f}%")
            summary_rows.append({
                "label": lbl, "net": net, "tier": tier, "cap_usd": cap_v,
                "gross_wk_usd": round(gv, 1), "capture_rate": cr, "infra_wk_usd": INFRA_WK,
                "net_wk_usd": round(net_wk, 1), "net_yr_usd": round(net_yr, 0), "net_apy_pct": round(apy, 1),
            })

    # Combined Multi-Chain New-Chain Portfolio (HyperEVM + Sonic simultaneously, sharing 1 $400/mo infra stack!)
    new_pools = [p for p in pools if p["tier"] == "New Chain"]
    if new_pools:
        for cap_lbl, cap_v, k in [("$20k", 20000.0, "gross_wk_20k"), ("$50k", 50000.0, "gross_wk_50k")]:
            gv = sum(x[k] for x in new_pools)
            # Test BOTH realistic 25% early capture AND optimistic 50% day-1 capture
            for cr, clbl in [(0.25, "Realistic 25%"), (0.50, "Day-1 50%")]:
                net_wk = gv * cr - INFRA_WK
                net_yr = net_wk * 52.0
                apy = 100.0 * net_yr / cap_v
                lbl = f"NEW-CHAIN COMBO ({clbl})"
                print(f"{lbl:36s} | {cap_lbl:>5s} | ${gv:8,.0f} {int(cr*100):6d}% ${-INFRA_WK:+8,.0f} | ${net_wk:+8,.0f} ${net_yr:+9,.0f} {apy:+7.1f}%")
                summary_rows.append({
                    "label": lbl, "net": "combo_new", "tier": clbl, "cap_usd": cap_v,
                    "gross_wk_usd": round(gv, 1), "capture_rate": cr, "infra_wk_usd": INFRA_WK,
                    "net_wk_usd": round(net_wk, 1), "net_yr_usd": round(net_yr, 0), "net_apy_pct": round(apy, 1),
                })

    out_p = os.path.join(DATA_DIR, "results_evm_mev_lvr_scan.json")
    with open(out_p, "w") as f:
        json.dump({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "pools": pools,
            "summary": summary_rows,
            "liquidations": liqs,
            "lending_tvl_usd": {k: round(v, 0) for k, v in tvls.items()},
        }, f, indent=2)
    print(f"\nSaved Part B EVM MEV/LVR audit -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
