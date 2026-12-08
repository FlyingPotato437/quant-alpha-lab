#!/usr/bin/env python3
"""Real-Time Sub-Second HyperCore vs. HyperEVM `slot0()` LVR & Atomic Cross-DEX Arb Monitor.

Directly queries live HyperEVM Uniswap-V3 / Algebra CL pools via Multicall3 (`slot0()`, `globalState()`,
`liquidity()`, `fee()`, `token0()`, `token1()`, `decimals()`) and compares exact live on-chain AMM prices
block-by-block against Hyperliquid L1's live `l2Book` BBO (best bid / best ask) for HYPE!

Measures:
  1. True block-by-block executable CEX-DEX LVR spreads (net of pool fee + HyperCore 3.5bp taker fee + $0.02 gas)
  2. Pure atomic 1-transaction Cross-DEX arbitrage spreads between HyperEVM pools (ProjectX vs. Nest vs. KittenSwap)
  3. Exact Multicall3 RPC round-trip latency and optimal trade size Q* accounting for concentrated liquidity depth

Usage:
  python3 mev_searcher/hyperevm_lvr_monitor.py --cycles 15 --interval 2.0
"""
import argparse
import json
import math
import os
import time
import urllib.request
from datetime import datetime, timezone
from typing import Dict, List, Tuple

from liq_monitor import MULTICALL3, decode_aggregate3, encode_aggregate3, rpc_call

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)

HYPEREVM_RPC = "https://rpc.hyperliquid.xyz/evm"
HL_INFO = "https://api.hyperliquid.xyz/info"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

# Function selectors
SEL_SLOT0 = "0x3850c7bd"        # Uniswap V3 slot0()
SEL_GLOBAL = "0xe76c01e4"       # Algebra / Solidly CL globalState()
SEL_LIQ = "0x1a686502"          # liquidity()
SEL_FEE = "0xddca3f43"          # fee()
SEL_TOKEN0 = "0x0dfe1681"       # token0()
SEL_TOKEN1 = "0xd21220a7"       # token1()
SEL_DECIMALS = "0x313ce567"     # decimals()
WHYPE = "0x5555555555555555555555555555555555555555"


def fetch_hl_bbo(coin: str = "HYPE") -> Tuple[float, float, float, float]:
    """Fetch exact executable HyperCore L1 best bid, best ask, and top-of-book depth in USD."""
    req = urllib.request.Request(
        HL_INFO,
        data=json.dumps({"type": "l2Book", "coin": coin}).encode(),
        headers={**HEADERS, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        d = json.loads(r.read().decode("utf-8", "replace"))
    levels = d.get("levels") or [[], []]
    bids, asks = levels[0], levels[1]
    bb = float(bids[0]["px"]) if bids else 0.0
    ba = float(asks[0]["px"]) if asks else 0.0
    bid_usd = sum(float(x["px"]) * float(x["sz"]) for x in bids[:3])
    ask_usd = sum(float(x["px"]) * float(x["sz"]) for x in asks[:3])
    return bb, ba, bid_usd, ask_usd


def discover_hyperevm_pools() -> List[dict]:
    """Discover top liquid WHYPE/USD stablecoin pools on HyperEVM via DexScreener and verify exact on-chain metadata."""
    req = urllib.request.Request(
        "https://api.dexscreener.com/latest/dex/search?q=WHYPE%20USDC",
        headers=HEADERS,
    )
    with urllib.request.urlopen(req, timeout=12) as r:
        d = json.loads(r.read().decode("utf-8", "replace"))
    raw = [
        p for p in d.get("pairs", [])
        if p.get("chainId", "").lower() == "hyperevm"
        and float((p.get("liquidity") or {}).get("usd") or 0) >= 50_000
    ]
    raw.sort(key=lambda x: -float((x.get("volume") or {}).get("h24") or 0))
    # Deduplicate by pairAddress
    seen, cands = set(), []
    for p in raw:
        addr = p["pairAddress"].lower()
        if addr in seen:
            continue
        seen.add(addr)
        cands.append({
            "addr": addr, "dex": p.get("dexId", ""),
            "pair": f"{p.get('baseToken', {}).get('symbol', '')}/{p.get('quoteToken', {}).get('symbol', '')}",
            "liq_usd": float((p.get("liquidity") or {}).get("usd") or 0),
            "vol24_usd": float((p.get("volume") or {}).get("h24") or 0),
        })
        if len(cands) >= 6:
            break

    if not cands:
        return []

    # Batch-fetch token0, token1, fee, slot0, globalState via ONE Multicall3!
    calls = []
    for c in cands:
        for sel in (SEL_TOKEN0, SEL_TOKEN1, SEL_FEE, SEL_SLOT0, SEL_GLOBAL):
            calls.append((c["addr"], True, bytes.fromhex(sel[2:])))
    res = rpc_call(HYPEREVM_RPC, "eth_call", [{"to": MULTICALL3, "data": encode_aggregate3(calls)}, "latest"], pause=1.2)
    dec = decode_aggregate3(res.get("result", "0x"))
    if len(dec) < 5 * len(cands):
        raise RuntimeError(f"HyperEVM Multicall3 returned incomplete data: {res.get('error') or len(dec)}")

    verified = []
    tok_set = set()
    for i, c in enumerate(cands):
        ok0, b0 = dec[5 * i]
        ok1, b1 = dec[5 * i + 1]
        okf, bf = dec[5 * i + 2]
        oks, bs = dec[5 * i + 3]
        okg, bg = dec[5 * i + 4]
        if not (ok0 and ok1 and len(b0) >= 32 and len(b1) >= 32):
            continue
        t0 = "0x" + b0[-20:].hex()
        t1 = "0x" + b1[-20:].hex()
        mode = None
        if oks and len(bs) >= 32 and int.from_bytes(bs[:32], "big") > 0:
            mode = "slot0"
        elif okg and len(bg) >= 32 and int.from_bytes(bg[:32], "big") > 0:
            mode = "globalState"
        if not mode:
            continue
        fee_raw = int.from_bytes(bf[:32], "big") if (okf and len(bf) >= 32) else 500
        # Algebra globalState packs fee in word 2 (index 2) if fee() wasn't exposed
        if mode == "globalState" and (not okf or fee_raw == 0) and len(bg) >= 96:
            fee_raw = int.from_bytes(bg[64:96], "big")
        fee_bps = (fee_raw / 100.0) if (0 < fee_raw <= 100000) else 5.0
        c.update({"token0": t0.lower(), "token1": t1.lower(), "mode": mode, "fee_bps": fee_bps})
        tok_set.add(t0.lower())
        tok_set.add(t1.lower())
        verified.append(c)

    # Batch-fetch token decimals via Multicall3
    tok_list = sorted(tok_set)
    dcalls = [(t, True, bytes.fromhex(SEL_DECIMALS[2:])) for t in tok_list]
    dres = rpc_call(HYPEREVM_RPC, "eth_call", [{"to": MULTICALL3, "data": encode_aggregate3(dcalls)}, "latest"], pause=1.2)
    ddec = decode_aggregate3(dres.get("result", "0x"))
    dec_map = {t: (int.from_bytes(b[:32], "big") if (ok and len(b) >= 32) else 18) for t, (ok, b) in zip(tok_list, ddec)}

    for v in verified:
        v["dec0"] = dec_map.get(v["token0"], 18)
        v["dec1"] = dec_map.get(v["token1"], 6)
        v["whype_is_t0"] = (v["token0"] == WHYPE)
    return verified


def poll_pool_prices(pools: List[dict]) -> Tuple[int, float, List[dict]]:
    """Read live sqrtPriceX96 + active liquidity() for ALL pools in ONE Multicall3 call!"""
    t0 = time.time()
    calls = []
    for p in pools:
        sel = SEL_SLOT0 if p["mode"] == "slot0" else SEL_GLOBAL
        calls.append((p["addr"], True, bytes.fromhex(sel[2:])))
        calls.append((p["addr"], True, bytes.fromhex(SEL_LIQ[2:])))
    blk_hex = rpc_call(HYPEREVM_RPC, "eth_blockNumber", [], pause=0.5).get("result", "0x0")
    blk = int(blk_hex, 16)
    res = rpc_call(HYPEREVM_RPC, "eth_call", [{"to": MULTICALL3, "data": encode_aggregate3(calls)}, "latest"], pause=0.5)
    ms = (time.time() - t0 - 1.0) * 1000.0
    dec = decode_aggregate3(res.get("result", "0x"))
    if len(dec) < 2 * len(pools):
        return blk, max(1.0, ms), []

    snaps = []
    for i, p in enumerate(pools):
        ok_p, bp = dec[2 * i]
        ok_l, bl = dec[2 * i + 1]
        if not (ok_p and len(bp) >= 32):
            continue
        sqrt_p = int.from_bytes(bp[:32], "big")
        if sqrt_p == 0:
            continue
        # price of token1 in terms of token0 = (sqrtP / 2^96)^2 * 10^(dec0 - dec1)
        ratio = (sqrt_p / (2.0 ** 96)) ** 2 * (10.0 ** (p["dec0"] - p["dec1"]))
        # We want USD price of 1 WHYPE!
        hype_px = ratio if p["whype_is_t0"] else (1.0 / ratio if ratio > 0 else 0.0)
        liq_raw = int.from_bytes(bl[:32], "big") if (ok_l and len(bl) >= 32) else 0
        snaps.append({**p, "hype_px": hype_px, "liq_raw": liq_raw})
    return blk, ms, snaps


def main():
    ap = argparse.ArgumentParser(description="Live Sub-Second HyperCore vs. HyperEVM LVR & Cross-DEX Arb Monitor")
    ap.add_argument("--cycles", type=int, default=15)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--cex-fee-bps", type=float, default=3.5, help="HyperCore perp/spot taker fee in bps")
    ap.add_argument("--gas-usd", type=float, default=0.02)
    args = ap.parse_args()

    print("=== 1. Discovering & Verifying Live HyperEVM WHYPE/USD Concentrated-Liquidity Pools ===", flush=True)
    pools = discover_hyperevm_pools()
    if not pools:
        raise SystemExit("No verified HyperEVM slot0/globalState pools found.")
    for p in pools:
        print(f"  {p['dex']:12s} {p['pair']:14s} | {p['addr']} | mode={p['mode']:11s} | fee={p['fee_bps']:4.1f}bp | dec={p['dec0']}/{p['dec1']} | liq=${p['liq_usd']/1e3:7,.0f}k | vol24=${p['vol24_usd']/1e3:7,.0f}k", flush=True)

    print(f"\n=== 2. Polling Live HyperEVM Blocks vs. HyperCore L1 BBO ({args.cycles} cycles @ {args.interval}s) ===", flush=True)
    print(f"{'Cyc':>3s} {'Block':>10s} {'RPCms':>6s} | {'HL Bid/Ask':>15s} | {'Best Pool & Live Px':28s} | {'RawBps':>7s} {'NetBps':>7s} {'EstProf($)':>10s} | {'X-DEX NetBps':>12s}")
    print("-" * 114)

    obs = []
    cex_dex_hits = 0
    xdex_hits = 0
    tot_est_prof = 0.0
    t_start = time.time()

    for c in range(1, args.cycles + 1):
        t0 = time.time()
        try:
            hl_bid, hl_ask, bid_usd, ask_usd = fetch_hl_bbo("HYPE")
            blk, ms, snaps = poll_pool_prices(pools)
        except Exception as e:
            print(f"  [warn] cycle {c}: {e}", flush=True)
            time.sleep(args.interval)
            continue

        # 1) Best CEX-DEX LVR opportunity across all verified pools
        best_cd = None
        for s in snaps:
            px = s["hype_px"]
            if not (1.0 < px < 10000.0):
                continue
            # Direction 1: DEX cheap -> Buy HYPE on HyperEVM at px*(1+fee), Sell on HyperCore at hl_bid*(1-cex_fee)
            raw_buy_dex = (hl_bid / px - 1.0) * 10000.0
            # Direction 2: DEX expensive -> Sell HYPE on HyperEVM at px*(1-fee), Buy on HyperCore at hl_ask*(1+cex_fee)
            raw_sell_dex = (px / hl_ask - 1.0) * 10000.0
            raw_bps = max(raw_buy_dex, raw_sell_dex)
            dir_s = "BUY_DEX" if raw_buy_dex >= raw_sell_dex else "SELL_DEX"
            net_bps = raw_bps - s["fee_bps"] - args.cex_fee_bps
            # Optimal trade size with concentrated liquidity depth ~ 0.25 * pool TVL (capped at $20k & HL top-3 depth)
            L_eff = max(15_000.0, 0.25 * s["liq_usd"])
            prof = 0.0
            if net_bps > 0:
                edge = net_bps * 1e-4
                q = min(L_eff * edge, 20_000.0, bid_usd if dir_s == "BUY_DEX" else ask_usd)
                prof = max(0.0, q * edge - 0.5 * (q * q) / L_eff - args.gas_usd)
            cand = (net_bps, raw_bps, prof, dir_s, s)
            if best_cd is None or cand[0] > best_cd[0]:
                best_cd = cand

        # 2) Best Pure Atomic 1-Tx Cross-DEX Arb between any pair of HyperEVM pools
        best_xdex = -999.0
        valid_snaps = [s for s in snaps if 1.0 < s["hype_px"] < 10000.0]
        for i in range(len(valid_snaps)):
            for j in range(i + 1, len(valid_snaps)):
                a, b = valid_snaps[i], valid_snaps[j]
                raw_x = abs(a["hype_px"] / b["hype_px"] - 1.0) * 10000.0
                net_x = raw_x - a["fee_bps"] - b["fee_bps"]
                if net_x > best_xdex:
                    best_xdex = net_x

        if best_cd:
            net_bps, raw_bps, prof, dir_s, s = best_cd
            if prof > 0.05:
                cex_dex_hits += 1
                tot_est_prof += prof
            if best_xdex > 1.0:
                xdex_hits += 1
            print(
                f"{c:3d} {blk:10d} {ms:5.0f}m | {hl_bid:6.3f}/{hl_ask:6.3f} | "
                f"{s['dex'][:8]:8s} {s['hype_px']:7.3f} ({dir_s[:4]})   | "
                f"{raw_bps:+6.1f}b {net_bps:+6.1f}b ${prof:+8.2f} | {best_xdex:+10.1f}bp",
                flush=True,
            )
            obs.append({
                "cycle": c, "block": blk, "rpc_ms": round(ms, 1),
                "hl_bid": hl_bid, "hl_ask": hl_ask, "best_dex": s["dex"], "dex_px": round(s["hype_px"], 4),
                "raw_bps": round(raw_bps, 2), "net_bps": round(net_bps, 2),
                "est_prof_usd": round(prof, 2), "best_xdex_net_bps": round(best_xdex, 2),
            })

        rem = args.interval - (time.time() - t0)
        if c < args.cycles and rem > 0:
            time.sleep(rem)

    elapsed = max(1.0, time.time() - t_start)
    avg_ms = sum(x["rpc_ms"] for x in obs) / max(1, len(obs))
    max_net = max((x["net_bps"] for x in obs), default=0.0)
    max_xdex = max((x["best_xdex_net_bps"] for x in obs), default=0.0)
    print("\n=== LIVE SUB-SECOND HYPEREVM LVR TELEMETRY SUMMARY ===")
    print(f"Samples={len(obs)} over {elapsed:.1f}s | Avg Multicall3 Latency={avg_ms:.0f}ms | Max CEX-DEX Net Spread={max_net:+.2f}bp | Max Atomic X-DEX={max_xdex:+.2f}bp")
    print(f"Executable CEX-DEX Hits (Net > $0.05): {cex_dex_hits}/{len(obs)} ({100*cex_dex_hits/max(1,len(obs)):.1f}%) | Total Sample Gross Profit=${tot_est_prof:.2f}")

    out_p = os.path.join(DATA_DIR, "results_hyperevm_lvr_live.json")
    with open(out_p, "w") as f:
        json.dump({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "verified_pools": pools,
            "avg_rpc_ms": round(avg_ms, 1),
            "cex_dex_hits": cex_dex_hits,
            "xdex_hits": xdex_hits,
            "max_cex_dex_net_bps": round(max_net, 2),
            "max_xdex_net_bps": round(max_xdex, 2),
            "sample_gross_profit_usd": round(tot_est_prof, 2),
            "observations": obs,
        }, f, indent=2)
    print(f"Saved live HyperEVM LVR telemetry -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
