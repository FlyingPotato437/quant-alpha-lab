#!/usr/bin/env python3
"""Math Upgrade #2: Multi-DEX Graph Bellman-Ford 3-Hop & 4-Hop Cyclic Atomic Arbitrage Scanner on HyperEVM.

Academic Foundation:
  - Angeris, Evans, Chitra (Stanford / Gauntlet), 'Optimal Routing for Constant Function Market Makers'
  - Negative-log exchange-rate graph: edge weight w(u -> v) = -ln(P_{u->v} * (1 - fee_{uv}))
    A cycle C with sum(w) < 0  <==>  product(P_i * (1 - fee_i)) > 1  ==>  ZERO-PRINCIPAL ATOMIC ARBITRAGE!

Why 3-Hop / 4-Hop Cyclic Arb Beats Simple 2-Hop Bots:
  - Simple bots only monitor direct 2-hop pairs (WHYPE/USDC Pool A vs. Pool B), keeping 2-hop spreads < 0bp.
  - Multi-DEX 3-hop & 4-hop cycles (e.g. USDC -> WHYPE -> wstHYPE -> USDt0 -> USDC or USDC -> UBTC -> WHYPE -> USDC)
    span ProjectX, Nest, KittenSwap, HyperSwap, and Ramses simultaneously — requiring $0 CEX hedge, $0 inventory,
    and reverting atomically if front-run!

Usage:
  python3 mev_searcher/cyclic_arb_bellman_ford.py --cycles 5 --interval 3.0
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
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

SEL_SLOT0 = "0x3850c7bd"
SEL_GLOBAL = "0xe76c01e4"
SEL_FEE = "0xddca3f43"
SEL_TOKEN0 = "0x0dfe1681"
SEL_TOKEN1 = "0xd21220a7"
SEL_DECIMALS = "0x313ce567"
SEL_SYMBOL = "0x95d89b41"


def decode_sym(b: bytes) -> str:
    if len(b) == 32:
        return b.rstrip(b"\x00").decode("utf-8", "replace")
    if len(b) >= 64:
        off = int.from_bytes(b[0:32], "big")
        if off + 32 <= len(b):
            sl = int.from_bytes(b[off:off + 32], "big")
            return b[off + 32:off + 32 + sl].decode("utf-8", "replace").strip("\x00")
    return "?"


def discover_multitoken_graph() -> Tuple[List[dict], Dict[str, dict]]:
    """Discover a dense multi-triangle HyperEVM DEX graph (WHYPE, USDC, USDT0, UBTC, UETH, kHYPE, wstHYPE)."""
    queries = [
        "WHYPE USDC", "WHYPE USDT0", "USDC USDT0",
        "UBTC USDC", "UBTC WHYPE", "UETH USDC", "UETH WHYPE",
        "kHYPE WHYPE", "wstHYPE WHYPE", "USDe USDT0",
    ]
    seen = {}
    for q in queries:
        try:
            req = urllib.request.Request(
                "https://api.dexscreener.com/latest/dex/search?q=" + q.replace(" ", "%20"),
                headers=HEADERS,
            )
            with urllib.request.urlopen(req, timeout=12) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            # Pick top 3 liquid pools per query so every triangle edge is represented!
            q_pools = [
                p for p in d.get("pairs", [])
                if p.get("chainId", "").lower() == "hyperevm"
                and float((p.get("liquidity") or {}).get("usd") or 0) >= 25_000
            ]
            q_pools.sort(key=lambda x: -float((x.get("liquidity") or {}).get("usd") or 0))
            for p in q_pools[:3]:
                liq = float((p.get("liquidity") or {}).get("usd") or 0)
                addr = p["pairAddress"].lower()
                if addr not in seen or liq > seen[addr]["liq_usd"]:
                    seen[addr] = {
                        "addr": addr, "dex": p.get("dexId", ""),
                        "liq_usd": liq, "vol24_usd": float((p.get("volume") or {}).get("h24") or 0),
                        "pair_label": f"{p.get('baseToken', {}).get('symbol', '?')}/{p.get('quoteToken', {}).get('symbol', '?')}",
                    }
        except Exception:
            continue

    cands = sorted(seen.values(), key=lambda x: -x["liq_usd"])[:20]
    if not cands:
        return [], {}

    # Batch verify token0, token1, fee, slot0, globalState via ONE Multicall3!
    calls = []
    for c in cands:
        for sel in (SEL_TOKEN0, SEL_TOKEN1, SEL_FEE, SEL_SLOT0, SEL_GLOBAL):
            calls.append((c["addr"], True, bytes.fromhex(sel[2:])))
    res = rpc_call(HYPEREVM_RPC, "eth_call", [{"to": MULTICALL3, "data": encode_aggregate3(calls)}, "latest"], pause=2.5)
    dec = decode_aggregate3(res.get("result", "0x"))
    if len(dec) < 5 * len(cands):
        raise RuntimeError(f"HyperEVM Multicall3 error: {res.get('error')}")

    pools = []
    tok_addrs = set()
    for i, c in enumerate(cands):
        ok0, b0 = dec[5 * i]
        ok1, b1 = dec[5 * i + 1]
        okf, bf = dec[5 * i + 2]
        oks, bs = dec[5 * i + 3]
        okg, bg = dec[5 * i + 4]
        if not (ok0 and ok1 and len(b0) >= 32 and len(b1) >= 32):
            continue
        t0 = "0x" + b0[-20:].hex().lower()
        t1 = "0x" + b1[-20:].hex().lower()
        mode = None
        if oks and len(bs) >= 32 and int.from_bytes(bs[:32], "big") > 0:
            mode = "slot0"
        elif okg and len(bg) >= 32 and int.from_bytes(bg[:32], "big") > 0:
            mode = "globalState"
        if not mode:
            continue
        fee_raw = int.from_bytes(bf[:32], "big") if (okf and len(bf) >= 32) else 500
        if mode == "globalState" and (not okf or fee_raw == 0) and len(bg) >= 96:
            fee_raw = int.from_bytes(bg[64:96], "big")
        fee_bps = (fee_raw / 100.0) if (0 < fee_raw <= 100000) else 5.0
        c.update({"t0": t0, "t1": t1, "mode": mode, "fee_bps": fee_bps})
        tok_addrs.add(t0)
        tok_addrs.add(t1)
        pools.append(c)

    # Batch token decimals & symbols in ONE Multicall3
    tlist = sorted(tok_addrs)
    tcalls = []
    for t in tlist:
        tcalls.append((t, True, bytes.fromhex(SEL_DECIMALS[2:])))
        tcalls.append((t, True, bytes.fromhex(SEL_SYMBOL[2:])))
    tres = rpc_call(HYPEREVM_RPC, "eth_call", [{"to": MULTICALL3, "data": encode_aggregate3(tcalls)}, "latest"], pause=2.5)
    tdec = decode_aggregate3(tres.get("result", "0x"))
    tokens = {}
    for i, t in enumerate(tlist):
        okd, bd = tdec[2 * i] if 2 * i < len(tdec) else (False, b"")
        oks, bs = tdec[2 * i + 1] if 2 * i + 1 < len(tdec) else (False, b"")
        tokens[t] = {
            "decimals": int.from_bytes(bd[:32], "big") if (okd and len(bd) >= 32) else 18,
            "symbol": decode_sym(bs) if oks else t[:8],
        }
    return pools, tokens


def build_edges_and_find_cycles(pools: List[dict], tokens: Dict[str, dict]) -> Tuple[int, float, List[dict]]:
    """Poll ALL pool prices in ONE Multicall3, build negative-log directed graph, and enumerate exact 2/3/4-hop cycles."""
    t0 = time.time()
    blk = int(rpc_call(HYPEREVM_RPC, "eth_blockNumber", [], pause=0.4).get("result", "0x0"), 16)
    calls = [(p["addr"], True, bytes.fromhex((SEL_SLOT0 if p["mode"] == "slot0" else SEL_GLOBAL)[2:])) for p in pools]
    res = rpc_call(HYPEREVM_RPC, "eth_call", [{"to": MULTICALL3, "data": encode_aggregate3(calls)}, "latest"], pause=0.4)
    ms = max(1.0, (time.time() - t0 - 0.8) * 1000.0)
    dec = decode_aggregate3(res.get("result", "0x"))
    if len(dec) < len(pools):
        return blk, ms, []

    # Adjacency list: adj[u] = list of (v, rate_net, pool_dict)
    adj: Dict[str, List[Tuple[str, float, dict]]] = {}
    for p, (ok, b) in zip(pools, dec):
        if not ok or len(b) < 32:
            continue
        sp = int.from_bytes(b[:32], "big")
        if sp == 0:
            continue
        d0, d1 = tokens[p["t0"]]["decimals"], tokens[p["t1"]]["decimals"]
        # price of 1 unit of t0 in units of t1
        p01 = ((sp / (2.0 ** 96)) ** 2) * (10.0 ** (d0 - d1))
        if p01 <= 0 or math.isnan(p01) or math.isinf(p01):
            continue
        f_mult = 1.0 - (p["fee_bps"] * 1e-4)
        adj.setdefault(p["t0"], []).append((p["t1"], p01 * f_mult, p))
        adj.setdefault(p["t1"], []).append((p["t0"], (1.0 / p01) * f_mult, p))

    # Exact DFS cycle search up to 4 hops (fast on ~10 tokens / ~20 pools -> explores 100% of 2/3/4-hop cycles!)
    cycles = []
    seen_sig = set()
    nodes = sorted(adj.keys())

    def dfs(start, cur, depth, prod, path_pools, path_nodes):
        if depth >= 1:
            for nxt, rate, p in adj.get(cur, []):
                if nxt == start and p["addr"] not in path_pools:
                    tot_r = prod * rate
                    # Canonical cycle signature so we don't report rotations/duplicates
                    sig = tuple(sorted(path_pools + [p["addr"]])) + (depth + 1,)
                    if sig not in seen_sig:
                        seen_sig.add(sig)
                        gain_bps = (tot_r - 1.0) * 10000.0
                        # Bottleneck pool liquidity governs Angeris optimal cyclic input size Q*
                        # Effective bottleneck L_eff = 1 / sum(1 / (0.25 * liq_i)) (harmonic sum of pool depths!)
                        all_p = [e[2] for e in path_nodes] + [p]
                        inv_L = sum(1.0 / max(15_000.0, 0.25 * x["liq_usd"]) for x in all_p)
                        L_cycle = 1.0 / inv_L if inv_L > 0 else 0.0
                        edge = max(0.0, tot_r - 1.0)
                        q_star = 0.5 * L_cycle * edge
                        est_prof = max(0.0, q_star * edge - (q_star * q_star) / max(1.0, L_cycle) - 0.04) if edge > 0 else 0.0
                        syms = [tokens[e[0]]["symbol"] for e in path_nodes] + [tokens[cur]["symbol"], tokens[start]["symbol"]]
                        dexes = [e[2]["dex"] for e in path_nodes] + [p["dex"]]
                        cycles.append({
                            "hops": depth + 1, "route": " -> ".join(syms), "dexes": " / ".join(dexes),
                            "net_gain_bps": round(gain_bps, 2),
                            "bottleneck_L_usd": round(L_cycle, 0),
                            "optimal_size_usd": round(q_star, 2),
                            "est_atomic_profit_usd": round(est_prof, 3),
                        })
        if depth >= 3:
            return
        for nxt, rate, p in adj.get(cur, []):
            if nxt != start and nxt not in [x[0] for x in path_nodes] and p["addr"] not in path_pools:
                dfs(start, nxt, depth + 1, prod * rate, path_pools + [p["addr"]], path_nodes + [(cur, nxt, p)])

    for u in nodes:
        dfs(u, u, 0, 1.0, [], [])

    cycles.sort(key=lambda x: -x["net_gain_bps"])
    return blk, ms, cycles


def main():
    ap = argparse.ArgumentParser(description="HyperEVM Bellman-Ford Multi-DEX 3-Hop/4-Hop Atomic Cyclic Arb Scanner")
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--interval", type=float, default=3.0)
    args = ap.parse_args()

    print("=== 1. Building Live Multi-Token HyperEVM DEX Exchange Graph ===", flush=True)
    pools, tokens = discover_multitoken_graph()
    print(f"Verified {len(pools)} live CL pools across {len(tokens)} tokens: {[t['symbol'] for t in tokens.values()]}", flush=True)
    for p in pools[:12]:
        s0, s1 = tokens[p["t0"]]["symbol"], tokens[p["t1"]]["symbol"]
        print(f"  {p['dex']:12s} {s0:8s}/{s1:8s} | mode={p['mode']:11s} | fee={p['fee_bps']:4.1f}bp | liq=${p['liq_usd']/1e3:7,.0f}k | {p['addr']}", flush=True)

    print(f"\n=== 2. Scanning ALL 2-Hop, 3-Hop & 4-Hop Negative-Log Cycles Live ({args.cycles} blocks) ===", flush=True)
    best_overall = []
    pos_blocks = 0
    for c in range(1, args.cycles + 1):
        blk, ms, cycs = build_edges_and_find_cycles(pools, tokens)
        pos = [x for x in cycs if x["net_gain_bps"] > 0.0]
        if pos:
            pos_blocks += 1
        top = cycs[0] if cycs else None
        if top:
            print(
                f"[Blk #{blk} | {ms:4.0f}ms | {len(cycs):3d} cycles | Pos={len(pos):2d}] "
                f"Best ({top['hops']}-hop): {top['route']} ({top['dexes']}) | Net={top['net_gain_bps']:+.2f}bp | Q*=${top['optimal_size_usd']:,.0f} | EstProf=${top['est_atomic_profit_usd']:+.3f}",
                flush=True,
            )
            best_overall = cycs[:10]
        if c < args.cycles:
            time.sleep(args.interval)

    print("\nTop 8 Multi-Hop Cycles Observed on Latest Block (Notice 3-Hop/4-Hop vs 2-Hop!):")
    for x in best_overall[:8]:
        print(f"  {x['hops']}-hop | {x['route']:42s} | {x['dexes']:34s} | Net={x['net_gain_bps']:+7.2f}bp | Q*=${x['optimal_size_usd']:7,.0f} | Prof=${x['est_atomic_profit_usd']:+6.3f}")

    out_p = os.path.join(DATA_DIR, "results_hyperevm_cyclic_arb.json")
    with open(out_p, "w") as f:
        json.dump({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "n_pools": len(pools), "n_tokens": len(tokens),
            "tokens": [t["symbol"] for t in tokens.values()],
            "positive_blocks": pos_blocks, "total_blocks": args.cycles,
            "top_cycles_latest": best_overall,
        }, f, indent=2)
    print(f"\nSaved live Bellman-Ford cyclic arb scan -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
