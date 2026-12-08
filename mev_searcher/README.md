# HyperEVM & Ink L2 MEV Searcher Suite

Live, zero-dependency on-chain MEV monitoring and atomic flash-loan liquidation infrastructure targeting two high-TVL newer EVM ecosystems:

1. **HyperLend on HyperEVM (`$224M` Lending TVL + `$1.76B` Hyperliquid L1 Lending Surface)**
   - Pool Proxy: `0x00A89d7a5A02160f20150EbEA7a2b5E4879A1A8b`
   - ProtocolDataProvider: `0x4f4d4cA1e0a8A21FE0B460613bEbe917f2eb4326`
   - Multicall3: `0xcA11bde05977b3631167028862bE2a173976CA11`
   - Verified on-chain liquidation bonuses: **`+8%` to `+20%`** (`UBTC +20%`, `wstHYPE +15%`, `UETH +15%`, `kHYPE +10%`, `USD₮0 +8%`)

2. **Tydro on Ink L2 (`$520M` Lending TVL — Kraken's L2 Aave V3 Deployment)**
   - Pool Proxy: `0x2816cf15F6d2A220E789aA011D5EE4eB6c47FEbA`
   - ProtocolDataProvider: `0x96086C25d13943C80Ff9a19791a40Df6aFC08328`
   - TydroOracle: `0x4758213271BFdC72224A7a8742dC865fC97756e1`
   - Multicall3: `0xcA11bde05977b3631167028862bE2a173976CA11`

3. **HyperCore L1 vs. HyperEVM Concentrated-Liquidity LVR (`WHYPE/USDC` — `$50M+/day` Volume)**
   - Direct `Multicall3` `slot0()` / `globalState()` + `liquidity()` polling against live Hyperliquid L1 `l2Book` BBO + atomic cross-DEX arb checks across ProjectX, Nest, and KittenSwap.

---

## Components

| File | Role |
|---|---|
| `liq_monitor.py` | Indexes live active borrowers from `Borrow` logs on HyperLend & Tydro, reads exact on-chain liquidation bonuses, and batch-checks all Health Factors in **one `Multicall3.aggregate3` call** (`~80–250ms`). |
| `genesis_indexer.py` | Persistent SQLite deep borrower indexer + live on-chain `TydroOracle` vs. CEX OEV lag predictor + **Angeris convex optimal partial-liquidation size $Q^*$** (prevents AMM slippage reverts on whales). |
| `hyperevm_lvr_monitor.py` | Polls exact on-chain `sqrtPriceX96` across HyperEVM WHYPE/USDC CL pools every block vs. live HyperCore `l2Book` bid/ask to measure real executable CEX-DEX LVR spreads. |
| `cyclic_arb_bellman_ford.py` | Builds a live multi-token HyperEVM DEX negative-log graph (`ProjectX`, `Nest`, `HyperSwap`, `KittenSwap`) and enumerates all 2/3/4-hop atomic arbitrage cycles with harmonic-depth optimal sizing. |
| `unified_3engine_mc.py` | 10,000-path Jump-Diffusion Monte Carlo proving how stacking Kalshi `series_lip` + multi-chain OEV flash liquidations + cyclic arb eliminates RPC-bleed downside while preserving 500%–1,000%+ tail upside. |
| `contracts/AaveV3FlashLiquidator.sol` | Atomic Solidity `0.8.24` flash-loan liquidator (`flashLoanSimple` → `liquidationCall` → V3 swap → profit guard). Works identically on **HyperLend** and **Tydro** with **`$0` principal at risk**. |

---

## Quickstart

```bash
# 1. Live Multi-Chain Health-Factor Liquidation Scan (HyperLend + Tydro)
python3 mev_searcher/liq_monitor.py
python3 mev_searcher/liq_monitor.py --watch --interval 4 --cycles 30

# 2. Live Sub-Second HyperCore vs. HyperEVM LVR & Cross-DEX Arb Monitor
python3 mev_searcher/hyperevm_lvr_monitor.py --cycles 20 --interval 2.0
```

## Deploying `AaveV3FlashLiquidator.sol` (Foundry)

```bash
# Install Foundry: curl -L https://foundry.paradigm.xyz | bash && foundryup

# Deploy on HyperEVM (HyperLend Pool)
forge create mev_searcher/contracts/AaveV3FlashLiquidator.sol:AaveV3FlashLiquidator \
  --rpc-url "$HYPEREVM_PRIVATE_RPC" \
  --private-key "$SEARCHER_PK" \
  --constructor-args 0x00A89d7a5A02160f20150EbEA7a2b5E4879A1A8b

# Deploy on Ink L2 (Tydro Pool)
forge create mev_searcher/contracts/AaveV3FlashLiquidator.sol:AaveV3FlashLiquidator \
  --rpc-url "$INK_PRIVATE_RPC" \
  --private-key "$SEARCHER_PK" \
  --constructor-args 0x2816cf15F6d2A220E789aA011D5EE4eB6c47FEbA
```

## Production Latency Checklist Before Going Live
- Replace free public RPCs (`rpc.hyperliquid.xyz/evm`, `rpc-qnd.inkonchain.com`) with dedicated private WebSocket / low-latency RPC nodes (`newHeads` subscription instead of HTTP polling).
- Maintain a persistent SQLite/Redis borrower table indexed from contract deployment block so 100% of open borrowers (not just the last 40h of `Borrow` logs) are tracked every block.
- Pre-simulate `executeFlashLiquidation` with `eth_call` on every `HF < 1.005` account and sign/broadcast raw EIP-1559 transactions with dynamic priority fees scaled to `min(50% * est_profit, max_gas_cap)`.
