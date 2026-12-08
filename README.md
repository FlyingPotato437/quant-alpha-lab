# Quant Alpha Lab

Empirical, zero-lookahead quantitative strategy research across **prediction markets** (Kalshi & Polymarket), **crypto perpetuals** (Hyperliquid, OKX, Deribit DVOL), and **7.9 years of multi-asset equities/crypto/volatility** (2019–2026).

Every strategy is backtested on **100% live public API historical data** with exact exchange fee formulas, FIFO queue-cleared fill physics, realistic slippage/borrowing costs, and strict chronological **60% Train → 40% Out-of-Sample (OOS)** splits. Both surviving edges and empirically debunked strategies are reported verbatim.

---

## Executive Summary

Across **80+ strategy variants** spanning 6 orthogonal families:
- **3 genuine edges survived strict OOS, fee stress tests, and multi-regime validation:**
  1. **Delta-Neutral Crypto Perpetual Funding Carry** (Long Spot + Short Perp, 72h trailing persistence filter, Top-4/5 funding-weighted): **+25.9% to +32.8% annualized OOS** (`Sharpe 9.6–10.8`, `MaxDD 0.20%–0.21%`, `p < 0.0005`) on 32 high-volume perps, **+11.3% to +14.5% OOS** (`Sharpe 10.7`, `p < 1e-5`) over 200 days of blue-chips, and **+18.0%–24.3% OOS** even under **12 bps brutal taker fees**.
  2. **Cross-Exchange Perp-vs.-Perp Funding Arb (Hyperliquid vs. OKX)**: Bear-market-proof complement using a **72h trailing spread + 72h minimum hold + Maker execution (2 bps)** — **+4.2% annualized OOS** (`Sharpe 12.34`, `MaxDD 0.04%`, `p = 0.00006`). Taker fees (12 bps) kill the edge (`-0.9%`).
  3. **7.9-Year Multi-Asset Walk-Forward (`2019–2026`)**: **Vol-Targeted BTC Trend** (`+50.9%` Train / `+26.1%` OOS, `Sharpe 1.09`) and a **4-Sleeve Quant Composite** (Macro Trend + BTC Trend + QQQ Overnight Drift + Top-4 Vol-Adj Leaders: `+18.0%` Train / `+11.5%` OOS, `Sharpe 1.10`, `MaxDD 9.8%` — half SPY's `19.0%` drawdown).
- **Most hyped retail prediction-market & stat-arb bots failed OOS once hidden look-ahead bias, queue priority, and adverse fill selection were modeled:** Kalshi `KXBTC15M` 15-minute bots, Kalshi raw/anchored NWS weather bots, Kalshi weather longshot maker fading, Polymarket late-stage bonding & live NegRisk arbs, crypto PCA stat-arb, VIX contango carry (`SVXY`), and 24h cross-sectional crypto reversal.

---

## Master OOS Leaderboard

| Strategy Family & Variant | Dataset & OOS Window | Train Ann / Sh | **Strict OOS Ann (or ROI)** | **OOS MaxDD** | **OOS Sharpe** | **t-stat / p-val** | Status |
|---|---|---:|---:|---:|---:|---:|---|
| **HL Spot-Perp Carry 2.0x High-Carry Top-4 (6bp)** (`C6`) | 32 High-Vol Perps (48d OOS) | +67.5% / 19.76 | **+32.8% ann** | **0.21%** | **9.58** | 3.51 / `0.00045` | **SURVIVED** |
| **HL Spot-Perp Carry 1.5x Weighted Top-5 (6bp)** (`C4`) | 32 High-Vol Perps (48d OOS) | +46.7% / 18.91 | **+25.9% ann** | **0.20%** | **10.81** | 3.96 / `0.00008` | **SURVIVED** |
| **HL Spot-Perp Carry 2.0x Taker Stress (12bp)** (`C7`) | 32 High-Vol Perps (48d OOS) | +52.1% / 16.04 | **+24.3% ann** | **0.30%** | **7.19** | 2.64 / `0.00840` | **SURVIVED** |
| **HL Spot-Perp Carry 1.5x (200d Blue-Chips, 6bp)** (`C4`) | 25 Blue-Chips (80d OOS) | +12.2% / 11.83 | **+11.3% ann** | **0.08%** | **10.72** | 5.05 / `<0.00001` | **SURVIVED** |
| **HL Isolated Spot+3xPerp + 4.2% T-Bill (0.75x)** (`C2`) | 32 High-Vol Perps (48d OOS) | +20.4% / 19.38 | **+12.2% ann** | **0.08%** | **11.33** | 4.15 / `0.00003` | **SURVIVED** |
| **HL vs. OKX Perp Arb 72h Hold (2x, Maker 2bp)** (`XEX-M1`) | 25 Perps 96d Overlap (38d OOS) | +7.2% / 10.24 | **+4.2% ann** | **0.04%** | **12.34** | 4.03 / `0.00006` | **SURVIVED (Maker)** |
| **BTC Vol-Targeted Trend (50d SMA + 21d Mom)** (`Q5`) | 7.9yr Daily (2024–2026 OOS) | +50.9% / 1.55 | **+26.1% ann** | 19.06% | **1.09** | 1.86 / `0.063` | **SURVIVED** |
| **4-Sleeve Macro/BTC/Overnight/Leaders Composite** (`M5`) | 7.9yr Daily (2024–2026 OOS) | +18.0% / 1.63 | **+11.5% ann** | **9.84%** | **1.10** | 1.88 / `0.060` | **SURVIVED** |
| **QQQ Overnight Drift (SPY > 200d + SHY)** (`Q1`) | 7.9yr Daily (2024–2026 OOS) | +4.5% / 0.52 | **+13.4% ann** | **10.38%** | **1.14** | 1.95 / `0.052` | **SURVIVED** |
| *Benchmark: SPY Buy & Hold* | 7.9yr Daily (2024–2026 OOS) | +11.8% / 0.61 | +15.7% ann | 19.00% | 0.99 | 1.69 / `0.091` | Benchmark |
| Kalshi `KXBTC15M` Leading Maker Queue-Cleared (1,000 win) | 1,000 Settled Windows (`$0` fee) | -1.2¢ to -5.4¢ | **-3.27¢ to +0.70¢** | — | — | `p = 0.36–0.83` | **FAILED (Adv. sel.)** |
| Kalshi `KXBTC15M` Dip-Catching Maker (`Bid -5¢/-10¢`) | 1,000 Settled Windows | -4.4¢ to -9.2¢ | **-1.7¢ to -5.5¢** | — | — | Negative both | **FAILED (Toxic flow)** |
| Kalshi `KXBTC15M` Paired YES+NO (`<=96¢`) | 178 OOS 15m Markets | — | **-39.0% ROI** | — | — | — | **FAILED (Unhedged leg)** |
| Kalshi 7-City Weather Raw NWS `NBS`/`GFS` MOS | 2,898 Contracts (1,176 OOS) | — | **-5% to -29% ROI** | — | < 0 | — | **FAILED (Kalshi sharper)** |
| Kalshi Weather Market-Anchored 12Z–06Z Rev (`WA1`) | 50 OOS Weather Trades | — | **-30.6% ROI** | — | -8.49 | -1.83 / `0.067` | **FAILED (Priced in)** |
| Kalshi Weather Maker Longshot Fade `[1–10¢]` (69d Audit) | 445 Verified Fills (69d) | -0.83% / -1.72 | +0.04% ROI (69d) | $422 | 0.08 | 0.04 / `0.972` | **FAILED (Adv. sel.)** |
| Polymarket Late-Stage Bonding (`T-12h`, Zero-UMA-Leak) | 249 Resolved Mkts (`>=$100k`) | — | **-9.53% ROI** | 90.5% | — | — | **FAILED (Tail upset)** |
| HL `Carry24 + Rev24` (200d Extension) | 25 Perps 200d (80d OOS) | **-24.8% / -1.71** | +64.5% ann | 5.07% | 2.33 | 1.10 / `0.273` | **FAILED (Regime flip)** |
| HL Avellaneda-Lee PCA Stat-Arb (`HL3a`) | 25 Perps 200d (80d OOS) | -31.6% / -2.51 | **-4.0% ann** | 7.94% | -0.19 | -0.09 / `0.928` | **FAILED** |
| HL Neg-Funding Squeeze Breakout (`HL6`) | 25 Perps 200d (80d OOS) | +30.6% / 1.21 | **-73.1% ann** | 28.95% | -4.96 | -2.34 / `0.019` | **FAILED (Overfit)** |
| VIX Contango Carry (`SVXY`) | 7.9yr Daily (2024–2026 OOS) | Positive | **-20.1% to -41.4%** | — | < 0 | — | **FAILED (Vol shocks)** |

---

## Visual Research Highlights

### 1. Delta-Neutral Funding Carry & Cross-Exchange Fee Frontier
![Delta-Neutral Funding Carry OOS & HL-vs-OKX Fee Stress](charts/01_funding_carry_oos.png)
- **Liquidation Spike Audit (`bt_13_iteration3_deep_alpha.py`):** While holding active short perp legs, the worst single-coin jump was **+12.2% in 1 hour** and **+33.0% in 24 hours** — demonstrating why isolated 3x perp margin risks sudden liquidation without auto-rebalancing, whereas Unified Portfolio Margin (`1.5x–2.0x`) absorbs `+33%` moves cleanly.
- **Monthly OOS Consistency (`C4`, Top-35 Perps):** Every OOS month positive (`2026-10: +0.73%`, `2026-11: +2.11%`, `2026-12: +0.28%`).

### 2. Kalshi `KXBTC15M` Microstructure Audit (1,000 Windows + 30,000 Tape Trades)
![Kalshi KXBTC15M Microstructure & Risk-of-Ruin Audit](charts/02_kxbtc15m_microstructure_audit.png)
- **Live Orderbook Microstructure:** Median volume across 1,000 settled windows is **5.04M contracts/window** with a **1.00¢ spread** (`0.50¢` half-spread) and **3,000–9,200 institutional contracts** at every 1¢ tick, against a **9.58¢/minute average mid-price jump** (p90 `20.0¢`) — a **19:1 volatility-to-half-spread ratio**.
- **Adverse Selection & Real Tape:** Moving from naive 100%-fill assumptions to FIFO queue-cleared trade-through fills (`low <= bid - 1¢`) subtracts **`-1.1¢` to `-2.4¢/contract`**. Across **30,000 real final-2-minute trades (`25.98M` contracts)**, aggregate realized Maker EV was only **`+0.126¢/contract`**.
- **Variance & Half-Kelly:** Trading 2,000 contracts × 96 windows/day at 75¢ carries a **`$8,369/day` PnL standard deviation** — giving a **35.0% 90-day ruin probability on `$20k`** even under a hypothetical `+1.00¢` edge.

### 3. 7.9-Year Multi-Asset Walk-Forward (`2019–2026`)
![7.9-Year Multi-Asset Walk-Forward Equity Curve & Annual Returns](charts/03_multiaset_7yr_walkforward.png)
- **Strict 5-Year Train (`2019–2023`) → 3-Year OOS (`2024–2026`)** with transaction costs (`10bp` crypto / `5bp` equities), realistic `5.5%` leverage borrow cost, and `SHY` cash yield when flat.

### 4. Institutional 3-Engine Architecture: KKT Water-Filling + Cartea-Jaimungal Toxicity Filter + 4-Chain OEV MEV
![Citadel / Jane Street 3-Engine Architecture — Audited OOS Lift & 24-Month Compounding](charts/04_citadel_200k_architecture.png)
- **Boyd & Vandenberghe (§5.5) Single-Sided KKT Water-Filling + Cartea-Jaimungal $\lambda$-Toxicity Filter + Feil & Nendel (arXiv Jul 2026) Logit-Space HJB (`bt_16b_kkt_cj_audited.py`):** Exploits Kalshi's official LIP rule that you do not personally need to quote both sides when the book already holds `>= target_size` on the expensive leg, and drops high-velocity news markets (`vol_24h > 1,500–2,000`, which caused `64%` of adverse selection). Under unified global OOS clock + closing-spread liquidation haircuts on `$20k`, verified strict OOS jumped from `+$14.6k/yr` (naive two-sided `$10k`, 2× bots) to **`+$52.7k/yr` (+267.9% APY, NO-SNOW 2× bots)** and **`+$78.3k/yr` (+391.5% APY, ALL 2× bots)** — surviving even **2× bots + 50% Kalshi reward cut (+101.7% Net APY)** and **4× Crowded Stress (+76.3%–149.1% Net APY)**.
- **Honest Negative — Cross-Strike Monotonicity & Cross-Venue Bregman Arb (`bt_17_cross_venue_bregman_arb.py`):** Checked **4,406 ordered strike pairs** across **59 live Kalshi multi-strike events** → **0 gross violations** (static cross-strike arb is dead).
- **20,000-Path 24-Month Multi-Engine Stress Sim (`bt_18_citadel_200k_master_sim.py`):** Combines Engine 1 (KKT Single-Sided LIP, capped at `$60k` with conservative diminishing returns), Engine 2 (Zero-Principal 4-Chain Predictive OEV + Angeris $Q^*$ Flash Liquidations), and Engine 3 (Overflow `>$60k` into Delta-Neutral Funding Carry + BTC Trend):
  - **`$20k` Start (Base Realistic, 2× NO-SNOW + 25% OEV):** Year 1 Median `+$131.5k` (P10 `+$97.7k`, P90 `+$199.5k`), Year 2 Median **`+$175.4k`** (`29.5%` >= `$200k/yr`; `89.2%` in active vol years).
  - **`$50k` Start (Base Realistic):** Year 1 Median `+$147.3k` (`98.6%` >= `$100k`), Year 2 Median **`+$187.0k`** (`38.1%` >= `$200k/yr`; `59.7%` Year 1 / `93.0%` Year 2 in active vol years).
  - **Standalone Floor (`$50k`, Kalshi LIP-Only, `$0` MEV):** Year 1 Median `+$107.2k`, Year 2 Median `+$132.9k` (`0.0%` loss rate).
  - **Platform-Kill Tail Stress (Kalshi kills LIP Month 6):** Year 1 Median `+$74.3k` (`$20k` start) / `+$91.1k` (`$50k` start), Year 2 Median `+$54.3k–$65.8k`.

---

## Five Subtle Backtest & Microstructure Traps Caught

1. **Open-Meteo Same-Day Forecast Stitching (Look-Ahead Trap):** `historical-forecast-api` blends same-day 12Z/18Z initializations into `daily.temperature_2m_max`, creating a fake **+60.6% ROI / Sharpe 9.70** weather illusion. Switching to strictly timestamp-verified IEM NWS `NBS`/`GFS` MOS runs (`bt_06_weather_zero_lookahead.py`) showed Kalshi's own OOS Brier (`0.083`) beats raw MOS (`0.118`).
2. **Hyperliquid 1-Minute Candle Timestamp Alignment (60s Look-Ahead Trap):** Bar timestamp `t` is candle *open* time (close is `t+60s`), leaking 60 seconds of future BTC price into Kalshi `end_period_ts`. Indexing strictly on `close_ts = t + 60` (`bt_02b_btc15m_strict.py`) exposed that Kalshi `KXBTC15M` (`Brier 0.1466`) beats causal 1m `N(d2)` (`0.1490`).
3. **Kalshi `0.00`/`1.00` Settlement Candlestick Fill Illusion:** Checking resting limit fills against `yes_bid.low` / `yes_ask.high` triggers false 100% fills on empty/settlement ticks (making `Bid - 10¢` look like `+10.58¢/ct`). Restricting fills to actual `volume > 0` trade prints before `close_ts` (`bt_14_kxbtc15m_leading_maker_audit.py`) flipped it to `-5.20¢/ct`.
4. **Adverse Fill Selection on Passive Weather Longshot Fading:** Across 69 days (445 verified Maker fills vs. 726 Taker trades in `bt_12_weather_anchored.py`), Taker (`+0.24%` ROI) actually beat passive Maker (`+0.04%`, `p = 0.97`, Bootstrap 95% CI `[-$904, +$848]`) because resting NO bids preferentially fill when forecasts shift toward the tail bracket.
5. **Polymarket `negRiskAugmented` + Duration Illusion:** Live scanning 34 active multi-outcome NegRisk events (`bt_10_polymarket_and_kalshi_calibration.py`) flagged `Democratic Presidential Nominee 2028` at `SumAsk = 0.928` (`+7.2¢`) — which is not risk-free arb, but unlisted-candidate wipeout risk plus 1.6-year capital lockup (`~4.8%` APY ≈ T-bills). Near-dated complete events traded within `0.1¢–0.5¢` of `$1.00`.

---

## Repository Structure

```text
quant-alpha-lab/
├── bt_common.py                              # Exact Kalshi quadratic fee engine & daily Sharpe/MaxDD/t-stat
├── fetch_external_data.py                    # Public API fetcher (IEM NWS CLI/ASOS, Open-Meteo, Hyperliquid, Deribit)
├── fetch_kalshi_data.py                      # Rate-limited Kalshi weather, KXBTC15M/KXETH15M, and KXBTCD fetcher
├── bt_06_weather_zero_lookahead.py           # Zero-lookahead timestamped NWS NBS/GFS MOS weather backtest (2,898 mkts)
├── bt_12_weather_anchored.py                 # Market-anchored revision + 69-day Kalshi FLB bootstrap & adverse-selection audit
├── bt_02b_btc15m_strict.py                   # Causal 15-min KXBTC15M/KXETH15M + KXBTCD options-implied & paired arb audit
├── bt_14_kxbtc15m_leading_maker_audit.py     # 1,000-window KXBTC15M fill-physics audit + 30,000-trade tape + Kelly/ruin
├── bt_10_polymarket_and_kalshi_calibration.py# Zero-UMA-lookahead Polymarket CLOB calibration + live NegRisk scanner
├── bt_09_cross_exchange_funding_arb.py       # 200d Hyperliquid stat-arb (PCA, Carry+Rev, Squeeze) & HL-vs-OKX funding arb
├── bt_11_equities_high_sharpe_iter2.py       # 7.9-year US equities, overnight drift, and BTC vol-targeted trend
├── bt_13_iteration3_deep_alpha.py            # Master stress test: PM carry + liquidation audit, 96d HL/OKX, 7.9yr walk-forward
├── scan_kalshi_lip_and_rules.py              # Live Kalshi `series_lip` reward-pool APY scanner ($426k/wk across 2,000 mkts)
├── kalshi_lip_quoter.py                      # Production KKT single-sided Kalshi LIP quoter (Boyd KKT, CJ filter, Feil-Nendel logit HJB, RSA-PSS)
├── bt_15_kalshi_lip_backtest.py              # Baseline 7-day real hourly candlestick replay of two-sided Kalshi LIP rewards
├── bt_16_kkt_waterfilling_lip.py             # Live 58-market KKT single-sided water-filling & Feil-Nendel logit-space HJB experiment
├── bt_16b_kkt_cj_audited.py                  # Audit-hardened unified-clock strict OOS KKT + Cartea-Jaimungal lambda-filter backtest
├── bt_17_cross_venue_bregman_arb.py          # Honest negative audit: 4,406 Kalshi strike-monotonicity pairs + Polymarket cross-venue scan
├── bt_18_citadel_200k_master_sim.py          # 20,000-path 24-month 3-engine compounding & stress simulator (+ chart generator)
├── scan_evm_mev_lvr.py                       # Live EVM MEV scanner (1m CEX-DEX LVR + direct eth_getLogs liquidations + DeFiLlama TVL)
├── mev_searcher/                             # Option 2 MEV Suite: HyperEVM (HyperLend) + Ink L2 (Tydro) Flash-Loan, OEV & Cyclic Arb Engine
│   ├── liq_monitor.py                        # Multi-chain borrower indexer + single-call Multicall3 Health-Factor monitor
│   ├── genesis_indexer.py                    # SQLite-backed full Aave V3 borrower indexer + Angeris convex partial liquidation Q*
│   ├── hyperevm_lvr_monitor.py               # Sub-second HyperCore l2Book vs. HyperEVM slot0()/globalState() LVR monitor
│   ├── cyclic_arb_bellman_ford.py            # Live 17-pool HyperEVM negative-log Bellman-Ford cyclic arb searcher
│   ├── unified_3engine_mc.py                 # 10,000-path baseline 3-engine Monte Carlo
│   └── contracts/AaveV3FlashLiquidator.sol   # Atomic zero-principal Aave V3 flash-loan liquidator (HyperLend & Tydro)
├── generate_charts.py                        # Reproduces charts 01-03 in charts/
├── charts/                                   # Publication-grade PNG figures embedded above
└── data/results_*.json                       # Compact verified JSON outputs from every experiment
```

## Live Kalshi `series_lip` Liquidity-Reward Engine (Small-Capital Asymmetric Track)

Live audit of `/incentive_programs?status=active` (`scan_kalshi_lip_and_rules.py`) identified **2,000+ active rewarded markets across 212 series totaling `$426,052/week` (`$22.15M/yr`)** in open retail liquidity rewards (`$100/day` daily-rolling pools, `$250–$500/wk` weekly pools, and promo pools up to `$1,000/day` with `target_size = 1,000` contracts and `discount_factor = 0.50`). Unlike `KXBTC15M` (0 retail LIP pools, 1¢ spread, 9.6¢/min mid jumps), thin niche markets regularly trade with `$600–$3,000` near-BBO depth and `<500` 24h volume.

```bash
# 1. Scan live Kalshi series_lip pools and rank exact marginal APY% vs. competing orderbook depth
python3 scan_kalshi_lip_and_rules.py

# 2. Run audit-hardened KKT + Cartea-Jaimungal strict OOS backtest & 20,000-path 3-engine simulation
python3 bt_16b_kkt_cj_audited.py
python3 bt_18_citadel_200k_master_sim.py

# 3. Run live real-time KKT single-sided paper-trading quoter against live Kalshi orderbooks (no API key required)
python3 kalshi_lip_quoter.py --mode paper --strategy kkt --capital 20000 --max-markets 15 --max-vol-24h 1500 --cycles 5
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Fetch fresh historical datasets from live public APIs (no API keys required)
python3 fetch_external_data.py
python3 fetch_kalshi_data.py

# 2. Run flagship stress tests and microstructure audits
python3 bt_13_iteration3_deep_alpha.py
python3 bt_14_kxbtc15m_leading_maker_audit.py
python3 bt_06_weather_zero_lookahead.py
python3 bt_12_weather_anchored.py
python3 bt_10_polymarket_and_kalshi_calibration.py

# 3. Regenerate charts
python3 generate_charts.py
```

---

*Disclaimer: Quantitative research and empirical backtesting for educational and research purposes only—not financial advice. Check venue regulatory eligibility and personal trading compliance before deploying live capital.*
