"""Shared exact exchange fee models, execution helpers, and OOS bootstrap statistics."""
import math
import numpy as np


def kalshi_taker_fee_per_contract(price: float, batch_contracts: int = 100, mult: float = 1.0) -> float:
    """Exact Kalshi taker fee per contract for an order of `batch_contracts` at `price` in (0, 1)."""
    p = min(max(float(price), 0.0), 1.0)
    total_fee = math.ceil(mult * 0.07 * batch_contracts * p * (1.0 - p) * 100.0) / 100.0
    return total_fee / batch_contracts


def kalshi_maker_fee_per_contract(price: float, batch_contracts: int = 100, half_fee_series: bool = False) -> float:
    """Kalshi maker fee: $0 on standard series; 0.035*C*p*(1-p) rounded up on select high-vol series."""
    if not half_fee_series:
        return 0.0
    p = min(max(float(price), 0.0), 1.0)
    total_fee = math.ceil(0.035 * batch_contracts * p * (1.0 - p) * 100.0) / 100.0
    return total_fee / batch_contracts


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def evaluate_trades(trades: list, name: str, annual_days: float = 365.0) -> dict:
    """Evaluate a list of trade dicts: each has {'day': 'YYYY-MM-DD', 'cost': float, 'pnl': float}."""
    if not trades:
        return {"name": name, "n": 0, "total_pnl": 0.0, "roi_pct": 0.0, "sharpe": 0.0, "p_val": 1.0}

    pnls = np.array([t["pnl"] for t in trades], dtype=float)
    costs = np.array([t["cost"] for t in trades], dtype=float)
    n = len(pnls)
    total_pnl = float(pnls.sum())
    total_cost = float(costs.sum())
    roi_pct = 100.0 * total_pnl / total_cost if total_cost > 0 else 0.0
    win_rate = 100.0 * float((pnls > 0).mean())
    gross_win = float(pnls[pnls > 0].sum())
    gross_loss = float(-pnls[pnls < 0].sum())
    pf = gross_win / gross_loss if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

    # Aggregate strictly by calendar day for realistic Sharpe & drawdown
    by_day = {}
    for t in trades:
        by_day[t["day"]] = by_day.get(t["day"], 0.0) + t["pnl"]
    days = sorted(by_day.keys())
    daily_pnls = np.array([by_day[d] for d in days], dtype=float)
    cum = np.cumsum(daily_pnls)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    max_dd = float(np.max(peak - cum)) if len(cum) else 0.0

    if len(daily_pnls) >= 5 and daily_pnls.std(ddof=1) > 0:
        daily_sharpe = float(daily_pnls.mean() / daily_pnls.std(ddof=1)) * math.sqrt(annual_days)
    else:
        daily_sharpe = 0.0

    # Bootstrap 95% CI on mean trade PnL & analytical t-stat (clustered by day to avoid intra-day correlation!)
    rng = np.random.default_rng(42)
    if len(daily_pnls) >= 4:
        boot_idx = rng.integers(0, len(daily_pnls), size=(4000, len(daily_pnls)))
        boot_means = daily_pnls[boot_idx].mean(axis=1)
        ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
        t_stat = float(daily_pnls.mean() / (daily_pnls.std(ddof=1) / math.sqrt(len(daily_pnls)))) if daily_pnls.std(ddof=1) > 0 else 0.0
        # Two-sided normal approx p-val (conservative check)
        p_val = float(2.0 * (1.0 - norm_cdf(abs(t_stat))))
    else:
        ci_lo, ci_hi, t_stat, p_val = 0.0, 0.0, 0.0, 1.0

    return {
        "name": name,
        "n_trades": n,
        "n_days": len(daily_pnls),
        "win_rate_pct": round(win_rate, 2),
        "total_pnl": round(total_pnl, 2),
        "total_cost": round(total_cost, 2),
        "roi_pct": round(roi_pct, 2),
        "mean_pnl_per_trade": round(float(pnls.mean()), 4),
        "profit_factor": round(pf, 2),
        "max_dd": round(max_dd, 2),
        "daily_sharpe_ann": round(daily_sharpe, 2),
        "daily_t_stat": round(t_stat, 2),
        "daily_p_val": round(p_val, 5),
        "daily_pnl_ci95": [round(ci_lo, 2), round(ci_hi, 2)],
    }


def print_table(results: list, title: str):
    print(f"\n{'=' * 118}\n{title}\n{'=' * 118}")
    hdr = f"{'Strategy':44s} {'N':>5s} {'Days':>4s} {'Win%':>6s} {'PnL($)':>9s} {'ROI%':>7s} {'PF':>5s} {'MaxDD':>8s} {'Sharpe':>7s} {'t-stat':>6s} {'p-val':>7s}"
    print(hdr)
    print("-" * 118)
    for r in results:
        if r.get("n_trades", 0) == 0:
            print(f"{r['name'][:44]:44s}     0   --     --        --      --    --       --      --     --      --")
            continue
        print(
            f"{r['name'][:44]:44s} {r['n_trades']:5d} {r['n_days']:4d} {r['win_rate_pct']:6.1f} "
            f"{r['total_pnl']:9.2f} {r['roi_pct']:7.2f} {r['profit_factor']:5.2f} {r['max_dd']:8.2f} "
            f"{r['daily_sharpe_ann']:7.2f} {r['daily_t_stat']:6.2f} {r['daily_p_val']:7.4f}"
        )
