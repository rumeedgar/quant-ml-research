import yfinance as yf
import numpy as np
import pandas as pd


# Ablation: where does the Sharpe 1.7 actually come from?
# Each variant adds one thing on top of the previous, so the marginal
# contribution of each layer is visible in isolation.


TICKERS = ["SPY", "QQQ", "MSFT", "NVDA", "TSLA", "GLD", "TLT", "BTC-USD"]

TARGET_VOL    = 0.10
VOL_LOOKBACK  = 60
MAX_LEVERAGE  = 3.0
COST_PER_TURN = 0.0008    # 8 bps per unit notional traded
FINANCING_ANN = 0.05      # 5% annual cost on leverage above 1.0


def get_data(tickers, start="2015-01-01"):
    data = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
    return data[tickers].dropna(how="any")


def vol_target_leverage(returns):
    realized_vol_ann = (returns.rolling(VOL_LOOKBACK).std() * np.sqrt(252)).shift(1)
    return (TARGET_VOL / (realized_vol_ann + 1e-9)).clip(upper=MAX_LEVERAGE).fillna(0)


def per_asset_vol_target(prices):
    """Two-layer: per-asset vol target × portfolio vol target."""
    daily_ret = prices.pct_change(fill_method=None)
    asset_lev = daily_ret.apply(vol_target_leverage)
    asset_pnl = asset_lev * daily_ret.fillna(0)
    n = prices.shape[1]
    basket_pnl = asset_pnl.mean(axis=1)
    asset_turnover = asset_lev.diff().abs().fillna(0).sum(axis=1) / n
    basket_pnl_net = basket_pnl - asset_turnover * COST_PER_TURN
    portfolio_lev = vol_target_leverage(basket_pnl_net)
    final_pnl = portfolio_lev * basket_pnl_net
    # leverage-change cost on the outer layer too
    final_pnl -= portfolio_lev.diff().abs().fillna(0) * COST_PER_TURN
    # financing on combined leverage > 1
    combined_lev = asset_lev.mean(axis=1) * portfolio_lev
    final_pnl -= (FINANCING_ANN / 252) * (combined_lev - 1).clip(lower=0)
    return final_pnl


def compute_variants(prices):
    daily_ret = prices.pct_change(fill_method=None)
    ew = daily_ret.mean(axis=1)

    # (1) Raw EW buy-and-hold, no vol target
    bh = ew.fillna(0)

    # (2) EW + portfolio vol target, no costs
    leverage = vol_target_leverage(ew)
    vt_gross = leverage * ew.fillna(0)

    # (3) + transaction cost on leverage changes
    leverage_change = leverage.diff().abs().fillna(0)
    vt_tc = vt_gross - leverage_change * COST_PER_TURN

    # (4) + financing cost on leverage > 1
    daily_financing = (FINANCING_ANN / 252) * (leverage - 1).clip(lower=0)
    vt_tc_fin = vt_tc - daily_financing

    # (5) The "two-layer" version (per-asset vol target + portfolio vol target),
    #     fully costed. Tests whether asset-level risk balancing adds anything
    #     on top of the simple basket-level vol target.
    two_layer = per_asset_vol_target(prices)

    return {
        "bh": bh,
        "vt_gross": vt_gross,
        "vt_tc": vt_tc,
        "vt_tc_fin": vt_tc_fin,
        "two_layer": two_layer,
        "leverage": leverage,
    }


def metrics(returns, name):
    r = returns.dropna()
    if r.empty:
        return None
    eq = (1 + r).cumprod()
    return {
        "variant":    name,
        "sharpe":     round((r.mean() / (r.std() + 1e-9)) * np.sqrt(252), 3),
        "ann_vol":    round(r.std() * np.sqrt(252), 3),
        "cum_return": round(eq.iloc[-1] - 1, 3),
        "max_dd":     round((eq / eq.cummax() - 1).min(), 3),
    }


if __name__ == "__main__":
    prices = get_data(TICKERS)
    v = compute_variants(prices)
    valid = v["vt_tc_fin"].dropna().index

    lev = v["leverage"].loc[valid]
    cap_binds = (lev >= MAX_LEVERAGE - 1e-6).mean()

    print(f"\nWhere does the Sharpe come from? — Ablation")
    print(f"Universe: {', '.join(TICKERS)}")
    print(f"Window:   {valid[0].date()} → {valid[-1].date()}  ({len(valid)} days)")
    print(f"Mean leverage: {lev.mean():.2f}    median: {lev.median():.2f}    max: {lev.max():.2f}")
    print(f"Leverage cap (3.0x) binds: {cap_binds:.1%} of days")
    print(f"Days with leverage > 1: {(lev > 1).mean():.1%}")
    print()

    rows = [
        metrics(v["bh"].loc[valid],         "(1) EW B&H, no vol target"),
        metrics(v["vt_gross"].loc[valid],   "(2) EW + vol target (gross)"),
        metrics(v["vt_tc"].loc[valid],      "(3) EW + vol target + TC"),
        metrics(v["vt_tc_fin"].loc[valid],  "(4) EW + vol target + TC + financing"),
        metrics(v["two_layer"].loc[valid],  "(5) Per-asset vol + portfolio vol + TC + financing"),
    ]
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nNotes:")
    print("- Variants (2)-(5) all target 10% annualized vol")
    print("- Full ML system (XGB vol forecasting + min-var/ERC correlation portfolio)")
    print("  was shown in prior research to tie or underperform (3) — see project notes")
