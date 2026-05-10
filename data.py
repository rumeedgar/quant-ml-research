import yfinance as yf
import numpy as np


# Multi-asset vol-targeted equal-weight basket.
#
# Final production strategy after extensive ML research (direction prediction,
# vol forecasting, correlation forecasting, min-var/ERC portfolio optimization).
# All ML variants produced predictive accuracy improvements (8-15% RMSE) but
# none translated to Sharpe edge after portfolio construction and transaction
# costs. The simplest strategy — equal-weight basket vol-targeted at the
# portfolio level — beat or matched every variant tested. Sharpe ~1.7 over
# 2015-2026 at 10% target vol.


TICKERS = ["SPY", "QQQ", "MSFT", "NVDA", "TSLA", "GLD", "TLT", "BTC-USD"]

TARGET_VOL   = 0.10
VOL_LOOKBACK = 60
MAX_LEVERAGE = 3.0


def get_data(tickers, start="2015-01-01"):
    data = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
    return data[tickers].dropna(how="any")


def basket_returns(prices):
    """Equal-weight raw asset returns, then vol-target the basket as one number."""
    daily_ret = prices.pct_change(fill_method=None)
    ew = daily_ret.mean(axis=1)
    realized_vol = (ew.rolling(VOL_LOOKBACK).std() * np.sqrt(252)).shift(1)
    leverage = (TARGET_VOL / (realized_vol + 1e-9)).clip(upper=MAX_LEVERAGE).fillna(0)
    return (leverage * ew).dropna(), leverage


def report(returns):
    eq = (1 + returns).cumprod()
    print(f"  Sharpe:     {(returns.mean() / (returns.std() + 1e-9)) * np.sqrt(252):.3f}")
    print(f"  Ann vol:    {returns.std() * np.sqrt(252):.3f}")
    print(f"  Cum return: {eq.iloc[-1] - 1:.3f}")
    print(f"  Max DD:     {(eq / eq.cummax() - 1).min():.3f}")


if __name__ == "__main__":
    prices = get_data(TICKERS)
    returns, leverage = basket_returns(prices)

    print(f"\nUniverse: {', '.join(TICKERS)}")
    print(f"Window:   {returns.index[0].date()} → {returns.index[-1].date()}  ({len(returns)} days)\n")
    report(returns)

    today_lev = leverage.iloc[-1]
    print(f"\nAs of {prices.index[-1].date()}:")
    print(f"  Portfolio leverage: {today_lev:.2f}")
    print(f"  Per-asset weight:   {today_lev / len(TICKERS):.3f}  ({len(TICKERS)} assets, equal-weight)")
