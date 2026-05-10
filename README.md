# quant-ml-research

multi-asset quant ml research with walk-forward validation. **a 40-line vol-targeted equal-weight basket (sharpe 1.7 over 2015–2026) beat every ml variant tested across direction, vol, and correlation forecasting** — better predictions, no sharpe edge.

## tl;dr — where the sharpe comes from

output of [`ablation.py`](ablation.py):

```
Window: 2015-01-02 → 2026-05-08  (2854 days, 8 assets)
Mean leverage: 0.55    median: 0.56    max: 1.13
Leverage cap (3.0x) binds: 0.0% of days

variant                                            sharpe  ann_vol  max_dd
(1) EW B&H, no vol target                           1.494    0.214  -0.416
(2) EW + vol target (gross)                         1.716    0.106  -0.178
(3) EW + vol target + TC                            1.702    0.106  -0.179
(4) EW + vol target + TC + financing                1.701    0.106  -0.179
(5) Per-asset vol + portfolio vol + TC + financing  1.589    0.107  -0.187
```

**reading the table:** vol targeting on an equal-weight basket adds +0.22 sharpe over raw b&h and halves drawdown (-42% → -18%). transaction costs eat 0.015. financing eats 0.001. adding asset-level vol targeting on top *hurts* by 0.11. the full ml system (xgboost vol forecasting + min-variance/erc portfolios from forecasted correlations) was tested separately and tied or underperformed variant (3) on sharpe — despite producing real predictive accuracy improvements.

## what this is

a rigorous walk-forward investigation of whether ml on publicly-free market data can produce sharpe edge over a vol-targeted baseline. universe: 8 assets (spy, qqq, msft, nvda, tsla, gld, tlt, btc-usd), 2015–2026 daily data via yfinance.

three ml problem framings were tested independently:

| phase | forecast quality | sharpe edge over naive |
|---|---|---|
| direction (1d & 5d, long-short & long-only) | ~0 | -0.05 to -1.0 |
| volatility (xgbregressor on log realized vol) | +8% rmse on 6/8 assets | ~0 |
| correlation (pooled xgb on fisher-z pair correlations) | +15% rmse on 97% of folds | ~0 (or negative with min-var) |

the pattern is structural and consistent across all three framings:

1. better forecasts react more, generating turnover that eats the gains
2. vol clustering is already captured by the trailing average — ml adds marginal accuracy at high cost
3. simpler weighting (equal-weight) avoids fitting portfolio weights to noise
4. min-variance optimization is return-blind and over-concentrates in low-vol assets regardless of forecast quality

## methodology

- **walk-forward expanding window**: 750-day initial train, 63-day refit cadence (~28 oos folds for equities, ~47 for btc)
- **honest benchmark**: vol-targeted equal-weight buy-and-hold at the same vol target — *not* raw b&h. most retail quant blogs use the wrong benchmark and report fake alpha.
- **transaction costs**: 8 bps per unit notional traded
- **financing costs**: 5% annual on leverage > 1
- **leverage cap**: 3x (never binds in practice — max actual leverage was 1.13x)
- **no look-ahead**: every estimate uses `.shift(1)` to ensure features at row t use data through t-1 only
- **per-ticker nan handling**: btc's 7-day-a-week index would otherwise corrupt every rolling-window feature on equities; latent bug fixed by per-ticker `dropna()` before feature engineering

## files

- [`data.py`](data.py) — 40-line production system. prints historical performance and today's target positions.
- [`ablation.py`](ablation.py) — source-of-edge attribution. decomposes the sharpe across diversification, vol targeting, transaction costs, financing, and the per-asset vol-target layer.

## running

```bash
pip install yfinance pandas numpy
python data.py        # production system: sharpe + today's target weights
python ablation.py    # edge attribution table
```

sample output of `data.py`:

```
Universe: SPY, QQQ, MSFT, NVDA, TSLA, GLD, TLT, BTC-USD
Window:   2015-01-05 → 2026-05-08  (2853 days)

  Sharpe:     1.717
  Ann vol:    0.106
  Cum return: 6.371
  Max DD:     -0.178

As of 2026-05-08:
  Portfolio leverage: 0.53
  Per-asset weight:   0.067  (8 assets, equal-weight)
```

## the strategy in one sentence

buy 8 different assets (stocks, gold, bonds, btc) in equal amounts and dial the whole position up or down based on how volatile the basket has been recently. that's it.

## honest caveats

- the backtest spans 11 years of mostly-bull, mostly-low-rate environment. the next 11 years could be structurally different.
- "sharpe 1.7" is a long-run statistical property, not a year-by-year guarantee.
- the strategy has zero predictive insight — the edge is purely behavioral discipline (vol targeting + diversification).
- ml was tested fairly across multiple framings, but absence of edge with public data does not preclude edge with non-public data (alt data, microstructure, fundamentals).

## why publish a negative result

most retail quant content reports fake alpha because it skips one of {walk-forward validation, transaction costs, vol-targeted benchmark}. the honest answer — *ml on liquid markets with publicly-free data does not add sharpe edge to a properly vol-targeted baseline* — is more useful than another fake-alpha xgboost backtest. this repo is the disconfirmation, with the methodology to defend it.
