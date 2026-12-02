# Efficient Frontier

In 1952 Harry Markowitz, then a 24-year-old grad student at the University of Chicago, published *Portfolio Selection* and turned diversification into math. His key point was that a stock's risk can't be judged on its own. What matters is how the stocks move together.

This repo rebuilds that idea in about 300 lines of Python:

1. Take 4 stocks (default: `AAPL MSFT JPM XOM`) and pull 5 years of daily adjusted closes.
2. Estimate each stock's expected return **μ** and the **covariance matrix Σ**.
3. For every level of return, solve for the **lowest-risk mix**. Those solutions form the efficient frontier.
4. Plot **10,000 random portfolios**. None of them beats the curve, and the script checks that numerically.

![Efficient frontier](assets/frontier_demo.png)

*The chart above uses offline synthetic data (`--demo`). Run the script to regenerate it with real prices.*

## The math

For portfolio weights **w** over *n* assets:

```
expected return   R(w) = wᵀμ
risk              σ(w) = √(wᵀΣw)
```

At each target return *r*, the frontier solves:

```
minimize    wᵀΣw
subject to  wᵀμ = r          (hit the target return)
            Σ wᵢ = 1          (fully invested)
            wᵢ ≥ 0            (long-only; drop with --allow-short)
```

Sweeping *r* from the lowest to the highest attainable return traces the minimum-variance boundary. The part above the **global minimum-variance** portfolio is the **efficient frontier**. Below that point, the same risk can buy a higher return, so those portfolios are inefficient (dashed line).

The covariance terms are what make this work. When two stocks are less than perfectly correlated, mixing them gives a portfolio whose volatility is *lower* than the weighted average of their volatilities. The bend of the curve to the left of the individual stocks is the gain from diversification.

The chart also marks the **max-Sharpe (tangency) portfolio**, the point with the best return per unit of risk above the risk-free rate.

## Quick start

One-time setup. This creates a `.venv` folder in the project and installs everything into it, so you don't need `pip` on your PATH:

```bash
./setup.sh
```

Then, in every new terminal:

```bash
source .venv/bin/activate
python frontier.py                                   # AAPL MSFT JPM XOM, last 5 years
python frontier.py --tickers NVDA KO TLT GLD         # any tickers
python frontier.py --start 2015-01-01 --end 2025-01-01
python frontier.py --allow-short                     # unconstrained frontier
python frontier.py --csv my_prices.csv               # your own data: date column + one column per ticker
python frontier.py --demo                            # offline synthetic data
```

The script prints the estimated returns, volatilities, correlation matrix, and the weights of the min-variance and max-Sharpe portfolios, then reports how many random portfolios beat the frontier (always 0):

```
Min variance           ret 15.48%  vol 18.66%  | DEMO-A   7.0%  DEMO-B  34.7%  DEMO-C  39.2%  DEMO-D  19.1%
Max Sharpe (rf=4.0%)   ret 21.52%  vol 20.62%  | DEMO-A   0.0%  DEMO-B  50.5%  DEMO-C   0.0%  DEMO-D  49.5%

10,000 random portfolios -> 0 beat the frontier (closest one sits 3.00e-07 vol above the curve)
```

| Flag | Default | |
|---|---|---|
| `--tickers` | `AAPL MSFT JPM XOM` | any Yahoo Finance symbols |
| `--start` / `--end` | last 5 years | price window |
| `--n-random` | `10000` | random portfolios to scatter |
| `--rf` | `0.04` | risk-free rate for Sharpe ratios |
| `--allow-short` | off | allow negative weights on the frontier |
| `--out` | `assets/frontier.png` | chart path |

## Tests

```bash
source .venv/bin/activate && pytest -q
```

The tests check that frontier weights are fully invested and long-only, that the efficient branch rises in both risk and return, and that the global minimum-variance portfolio matches the closed form `Σ⁻¹1 / 1ᵀΣ⁻¹1` when shorting is allowed. They also check that none of 10,000 random portfolios beats the frontier or the max-Sharpe portfolio.

## Caveats

- **Estimation error is the real enemy.** Historical mean returns are very noisy, and the optimizer treats them as truth, so small changes to μ can swing the weights a lot. Covariance estimates are far more stable than mean estimates. This is why practitioners shrink μ (Black–Litterman), shrink Σ (Ledoit–Wolf), or skip μ and use minimum-variance or risk parity.
- Past returns are not forecasts. This is a teaching tool, not investment advice.

## Reference

Markowitz, H. (1952). Portfolio Selection. *The Journal of Finance*, 7(1), 77–91.
