"""Markowitz (1952) efficient frontier for a handful of stocks.

Estimate expected returns and the covariance matrix from historical prices,
solve for the minimum-variance portfolio at every level of return, then throw
10,000 random portfolios at the chart and check that none of them beat the curve.
"""

from __future__ import annotations

import argparse
import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252
DEFAULT_TICKERS = ["AAPL", "MSFT", "JPM", "XOM"]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_prices_yahoo(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"][tickers].dropna()
    if prices.empty:
        raise RuntimeError(f"No price data returned for {tickers}")
    return prices


def load_prices_csv(path: Path) -> pd.DataFrame:
    """CSV with a date column first and one adjusted-close column per ticker."""
    return pd.read_csv(path, index_col=0, parse_dates=True).dropna()


def demo_prices(years: int = 5, seed: int = 7) -> pd.DataFrame:
    """Synthetic daily prices for four fictional assets. Offline fallback only."""
    names = ["DEMO-A", "DEMO-B", "DEMO-C", "DEMO-D"]
    mu = np.array([0.17, 0.14, 0.10, 0.08])
    vol = np.array([0.30, 0.24, 0.22, 0.28])
    corr = np.array(
        [
            [1.00, 0.70, 0.35, 0.20],
            [0.70, 1.00, 0.40, 0.25],
            [0.35, 0.40, 1.00, 0.45],
            [0.20, 0.25, 0.45, 1.00],
        ]
    )
    cov = np.outer(vol, vol) * corr / TRADING_DAYS
    drift = (mu - 0.5 * vol**2) / TRADING_DAYS
    n = years * TRADING_DAYS
    rng = np.random.default_rng(seed)
    log_rets = rng.multivariate_normal(drift, cov, size=n)
    idx = pd.bdate_range(end=dt.date.today(), periods=n)
    return pd.DataFrame(100 * np.exp(np.cumsum(log_rets, axis=0)), index=idx, columns=names)


# --------------------------------------------------------------------------- #
# Estimation
# --------------------------------------------------------------------------- #
@dataclass
class Estimates:
    tickers: list[str]
    mu: np.ndarray  # annualized expected returns
    cov: np.ndarray  # annualized covariance matrix

    @property
    def vol(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def corr(self) -> np.ndarray:
        return self.cov / np.outer(self.vol, self.vol)


def estimate(prices: pd.DataFrame) -> Estimates:
    rets = prices.pct_change().dropna()
    return Estimates(
        tickers=list(prices.columns),
        mu=rets.mean().to_numpy() * TRADING_DAYS,
        cov=rets.cov().to_numpy() * TRADING_DAYS,
    )


# --------------------------------------------------------------------------- #
# Optimization
# --------------------------------------------------------------------------- #
def port_return(w: np.ndarray, mu: np.ndarray) -> float:
    return float(w @ mu)


def port_vol(w: np.ndarray, cov: np.ndarray) -> float:
    return float(np.sqrt(w @ cov @ w))


def min_variance(
    mu: np.ndarray,
    cov: np.ndarray,
    target: float | None = None,
    allow_short: bool = False,
    w0: np.ndarray | None = None,
) -> np.ndarray:
    """Lowest-variance fully-invested portfolio, optionally pinned to a target return."""
    n = len(mu)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}]
    if target is not None:
        cons.append({"type": "eq", "fun": lambda w: w @ mu - target, "jac": lambda w: mu})
    res = minimize(
        lambda w: w @ cov @ w,
        x0=np.full(n, 1 / n) if w0 is None else w0,
        jac=lambda w: 2 * cov @ w,
        bounds=None if allow_short else [(0.0, 1.0)] * n,
        constraints=cons,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"Optimizer failed (target={target}): {res.message}")
    w = res.x
    if not allow_short:
        w = np.clip(w, 0.0, None)
    return w / w.sum()


def max_sharpe(mu: np.ndarray, cov: np.ndarray, rf: float, allow_short: bool = False) -> np.ndarray:
    n = len(mu)
    res = minimize(
        lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w),
        x0=np.full(n, 1 / n),
        bounds=None if allow_short else [(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"Max-Sharpe optimizer failed: {res.message}")
    w = np.clip(res.x, 0.0, None) if not allow_short else res.x
    return w / w.sum()


@dataclass
class Frontier:
    returns: np.ndarray
    vols: np.ndarray
    weights: np.ndarray  # (n_points, n_assets)
    efficient: np.ndarray  # bool mask: True on the upper (efficient) branch


def trace_frontier(
    mu: np.ndarray, cov: np.ndarray, n_points: int = 200, allow_short: bool = False
) -> Frontier:
    """Minimum-variance boundary from the lowest to the highest attainable return.

    Long-only: returns span [min(mu), max(mu)]. With shorting the span is open,
    so we trace a band around the asset returns instead.
    """
    gmv = min_variance(mu, cov, allow_short=allow_short)
    r_gmv = port_return(gmv, mu)
    if allow_short:
        span = mu.max() - mu.min()
        lo, hi = mu.min() - 0.5 * span, mu.max() + 0.5 * span
    else:
        lo, hi = mu.min(), mu.max()

    n_lo = max(2, int(n_points * (r_gmv - lo) / (hi - lo)))
    targets = np.concatenate(
        [np.linspace(lo, r_gmv, n_lo, endpoint=False), np.linspace(r_gmv, hi, n_points - n_lo)]
    )
    weights, w_prev = [], gmv
    for t in targets:
        w_prev = min_variance(mu, cov, target=t, allow_short=allow_short, w0=w_prev)
        weights.append(w_prev)
    W = np.array(weights)
    return Frontier(
        returns=W @ mu,
        vols=np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W)),
        weights=W,
        efficient=targets >= r_gmv - 1e-12,
    )


def random_portfolios(n_assets: int, n: int, seed: int = 42) -> np.ndarray:
    """Long-only weights drawn uniformly from the simplex."""
    return np.random.default_rng(seed).dirichlet(np.ones(n_assets), size=n)


def frontier_gap(frontier: Frontier, rets: np.ndarray, vols: np.ndarray) -> np.ndarray:
    """Random portfolio vol minus frontier vol at the same return (>= 0 means it lost)."""
    order = np.argsort(frontier.returns)
    boundary = np.interp(rets, frontier.returns[order], frontier.vols[order])
    return vols - boundary


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
ACCENT = "#f47230"  # max Sharpe
GMV_COLOR = "#00b894"  # global minimum variance


def plot(
    est: Estimates,
    frontier: Frontier,
    rand_rets: np.ndarray,
    rand_vols: np.ndarray,
    w_gmv: np.ndarray,
    w_tan: np.ndarray,
    rf: float,
    subtitle: str,
    out: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(11, 7), dpi=180)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    # Random portfolios, colored by Sharpe ratio (single-hue sequential ramp)
    sharpe = (rand_rets - rf) / rand_vols
    blues = LinearSegmentedColormap.from_list("seq", ["#cfe3fa", "#257de0", "#0b2f5c"])
    sc = ax.scatter(
        rand_vols, rand_rets, c=sharpe, cmap=blues, s=5, linewidths=0, alpha=0.75,
        label=f"{len(rand_rets):,} random portfolios", zorder=2,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.035)
    cbar.set_label(f"Sharpe ratio (rf = {rf:.1%})", color=INK_2)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=INK_2)

    # Frontier: efficient branch solid, inefficient branch dashed
    eff, ineff = frontier.efficient, ~frontier.efficient
    ax.plot(frontier.vols[ineff], frontier.returns[ineff], color=INK_2, lw=1.5, ls=(0, (4, 3)),
            label="Inefficient half of the boundary", zorder=3)
    ax.plot(frontier.vols[eff], frontier.returns[eff], color=INK, lw=2.5,
            label="Efficient frontier", zorder=4)

    # Individual stocks
    ax.scatter(est.vol, est.mu, marker="D", s=55, color="white", edgecolors=INK, linewidths=1.5,
               zorder=5, label="Individual stocks")
    for t, x, y in zip(est.tickers, est.vol, est.mu):
        ax.annotate(t, (x, y), xytext=(8, -3), textcoords="offset points", color=INK,
                    fontsize=10, fontweight="bold")

    # Special portfolios
    for w, color, name, offset in [
        (w_gmv, GMV_COLOR, "Min variance", (-12, -22)),
        (w_tan, ACCENT, "Max Sharpe", (-12, 12)),
    ]:
        x, y = port_vol(w, est.cov), port_return(w, est.mu)
        ax.scatter([x], [y], s=150, marker="*", color=color, edgecolors="white", linewidths=1.2,
                   zorder=6, label=name)
        ax.annotate(f"{name}\n{y:.1%} return · {x:.1%} vol", (x, y), xytext=offset,
                    textcoords="offset points", ha="right", va="center", fontsize=9, color=INK)

    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Annualized volatility (risk)")
    ax.set_ylabel("Annualized expected return")
    x_lo = frontier.vols.min()
    x_hi = max(est.vol.max(), rand_vols.max())
    pad = 0.08 * (x_hi - x_lo)
    ax.set_xlim(x_lo - 2.5 * pad, x_hi + 1.8 * pad)
    y_lo, y_hi = min(est.mu.min(), rand_rets.min()), max(est.mu.max(), rand_rets.max())
    ypad = 0.06 * (y_hi - y_lo)
    ax.set_ylim(y_lo - ypad, y_hi + ypad)

    fig.text(0.06, 0.965, "Efficient frontier: " + " · ".join(est.tickers), fontsize=16,
             fontweight="bold", color=INK, ha="left")
    fig.text(0.06, 0.928, subtitle, fontsize=10, color=INK_2, ha="left")
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK, markerscale=1.0)
    fig.subplots_adjust(left=0.07, right=0.95, top=0.88, bottom=0.09)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def fmt_weights(tickers: list[str], w: np.ndarray) -> str:
    return "  ".join(f"{t} {x:6.1%}" for t, x in zip(tickers, w))


def main(argv: list[str] | None = None) -> None:
    today = dt.date.today()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    p.add_argument("--start", default=str(today.replace(year=today.year - 5)))
    p.add_argument("--end", default=str(today))
    p.add_argument("--csv", type=Path, help="load prices from a CSV instead of Yahoo Finance")
    p.add_argument("--demo", action="store_true", help="synthetic offline data (no network)")
    p.add_argument("--n-random", type=int, default=10_000)
    p.add_argument("--rf", type=float, default=0.04, help="risk-free rate for Sharpe ratios")
    p.add_argument("--allow-short", action="store_true", help="drop the long-only constraint on the frontier")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("assets/frontier.png"))
    args = p.parse_args(argv)

    if args.demo:
        prices, source = demo_prices(), "synthetic demo data (not real prices)"
    elif args.csv:
        prices, source = load_prices_csv(args.csv), f"prices from {args.csv.name}"
    else:
        prices, source = load_prices_yahoo(args.tickers, args.start, args.end), "Yahoo Finance adjusted closes"

    est = estimate(prices)
    span = f"{prices.index[0]:%b %Y} – {prices.index[-1]:%b %Y}"

    frontier = trace_frontier(est.mu, est.cov, allow_short=args.allow_short)
    w_gmv = min_variance(est.mu, est.cov, allow_short=args.allow_short)
    w_tan = max_sharpe(est.mu, est.cov, args.rf, allow_short=args.allow_short)

    W = random_portfolios(len(est.tickers), args.n_random, seed=args.seed)
    rand_rets = W @ est.mu
    rand_vols = np.sqrt(np.einsum("ij,jk,ik->i", W, est.cov, W))
    gap = frontier_gap(frontier, rand_rets, rand_vols)
    beaten = int((gap < -1e-6).sum())

    pd.set_option("display.float_format", lambda x: f"{x:8.4f}")
    print(f"\nData: {source}, {span} ({len(prices)} trading days)\n")
    print("Annualized expected return / volatility:")
    print(pd.DataFrame({"return": est.mu, "vol": est.vol}, index=est.tickers).to_string(), "\n")
    print("Correlation matrix:")
    print(pd.DataFrame(est.corr, index=est.tickers, columns=est.tickers).to_string(), "\n")
    for name, w in [("Min variance", w_gmv), (f"Max Sharpe (rf={args.rf:.1%})", w_tan)]:
        print(f"{name:<22} ret {port_return(w, est.mu):6.2%}  vol {port_vol(w, est.cov):6.2%}  | {fmt_weights(est.tickers, w)}")
    print(f"\n{args.n_random:,} random portfolios -> {beaten} beat the frontier "
          f"(closest one sits {gap.min():.2e} vol above the curve)")

    subtitle = (f"{source}, {span}  ·  long-only" if not args.allow_short else f"{source}, {span}  ·  shorting allowed")
    plot(est, frontier, rand_rets, rand_vols, w_gmv, w_tan, args.rf, subtitle, args.out)
    print(f"Chart saved to {args.out}")


if __name__ == "__main__":
    main()
