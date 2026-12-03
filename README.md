# Markowitz Portfolio Optimization on European Stocks

Advanced Math project, Vrije Universiteit Brussel.

**Website:** https://trucnguyen-byte0626628.github.io/markowitz-european-stocks/

## Research question
What does an optimal Markowitz portfolio of European stocks look like, and does it
remain efficient out-of-sample compared with an equal-weight (1/N) portfolio?

## Data
- 12 euro-denominated European stocks across sectors: ASML, SAP, LVMH, L'Oréal, Airbus,
  Siemens, AB InBev, KBC, UCB, Enel, TotalEnergies, Sanofi.
- Daily adjusted close prices, 2019-01-01 to 2026-11-01, from `yfinance`.
- Days with missing data for any stock are dropped (1,987 trading days remain).
- Reproduce: `python src/download.py` (writes `data/prices.csv`).

## Analyses
1. **Covariance and PCA** (`src/analysis.py`): annualised covariance matrix of daily log
   returns, eigendecomposition with `numpy.linalg.eigh`.
2. **Markowitz optimisation** (`src/optimize.py`): minimum-variance and maximum-Sharpe
   portfolios and the efficient frontier, via constrained optimisation (SLSQP).
3. **Out-of-sample test** (`src/backtest.py`): optimise on the first 70% of days
   (2019-01-02 to 2024-06-21), evaluate on the last 30% (2024-06-24 to 2026-10-30).

## Main findings
- **Common factor:** the first principal component explains 42.7% of total variance and
  all stocks load on it with the same sign (a European market factor). Cyclical and
  industrial stocks load most (Airbus 0.43, ASML 0.37, Siemens 0.36), defensive ones
  least (Sanofi 0.12, UCB 0.15).
- **Concentration:** on the training data, maximum Sharpe puts 64% in ASML, 22% in UCB
  and 13% in L'Oréal. Minimum variance is more diversified (Sanofi 30%, L'Oréal 22%,
  UCB 18%).
- **Out-of-sample (annualised):**

| Portfolio | Return | Volatility | Sharpe |
|---|---|---|---|
| Max Sharpe | 25.3% | 30.1% | 0.77 |
| Min variance | 15.1% | 16.0% | 0.82 |
| Equal weight (1/N) | 16.4% | 15.2% | 0.95 |

- The max-Sharpe portfolio had an in-sample Sharpe of 1.01 but 0.77 out-of-sample, while
  1/N did not deteriorate. Optimised portfolios did not beat 1/N on this dataset.

## Assumptions and limitations
- Risk-free rate 2%, long-only, no transaction costs, daily rebalancing to fixed weights.
- Expected returns are estimated from a short history and are very noisy; the maximum
  Sharpe portfolio amplifies that error.
- A single train/test split with about 2.3 years of test data: the Sharpe differences are
  not statistically conclusive.
- The test period was favourable for European equities, so only compare portfolios
  within the same period.

## Repository structure
- `data/`: price data (CSV)
- `src/`: `download.py`, `analysis.py`, `optimize.py`, `backtest.py`
- `figures/`: figures exported as PDF
- `docs/`: website source (GitHub Pages)
- `requirements.txt`: Python dependencies

## How to run
    pip install -r requirements.txt
    python src/download.py
    python src/analysis.py
    python src/optimize.py
    python src/backtest.py
