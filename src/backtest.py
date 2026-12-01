import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

RF = 0.02
SPLIT = 0.7

prices = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
cut = int(len(prices) * SPLIT)

# Training: estimate mu and covariance on the first 70% of days
train_log = np.log(prices.iloc[:cut] / prices.iloc[:cut].shift(1)).dropna()
mu = train_log.mean() * 252
cov = train_log.cov() * 252
names = mu.index
n = len(mu)

# Test: simple daily returns on the last 30% of days
test_ret = prices.iloc[cut - 1:].pct_change().dropna()

print(f"Train: {prices.index[0].date()} to {prices.index[cut-1].date()}")
print(f"Test:  {prices.index[cut].date()} to {prices.index[-1].date()}")

def ret(w):
    return w @ mu.values

def vol(w):
    return np.sqrt(w @ cov.values @ w)

bounds = [(0, 1)] * n
budget = {"type": "eq", "fun": lambda w: w.sum() - 1}
w0 = np.ones(n) / n

minvar = minimize(lambda w: w @ cov.values @ w, w0, method="SLSQP",
                  bounds=bounds, constraints=[budget])
maxsharpe = minimize(lambda w: -(ret(w) - RF) / vol(w), w0, method="SLSQP",
                     bounds=bounds, constraints=[budget])

portfolios = {
    "Max Sharpe": maxsharpe.x,
    "Min variance": minvar.x,
    "Equal weight (1/N)": w0,
}

print("\n=== Weights chosen on training data ===")
print(pd.DataFrame(portfolios, index=names).round(3))

# Evaluate on the test period (fixed weights, rebalanced daily)
rows, curves = [], {}
for label, w in portfolios.items():
    r = test_ret.values @ w
    curves[label] = (1 + pd.Series(r, index=test_ret.index)).cumprod()
    ann_ret = r.mean() * 252
    ann_vol = r.std() * np.sqrt(252)
    rows.append({"portfolio": label,
                 "return": ann_ret,
                 "volatility": ann_vol,
                 "sharpe": (ann_ret - RF) / ann_vol})

print("\n=== Out-of-sample performance (test period) ===")
print(pd.DataFrame(rows).set_index("portfolio").round(3))

print("\n=== In-sample (training) Sharpe for comparison ===")
for label, w in portfolios.items():
    print(f"{label}: {(ret(w) - RF) / vol(w):.3f}")

fig, ax = plt.subplots(figsize=(8, 5))
for label, curve in curves.items():
    ax.plot(curve.index, curve.values, label=label)
ax.set_ylabel("Growth of 1 euro")
ax.set_title("Out-of-sample cumulative performance")
ax.legend()
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig("figures/out_of_sample.pdf")
