import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

RF = 0.02  # risk-free rate assumption (2% per year)

prices = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
returns = np.log(prices / prices.shift(1)).dropna()
mu = returns.mean() * 252
cov = returns.cov() * 252
names = mu.index
n = len(mu)

def ret(w):
    return w @ mu.values

def vol(w):
    return np.sqrt(w @ cov.values @ w)

bounds = [(0, 1)] * n                                   # long-only
budget = {"type": "eq", "fun": lambda w: w.sum() - 1}   # weights sum to 1
w0 = np.ones(n) / n

# 1. Minimum-variance portfolio
minvar = minimize(lambda w: w @ cov.values @ w, w0, method="SLSQP",
                  bounds=bounds, constraints=[budget])

# 2. Maximum-Sharpe portfolio
maxsharpe = minimize(lambda w: -(ret(w) - RF) / vol(w), w0, method="SLSQP",
                     bounds=bounds, constraints=[budget])

# 3. Efficient frontier: minimum variance for each target return
targets = np.linspace(ret(minvar.x), mu.max() * 0.98, 40)
frontier = []
for t in targets:
    cons = [budget, {"type": "eq", "fun": lambda w, t=t: ret(w) - t}]
    r = minimize(lambda w: w @ cov.values @ w, w0, method="SLSQP",
                 bounds=bounds, constraints=cons)
    if r.success:
        frontier.append((vol(r.x), ret(r.x)))
frontier = np.array(frontier)

def report(name, w):
    print(f"\n=== {name} ===")
    print(f"Return {ret(w):.3f} | Volatility {vol(w):.3f} | Sharpe {(ret(w)-RF)/vol(w):.3f}")
    s = pd.Series(w, index=names)
    print(s[s > 0.001].round(3).sort_values(ascending=False))

print("Optimizer success:", minvar.success, maxsharpe.success)
report("Minimum variance", minvar.x)
report("Maximum Sharpe", maxsharpe.x)
report("Equal weight (1/N)", w0)

# Figure: efficient frontier
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(frontier[:, 0], frontier[:, 1], lw=2, label="Efficient frontier")
ax.scatter(np.sqrt(np.diag(cov)), mu, color="grey", label="Individual stocks")
for nm, x, y in zip(names, np.sqrt(np.diag(cov)), mu):
    ax.annotate(nm, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.scatter(vol(minvar.x), ret(minvar.x), color="green", s=80, marker="*", label="Min variance")
ax.scatter(vol(maxsharpe.x), ret(maxsharpe.x), color="red", s=80, marker="*", label="Max Sharpe")
ax.scatter(vol(w0), ret(w0), color="black", s=40, marker="s", label="Equal weight")
ax.set_xlabel("Annual volatility")
ax.set_ylabel("Annual expected return")
ax.set_title("Efficient frontier (long-only)")
ax.legend()
fig.tight_layout()
fig.savefig("figures/efficient_frontier.pdf")