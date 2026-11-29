import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

prices = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
returns = np.log(prices / prices.shift(1)).dropna()

mu = returns.mean() * 252
vol = returns.std() * np.sqrt(252)
cov = returns.cov() * 252
corr = returns.corr()

print("=== Annual return and volatility ===")
print(pd.DataFrame({"return": mu, "volatility": vol}).round(3))

eigvals, eigvecs = np.linalg.eigh(cov.values)
order = np.argsort(eigvals)[::-1]
eigvals, eigvecs = eigvals[order], eigvecs[:, order]
explained = eigvals / eigvals.sum()

print("\n=== Share of variance per component ===")
print(explained.round(3))
print("\n=== Loadings of component 1 ===")
print(pd.Series(eigvecs[:, 0], index=cov.columns).round(3))

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)))
ax.set_yticks(range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticklabels(corr.columns)
fig.colorbar(im, label="Correlation")
ax.set_title("Correlation of daily log returns")
fig.tight_layout()
fig.savefig("figures/correlation_heatmap.pdf")

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(range(1, len(explained) + 1), explained)
ax.set_xlabel("Principal component")
ax.set_ylabel("Share of total variance")
ax.set_title("Scree plot of the covariance matrix")
fig.tight_layout()
fig.savefig("figures/scree_plot.pdf")