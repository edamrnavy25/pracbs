"""
Q.20 (B): Analyze discrete probability distributions using retail transaction data.
Compute Poisson probabilities and plot Binomial and Poisson probability distributions.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binom, poisson

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "retail_transactions.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH)

    # 1. Poisson Analysis on Hourly Transactions
    txn = df["Transactions_Per_Hour"]
    lam = txn.mean()
    print("=== 1. Poisson Distribution Analysis (Hourly Retail Transactions) ===")
    print(f"Days observed: {len(df)}")
    print(f"Empirical Mean (lambda) = {lam:.4f}, Variance = {txn.var():.4f}")

    for k in [10, 12, 14, 15, 18, 20]:
        pmf_val = poisson.pmf(k, mu=lam)
        cdf_val = poisson.cdf(k, mu=lam)
        print(f"  k = {k:2d}: P(X = {k:2d}) = {pmf_val:.4f}, P(X <= {k:2d}) = {cdf_val:.4f}, P(X > {k:2d}) = {1 - cdf_val:.4f}")

    # 2. Binomial Analysis on Returned Orders out of n Sampled Orders
    n_trials = int(df["Sampled_Orders"].iloc[0])
    p_return = df["Returned_Orders"].sum() / df["Sampled_Orders"].sum()
    print("\n=== 2. Binomial Distribution Analysis (Order Returns) ===")
    print(f"Number of trials (n) = {n_trials}, Estimated Return Probability (p) = {p_return:.4f}")
    print(f"Expected returns per batch (n*p) = {n_trials * p_return:.4f}")

    for k in range(0, 7):
        b_pmf = binom.pmf(k, n=n_trials, p=p_return)
        print(f"  P(X = {k} returns out of {n_trials}) = {b_pmf:.4f}")

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Poisson plot (Theoretical PMF vs Empirical Histogram)
    k_pois = np.arange(max(0, int(lam - 12)), int(lam + 14))
    pois_pmf = poisson.pmf(k_pois, mu=lam)
    emp_counts = txn.value_counts(normalize=True).reindex(k_pois, fill_value=0)
    axes[0].bar(k_pois, emp_counts.values, alpha=0.5, color="skyblue", label="Empirical Freq")
    axes[0].plot(k_pois, pois_pmf, "o-", color="navy", label=f"Poisson PMF (lambda={lam:.2f})")
    axes[0].set_title("Poisson Distribution: Transactions Per Hour")
    axes[0].set_xlabel("Number of Transactions (k)")
    axes[0].set_ylabel("Probability")
    axes[0].legend()

    # Binomial plot
    k_bin = np.arange(0, n_trials + 1)
    bin_pmf = binom.pmf(k_bin, n=n_trials, p=p_return)
    axes[1].bar(k_bin, bin_pmf, color="coral", edgecolor="black", alpha=0.8)
    axes[1].set_title(f"Binomial Distribution: Order Returns (n={n_trials}, p={p_return:.3f})")
    axes[1].set_xlabel("Number of Returned Orders (k)")
    axes[1].set_ylabel("Probability P(X = k)")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q20_B_discrete_distributions.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
