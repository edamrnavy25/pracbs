"""
Q.11 (B): Study the characteristics of the Normal Distribution and demonstrate
the Central Limit Theorem.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    rng = np.random.default_rng(42)

    # Part 1: Characteristics of the Normal Distribution
    mu, sigma = 100.0, 15.0
    norm_samples = rng.normal(loc=mu, scale=sigma, size=10000)
    within_1sd = np.mean(np.abs(norm_samples - mu) <= sigma) * 100
    within_2sd = np.mean(np.abs(norm_samples - mu) <= 2 * sigma) * 100
    within_3sd = np.mean(np.abs(norm_samples - mu) <= 3 * sigma) * 100

    print("=== 1. Characteristics of Normal Distribution (mu=100, sigma=15) ===")
    print(f"Sample Mean = {norm_samples.mean():.2f}, Median = {np.median(norm_samples):.2f}")
    print(f"Sample Std  = {norm_samples.std(ddof=1):.2f}")
    print(f"Skewness    = {stats.skew(norm_samples):.4f} (theoretical = 0)")
    print(f"Kurtosis    = {stats.kurtosis(norm_samples):.4f} (excess, theoretical = 0)")
    print("Empirical Rule Verification:")
    print(f"  Within +-1 sigma: {within_1sd:.2f}% (theoretical ~68.27%)")
    print(f"  Within +-2 sigma: {within_2sd:.2f}% (theoretical ~95.45%)")
    print(f"  Within +-3 sigma: {within_3sd:.2f}% (theoretical ~99.73%)")

    # Part 2: Central Limit Theorem (Sampling from Exponential Distribution)
    pop_scale = 2.0  # mean = 2.0, std = 2.0
    sample_sizes = [2, 5, 10, 30]
    n_simulations = 5000

    print("\n=== 2. Central Limit Theorem Demonstration (Exponential Population, mu=2, sigma=2) ===")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, n in zip(axes.ravel(), sample_sizes):
        samples = rng.exponential(scale=pop_scale, size=(n_simulations, n))
        sample_means = samples.mean(axis=1)
        theo_se = pop_scale / np.sqrt(n)
        emp_se = sample_means.std(ddof=1)
        print(f"  n = {n:2d}: Mean of Sample Means = {sample_means.mean():.4f} (mu={pop_scale}), "
              f"SE = {emp_se:.4f} (sigma/sqrt(n)={theo_se:.4f}), Skewness = {stats.skew(sample_means):.4f}")

        ax.hist(sample_means, bins=35, density=True, alpha=0.65, color="steelblue", edgecolor="white")
        x_grid = np.linspace(sample_means.min(), sample_means.max(), 200)
        ax.plot(x_grid, stats.norm.pdf(x_grid, loc=pop_scale, scale=theo_se), "r-", lw=2, label="Normal PDF")
        ax.set_title(f"Sampling Distribution of Mean (n = {n})")
        ax.set_xlabel("Sample Mean")
        ax.set_ylabel("Density")
        ax.legend()

    plt.suptitle("Central Limit Theorem: Sample Means Converging to Normal Distribution", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q11_B_normal_and_clt.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
