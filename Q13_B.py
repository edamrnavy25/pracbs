"""
Q.13 (B): Determine whether sales differ significantly across product categories
using ANOVA. Dataset Source: Kaggle - Superstore Sales Dataset
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "SampleSuperstore.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH, encoding_errors="ignore")
    df = df.dropna(subset=["Category", "Sales"]).copy()

    print("=== 1. Group Summary Statistics by Product Category ===")
    summary = df.groupby("Category")["Sales"].agg(["count", "mean", "median", "std"])
    print(summary.round(2).to_string())

    # One-Way ANOVA using SciPy
    groups = [grp["Sales"].values for _, grp in df.groupby("Category")]
    f_stat, p_val = stats.f_oneway(*groups)

    print("\n=== 2. One-Way ANOVA Hypotheses & Result ===")
    print("H0: Mean Sales are equal across all product categories")
    print("H1: At least one category has a significantly different mean Sales")
    print(f"F-statistic = {f_stat:.4f}, p-value = {p_val:.4e}")
    if p_val < 0.05:
        print("Decision: Reject H0 -> Sales differ significantly across product categories.")
    else:
        print("Decision: Fail to reject H0 -> No significant difference in mean Sales.")

    # ANOVA Table using Statsmodels
    print("\n=== 3. Statsmodels ANOVA Table ===")
    model = ols("Sales ~ C(Category)", data=df).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    print(anova_table.round(4))

    # Post-hoc Tukey HSD Test
    print("\n=== 4. Tukey HSD Post-Hoc Test ===")
    tukey = pairwise_tukeyhsd(endog=df["Sales"], groups=df["Category"], alpha=0.05)
    print(tukey)

    # Visualization
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="Category", y="Sales", errorbar=("ci", 95), palette="viridis")
    plt.title("Mean Sales Across Product Categories (95% CI)")
    plt.ylabel("Mean Sales")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q13_B_superstore_anova.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
