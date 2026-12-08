"""
Q.16 (B): Perform hypothesis testing using t-test and z-test.
Dataset Source: Kaggle - Mall Customers Dataset
"""

import os
import math
import pandas as pd
from scipy import stats
from statsmodels.stats.weightstats import ztest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Mall_Customers.csv")


def interpret(p_value: float, alpha: float = 0.05) -> str:
    if p_value < alpha:
        return f"Reject H0 (p = {p_value:.4f} < {alpha})"
    return f"Fail to reject H0 (p = {p_value:.4f} >= {alpha})"


def main():
    df = pd.read_csv(DATA_PATH)
    spending = df["Spending Score (1-100)"]
    income = df["Annual Income (k$)"]

    male_spending = df[df["Gender"] == "Male"]["Spending Score (1-100)"]
    female_spending = df[df["Gender"] == "Female"]["Spending Score (1-100)"]

    print("=== 1. One-Sample t-test ===")
    print("H0: Mean Spending Score == 50  |  H1: Mean Spending Score != 50")
    t_stat1, p_val1 = stats.ttest_1samp(spending, popmean=50.0)
    print(f"Sample Mean = {spending.mean():.3f}, t-statistic = {t_stat1:.4f}, p-value = {p_val1:.4f}")
    print("Decision:", interpret(p_val1))

    print("\n=== 2. Independent Two-Sample t-test (Male vs Female Spending Score) ===")
    print("H0: Mean_Male == Mean_Female  |  H1: Mean_Male != Mean_Female")
    t_stat2, p_val2 = stats.ttest_ind(male_spending, female_spending, equal_var=False)
    print(f"Male Mean = {male_spending.mean():.3f}, Female Mean = {female_spending.mean():.3f}")
    print(f"t-statistic = {t_stat2:.4f}, p-value = {p_val2:.4f}")
    print("Decision:", interpret(p_val2))

    print("\n=== 3. One-Sample z-test (Annual Income vs hypothesized mean 60 k$) ===")
    print("H0: Mean Annual Income == 60  |  H1: Mean Annual Income != 60")
    z_stat1, zp_val1 = ztest(income, value=60.0)
    # Manual formula verification
    z_manual = (income.mean() - 60.0) / (income.std(ddof=1) / math.sqrt(len(income)))
    print(f"Sample Mean = {income.mean():.3f}, z-statistic = {z_stat1:.4f} (manual: {z_manual:.4f}), p-value = {zp_val1:.4f}")
    print("Decision:", interpret(zp_val1))

    print("\n=== 4. Two-Sample z-test (Male vs Female Spending Score) ===")
    print("H0: Mean_Male == Mean_Female  |  H1: Mean_Male != Mean_Female")
    z_stat2, zp_val2 = ztest(male_spending, female_spending)
    print(f"z-statistic = {z_stat2:.4f}, p-value = {zp_val2:.4f}")
    print("Decision:", interpret(zp_val2))


if __name__ == "__main__":
    main()
