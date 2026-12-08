"""
Q.7 (B): Apply Chi-Square tests and inferential statistical techniques on
real-world data. Dataset Source: Kaggle - Titanic Dataset
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "titanic.csv")


def run_chi2_independence(df: pd.DataFrame, col1: str, col2: str):
    table = pd.crosstab(df[col1], df[col2])
    chi2, p_val, dof, expected = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    min_dim = min(table.shape) - 1
    cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0.0

    print(f"\n--- Chi-Square Test of Independence: {col1} vs {col2} ---")
    print("Observed Contingency Table:\n", table)
    print(f"Chi2 Statistic = {chi2:.4f}, dof = {dof}, p-value = {p_val:.4e}, Cramer's V = {cramers_v:.4f}")
    if p_val < 0.05:
        print(f"Decision: Reject H0 -> Significant association between {col1} and {col2}.")
    else:
        print(f"Decision: Fail to reject H0 -> No significant association between {col1} and {col2}.")


def main():
    df = pd.read_csv(DATA_PATH)

    print("=== 1. Chi-Square Tests of Independence ===")
    run_chi2_independence(df, "Sex", "Survived")
    run_chi2_independence(df, "Pclass", "Survived")
    run_chi2_independence(df.dropna(subset=["Embarked"]), "Embarked", "Survived")

    print("\n=== 2. Chi-Square Goodness-of-Fit Test (Pclass Uniformity) ===")
    obs_pclass = df["Pclass"].value_counts().sort_index()
    expected_uniform = np.full(len(obs_pclass), len(df) / len(obs_pclass))
    gof_stat, gof_p = stats.chisquare(f_obs=obs_pclass.values, f_exp=expected_uniform)
    print("Observed Pclass counts:", obs_pclass.to_dict())
    print(f"Chi2 = {gof_stat:.4f}, p-value = {gof_p:.4e}")
    print("Decision:", "Reject H0 (not uniformly distributed)" if gof_p < 0.05 else "Fail to reject H0")

    print("\n=== 3. Inferential Statistics: 95% Confidence Intervals & t-Test ===")
    ages = df["Age"].dropna()
    ci_age = stats.t.interval(0.95, df=len(ages) - 1, loc=ages.mean(), scale=stats.sem(ages))
    print(f"Mean Age = {ages.mean():.2f}, 95% CI = ({ci_age[0]:.2f}, {ci_age[1]:.2f})")

    fare_surv = df[df["Survived"] == 1]["Fare"]
    fare_died = df[df["Survived"] == 0]["Fare"]
    t_stat, t_p = stats.ttest_ind(fare_surv, fare_died, equal_var=False)
    print(f"Mean Fare (Survived) = {fare_surv.mean():.2f}, Mean Fare (Not Survived) = {fare_died.mean():.2f}")
    print(f"Welch t-test for Fare difference: t = {t_stat:.4f}, p = {t_p:.4e}")


if __name__ == "__main__":
    main()
