"""
Q.10 (A): Compute Karl Pearson's Correlation Coefficient among the numerical
variables. Dataset Source: Scikit-learn Built-in Dataset / UCI Iris Dataset
"""

import os
import math
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from scipy.stats import pearsonr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def karl_pearson_r(x: pd.Series, y: pd.Series) -> float:
    """Compute Karl Pearson's correlation coefficient from first principles."""
    mean_x = x.mean()
    mean_y = y.mean()
    num = ((x - mean_x) * (y - mean_y)).sum()
    den = math.sqrt(((x - mean_x) ** 2).sum() * ((y - mean_y) ** 2).sum())
    return num / den if den != 0 else 0.0


def main():
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    num_cols = iris.feature_names

    print("=== Iris Dataset (First 5 Rows) ===")
    print(df.head())

    print("\n=== Karl Pearson's Correlation Matrix (Pandas) ===")
    corr_matrix = df[num_cols].corr(method="pearson")
    print(corr_matrix.round(4).to_string())

    print("\n=== Pairwise Karl Pearson's r (Manual Formula vs SciPy + p-value) ===")
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            c1, c2 = num_cols[i], num_cols[j]
            r_manual = karl_pearson_r(df[c1], df[c2])
            r_scipy, p_val = pearsonr(df[c1], df[c2])
            print(f"  {c1} vs {c2}: r_manual = {r_manual:.4f}, r_scipy = {r_scipy:.4f}, p = {p_val:.4e}")

    # Visualization
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".3f", linewidths=0.5)
    plt.title("Karl Pearson Correlation Heatmap - Iris Dataset")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q10_A_iris_pearson_corr.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
