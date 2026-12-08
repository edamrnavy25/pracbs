"""
Q.18 (A): Analyze customer demographics and spending patterns using measures of
variability and correlation. Dataset Source: Kaggle - Mall Customers Dataset
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Mall_Customers.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH)
    num_cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]

    print("=== 1. Customer Demographics ===")
    print("Total Customers:", len(df))
    print("\nGender Distribution:\n", df["Gender"].value_counts())
    print("\nGender Percentage (%):\n", (df["Gender"].value_counts(normalize=True) * 100).round(2))

    print("\n=== 2. Measures of Central Tendency & Variability ===")
    variability = pd.DataFrame({
        "Mean": df[num_cols].mean(),
        "Median": df[num_cols].median(),
        "Min": df[num_cols].min(),
        "Max": df[num_cols].max(),
        "Range": df[num_cols].max() - df[num_cols].min(),
        "Variance": df[num_cols].var(),
        "Std Dev": df[num_cols].std(),
        "IQR": df[num_cols].quantile(0.75) - df[num_cols].quantile(0.25),
        "CV (%)": (df[num_cols].std() / df[num_cols].mean()) * 100,
    })
    print(variability.round(3).to_string())

    print("\n=== 3. Mean Demographics & Spending by Gender ===")
    print(df.groupby("Gender")[num_cols].agg(["mean", "std"]).round(2))

    print("\n=== 4. Covariance Matrix ===")
    print(df[num_cols].cov().round(3))

    print("\n=== 5. Pearson Correlation Matrix ===")
    print(df[num_cols].corr(method="pearson").round(4))

    print("\n=== 6. Spearman Correlation Matrix ===")
    print(df[num_cols].corr(method="spearman").round(4))

    # Visualizations
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.scatterplot(
        data=df, x="Annual Income (k$)", y="Spending Score (1-100)",
        hue="Gender", ax=axes[0]
    )
    axes[0].set_title("Income vs Spending Score")

    sns.scatterplot(
        data=df, x="Age", y="Spending Score (1-100)",
        hue="Gender", ax=axes[1]
    )
    axes[1].set_title("Age vs Spending Score")

    sns.heatmap(df[num_cols].corr(), annot=True, cmap="YlGnBu", fmt=".3f", ax=axes[2])
    axes[2].set_title("Correlation Heatmap")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q18_A_mall_variability_corr.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
