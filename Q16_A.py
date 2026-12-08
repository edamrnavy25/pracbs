"""
Q.16 (A): Analyze students' academic performance using descriptive statistics
and Python. (Dataset Source: Kaggle - Students Performance in Exams Dataset)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "StudentsPerformance.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH)
    score_cols = ["math score", "reading score", "writing score"]
    df["average score"] = df[score_cols].mean(axis=1)

    print("=== Dataset Overview ===")
    print("Shape:", df.shape)
    print("\nFirst 5 rows:\n", df.head())
    print("\nMissing Values:\n", df.isnull().sum())

    print("\n=== Descriptive Statistics (Scores) ===")
    stats = pd.DataFrame({
        "Mean": df[score_cols + ["average score"]].mean(),
        "Median": df[score_cols + ["average score"]].median(),
        "Mode": df[score_cols + ["average score"]].mode().iloc[0],
        "Variance": df[score_cols + ["average score"]].var(),
        "Std Dev": df[score_cols + ["average score"]].std(),
        "Min": df[score_cols + ["average score"]].min(),
        "Q1 (25%)": df[score_cols + ["average score"]].quantile(0.25),
        "Q3 (75%)": df[score_cols + ["average score"]].quantile(0.75),
        "Max": df[score_cols + ["average score"]].max(),
        "Skewness": df[score_cols + ["average score"]].skew(),
        "Kurtosis": df[score_cols + ["average score"]].kurt(),
    })
    stats["IQR"] = stats["Q3 (75%)"] - stats["Q1 (25%)"]
    print(stats.round(3).to_string())

    print("\n=== Group-wise Mean Scores ===")
    print("\nBy Gender:\n", df.groupby("gender")[score_cols + ["average score"]].mean().round(2))
    print("\nBy Test Preparation Course:\n", df.groupby("test preparation course")[score_cols + ["average score"]].mean().round(2))
    print("\nBy Lunch Type:\n", df.groupby("lunch")[score_cols + ["average score"]].mean().round(2))

    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    df[score_cols].plot(kind="box", ax=axes[0], title="Score Distribution (Boxplot)")
    axes[0].set_ylabel("Score")

    sns.histplot(df["average score"], kde=True, bins=20, ax=axes[1], color="steelblue")
    axes[1].set_title("Average Score Distribution")

    df.groupby("test preparation course")[score_cols].mean().plot(kind="bar", ax=axes[2])
    axes[2].set_title("Mean Scores by Test Prep")
    axes[2].set_ylabel("Mean Score")
    axes[2].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q16_A_students_performance.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
