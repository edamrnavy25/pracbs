"""
Q.19 (A): Analyze retail sales data using descriptive statistics and data
visualization techniques. Dataset Source: Kaggle - Sample Superstore Dataset
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "SampleSuperstore.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH, encoding_errors="ignore")
    df = df.dropna(subset=["Category", "Sales", "Profit"]).copy()
    num_cols = ["Sales", "Quantity", "Discount", "Profit"]

    print("=== 1. Dataset Shape & Info ===")
    print("Rows & Columns:", df.shape)

    print("\n=== 2. Descriptive Statistics ===")
    stats = df[num_cols].describe().T
    stats["median"] = df[num_cols].median()
    stats["iqr"] = stats["75%"] - stats["25%"]
    stats["skew"] = df[num_cols].skew()
    print(stats.round(3).to_string())

    print("\n=== 3. Sales & Profit by Category ===")
    cat_summary = df.groupby("Category")[["Sales", "Profit", "Quantity"]].agg(["sum", "mean"])
    print(cat_summary.round(2).to_string())

    print("\n=== 4. Sales & Profit by Region ===")
    reg_summary = df.groupby("Region")[["Sales", "Profit"]].sum().sort_values("Sales", ascending=False)
    print(reg_summary.round(2).to_string())

    print("\n=== 5. Top 10 Sub-Categories by Sales ===")
    sub_summary = df.groupby("Sub-Category")[["Sales", "Profit"]].sum().sort_values("Sales", ascending=False)
    print(sub_summary.head(10).round(2).to_string())

    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    df.groupby("Category")[["Sales", "Profit"]].sum().plot(kind="bar", ax=axes[0, 0])
    axes[0, 0].set_title("Total Sales & Profit by Category")
    axes[0, 0].tick_params(axis="x", rotation=0)

    sub_summary.head(10)["Sales"].plot(kind="barh", ax=axes[0, 1], color="coral")
    axes[0, 1].set_title("Top 10 Sub-Categories by Sales")
    axes[0, 1].invert_yaxis()

    df.groupby("Region")["Sales"].sum().plot(kind="pie", autopct="%1.1f%%", ax=axes[1, 0])
    axes[1, 0].set_title("Sales Share by Region")
    axes[1, 0].set_ylabel("")

    sns.scatterplot(data=df.sample(min(1500, len(df)), random_state=42),
                    x="Discount", y="Profit", hue="Category", alpha=0.6, ax=axes[1, 1])
    axes[1, 1].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axes[1, 1].set_title("Discount vs Profit")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q19_A_superstore_analysis.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
