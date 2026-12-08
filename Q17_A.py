"""
Q.17 (A): Perform exploratory data analysis and descriptive statistical analysis.
Dataset Source: Kaggle - Titanic Dataset
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "titanic.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH)

    print("=== 1. Shape & Column Types ===")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    print(df.dtypes)

    print("\n=== 2. Missing Values & Duplicates ===")
    missing = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing %": (df.isnull().mean() * 100).round(2),
    })
    print(missing[missing["Missing Count"] > 0])
    print("Duplicate rows:", df.duplicated().sum())

    print("\n=== 3. Descriptive Statistics (Numerical) ===")
    num_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
    desc = df[num_cols].describe().T
    desc["median"] = df[num_cols].median()
    desc["iqr"] = desc["75%"] - desc["25%"]
    desc["skew"] = df[num_cols].skew()
    print(desc.round(3).to_string())

    print("\n=== 4. Categorical Summary & Survival Breakdown ===")
    print(f"Overall Survival Rate: {df['Survived'].mean() * 100:.2f}%")
    print("\nSurvival Rate by Sex:\n", (df.groupby("Sex")["Survived"].agg(["count", "mean"])).round(4))
    print("\nSurvival Rate by Pclass:\n", (df.groupby("Pclass")["Survived"].agg(["count", "mean"])).round(4))
    print("\nSurvival Rate by Embarked:\n", (df.groupby("Embarked")["Survived"].agg(["count", "mean"])).round(4))

    print("\n=== 5. Correlation Matrix ===")
    print(df[num_cols].corr().round(3))

    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    sns.countplot(data=df, x="Sex", hue="Survived", ax=axes[0, 0])
    axes[0, 0].set_title("Survival Count by Sex")

    sns.countplot(data=df, x="Pclass", hue="Survived", ax=axes[0, 1])
    axes[0, 1].set_title("Survival Count by Passenger Class")

    sns.histplot(df["Age"].dropna(), kde=True, bins=25, ax=axes[1, 0], color="teal")
    axes[1, 0].set_title("Age Distribution")

    sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=axes[1, 1])
    axes[1, 1].set_title("Correlation Heatmap")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q17_A_titanic_eda.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
