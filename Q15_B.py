"""
Q.15 (B): Understand the concepts of probability, conditional probability, and
Bayes' Theorem using a real-world dataset. Dataset Source: Kaggle - Titanic Dataset
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "titanic.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH)
    n_total = len(df)

    # 1. Marginal Probabilities
    p_survived = (df["Survived"] == 1).mean()
    p_died = (df["Survived"] == 0).mean()
    p_female = (df["Sex"] == "female").mean()
    p_male = (df["Sex"] == "male").mean()
    p_class1 = (df["Pclass"] == 1).mean()

    print("=== 1. Marginal Probabilities (N = {}) ===".format(n_total))
    print(f"P(Survived)   = {p_survived:.4f}")
    print(f"P(Not Surv.)  = {p_died:.4f}")
    print(f"P(Female)     = {p_female:.4f}")
    print(f"P(Male)       = {p_male:.4f}")
    print(f"P(Class 1)    = {p_class1:.4f}")

    # 2. Joint Probabilities
    p_surv_and_female = ((df["Survived"] == 1) & (df["Sex"] == "female")).mean()
    p_surv_and_class1 = ((df["Survived"] == 1) & (df["Pclass"] == 1)).mean()

    print("\n=== 2. Joint Probabilities ===")
    print(f"P(Survived AND Female)  = {p_surv_and_female:.4f}")
    print(f"P(Survived AND Class 1) = {p_surv_and_class1:.4f}")

    # 3. Conditional Probabilities
    p_surv_given_female = df[df["Sex"] == "female"]["Survived"].mean()
    p_surv_given_male = df[df["Sex"] == "male"]["Survived"].mean()
    p_surv_given_class1 = df[df["Pclass"] == 1]["Survived"].mean()

    print("\n=== 3. Conditional Probabilities ===")
    print(f"P(Survived | Female)  = {p_surv_given_female:.4f}")
    print(f"P(Survived | Male)    = {p_surv_given_male:.4f}")
    print(f"P(Survived | Class 1) = {p_surv_given_class1:.4f}")

    # 4. Bayes' Theorem Verification
    # P(Female | Survived) = [P(Survived | Female) * P(Female)] / P(Survived)
    p_female_given_surv_bayes = (p_surv_given_female * p_female) / p_survived
    p_female_given_surv_direct = (df[df["Survived"] == 1]["Sex"] == "female").mean()

    p_class1_given_surv_bayes = (p_surv_given_class1 * p_class1) / p_survived
    p_class1_given_surv_direct = (df[df["Survived"] == 1]["Pclass"] == 1).mean()

    print("\n=== 4. Bayes' Theorem Verification ===")
    print(f"P(Female | Survived) via Bayes  = {p_female_given_surv_bayes:.4f}")
    print(f"P(Female | Survived) direct     = {p_female_given_surv_direct:.4f}")
    print(f"P(Class 1 | Survived) via Bayes = {p_class1_given_surv_bayes:.4f}")
    print(f"P(Class 1 | Survived) direct    = {p_class1_given_surv_direct:.4f}")

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    df.groupby("Sex")["Survived"].mean().plot(kind="bar", color=["salmon", "skyblue"], ax=axes[0])
    axes[0].set_title("Conditional Survival Probability by Sex")
    axes[0].set_ylabel("P(Survived | Sex)")
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis="x", rotation=0)

    df.groupby("Pclass")["Survived"].mean().plot(kind="bar", color="mediumseagreen", ax=axes[1])
    axes[1].set_title("Conditional Survival Probability by Pclass")
    axes[1].set_ylabel("P(Survived | Pclass)")
    axes[1].set_ylim(0, 1)
    axes[1].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q15_B_titanic_bayes_probability.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
