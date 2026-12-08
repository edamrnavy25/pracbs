"""
Q.10 (B): Construct and interpret Index Numbers for consumer prices.
Dataset Source: Government Open Data
"""

import os
import math
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "cpi_index.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH)
    p0 = df["Base_Price_2020"]
    p1 = df["Current_Price_2025"]
    q0 = df["Base_Qty"]
    q1 = df["Current_Qty"]
    w = df["Weight_Percent"]

    df["Price_Relative"] = (p1 / p0) * 100
    df["P0*Q0"] = p0 * q0
    df["P1*Q0"] = p1 * q0
    df["P0*Q1"] = p0 * q1
    df["P1*Q1"] = p1 * q1

    simple_agg = (p1.sum() / p0.sum()) * 100
    simple_avg_rel = df["Price_Relative"].mean()
    weighted_cpi = (df["Price_Relative"] * w).sum() / w.sum()
    laspeyres = (df["P1*Q0"].sum() / df["P0*Q0"].sum()) * 100
    paasche = (df["P1*Q1"].sum() / df["P0*Q1"].sum()) * 100
    fisher = math.sqrt(laspeyres * paasche)

    print("=== Consumer Price Index (CPI) Table ===")
    print(df[["Commodity", "Base_Price_2020", "Current_Price_2025", "Weight_Percent", "Price_Relative"]].round(2).to_string(index=False))

    print("\n=== Index Numbers Summary (Base Year 2020 = 100) ===")
    print(f"1. Simple Aggregative Price Index       : {simple_agg:.2f}")
    print(f"2. Simple Average of Price Relatives    : {simple_avg_rel:.2f}")
    print(f"3. Weighted CPI (Expenditure Weights)   : {weighted_cpi:.2f}")
    print(f"4. Laspeyres Price Index                : {laspeyres:.2f}")
    print(f"5. Paasche Price Index                  : {paasche:.2f}")
    print(f"6. Fisher's Ideal Price Index           : {fisher:.2f}")

    print("\n=== Interpretation ===")
    print(f"Weighted CPI = {weighted_cpi:.2f} indicates consumer prices rose by {weighted_cpi - 100:.2f}% from 2020 to 2025.")
    print(f"Purchasing power of 1 unit of currency in 2025 compared to 2020 = {100 / weighted_cpi:.4f}.")

    # Visualization
    plt.figure(figsize=(10, 5))
    plt.barh(df["Commodity"], df["Price_Relative"], color="teal")
    plt.axvline(100, color="gray", linestyle="--", label="Base Year (100)")
    plt.axvline(weighted_cpi, color="crimson", linestyle="-", linewidth=2, label=f"Weighted CPI ({weighted_cpi:.1f})")
    plt.title("Commodity Price Relatives & Consumer Price Index (Base 2020 = 100)")
    plt.xlabel("Price Index")
    plt.gca().invert_yaxis()
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q10_B_consumer_price_index.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
